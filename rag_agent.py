import os
import re
import uuid
from typing import List, Dict, Optional

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()


class RAGAgent:
    def __init__(self) -> None:
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "")
        self.openai_base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

        self.pinecone_api_key = os.getenv("PINECONE_API_KEY", "")
        self.pinecone_index_name = os.getenv("PINECONE_INDEX_NAME", "rag")

        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set")
        if not self.pinecone_api_key:
            raise ValueError("PINECONE_API_KEY is not set")

        self.openai_client = OpenAI(
            api_key=self.openai_api_key,
            base_url=self.openai_base_url,
        )

        self.pc = Pinecone(api_key=self.pinecone_api_key)
        self.index = self.pc.Index(self.pinecone_index_name)

        self.checkpointer = InMemorySaver()

        self.model = init_chat_model(
            model=self.model_name,
            model_provider="openai",
            api_key=self.openai_api_key,
            base_url=self.openai_base_url,
            temperature=0,
        )

        self.tools = self._create_tools()
        self.agent = create_agent(
            model=self.model,
            tools=self.tools,
            system_prompt=self._build_system_prompt(),
            checkpointer=self.checkpointer,
        )

    def _build_system_prompt(self) -> str:
        return (
            "Ты умный RAG-ассистент. "
            "Используй найденный контекст из базы знаний Pinecone. "
            "Если пользователь дал URL, его можно индексировать. "
            "Если вопрос требует факта о котах, можно использовать API tool. "
            "Если данных недостаточно, честно скажи об этом. "
            "Отвечай на русском языке."
        )

    def _create_tools(self):
        @tool
        def retrieve_context(query: str) -> str:
            """Ищет релевантные данные в Pinecone."""
            chunks = self.search_knowledge(query, top_k=5)
            if not chunks:
                return "По запросу ничего не найдено."
            return "\n\n".join(
                f"[Источник: {item.get('source', 'unknown')}]\n{item.get('text', '')}"
                for item in chunks
            )

        @tool
        def process_url(url: str) -> str:
            """Скачивает URL, разбивает текст на чанки и сохраняет в Pinecone."""
            result = self.index_url(url)
            return f"URL обработан. Сохранено чанков: {result['chunks_stored']}"

        @tool
        def api_request(_: str = "cat_fact") -> str:
            """Возвращает случайный факт о котах через GET-запрос."""
            return self.get_random_cat_fact()

        return [retrieve_context, process_url, api_request]

    def clean_text(self, text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    def embed_text(self, text: str) -> List[float]:
        response = self.openai_client.embeddings.create(
            model=self.embedding_model,
            input=text,
        )
        return response.data[0].embedding

    def fetch_url_text(self, url: str) -> str:
        response = requests.get(
            url,
            timeout=20,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0.0.0 Safari/537.36"
                ),
                "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
            },
        )
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        text = soup.get_text(separator=" ")
        return self.clean_text(text)

    def chunk_text(self, text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
        if not text:
            return []

        chunks: List[str] = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start += chunk_size - overlap

        return chunks

    def index_url(self, url: str, namespace: str = "knowledge") -> Dict:
        text = self.fetch_url_text(url)
        chunks = self.chunk_text(text)

        vectors = []
        for i, chunk in enumerate(chunks):
            vectors.append(
                {
                    "id": f"url-{uuid.uuid4()}",
                    "values": self.embed_text(chunk),
                    "metadata": {
                        "text": chunk,
                        "source": url,
                        "chunk_index": i,
                        "type": "url_chunk",
                    },
                }
            )

        if vectors:
            self.index.upsert(vectors=vectors, namespace=namespace)

        return {"url": url, "chunks_stored": len(vectors)}

    def add_text(
        self,
        text: str,
        source: str = "manual",
        namespace: str = "knowledge",
        extra_metadata: Optional[Dict] = None,
    ) -> Dict:
        chunks = self.chunk_text(self.clean_text(text))
        meta_extra = extra_metadata or {}

        vectors = []
        for i, chunk in enumerate(chunks):
            metadata = {
                "text": chunk,
                "source": source,
                "chunk_index": i,
                "type": "text_chunk",
            }
            metadata.update(meta_extra)

            vectors.append(
                {
                    "id": f"text-{uuid.uuid4()}",
                    "values": self.embed_text(chunk),
                    "metadata": metadata,
                }
            )

        if vectors:
            self.index.upsert(vectors=vectors, namespace=namespace)

        return {"chunks_stored": len(vectors), "source": source}

    def search_knowledge(self, query: str, top_k: int = 5, namespace: str = "knowledge") -> List[Dict]:
        query_embedding = self.embed_text(query)
        result = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True,
            namespace=namespace,
        )

        matches = getattr(result, "matches", []) or []
        output = []

        for match in matches:
            if isinstance(match, dict):
                metadata = match.get("metadata", {}) or {}
                score = match.get("score", 0.0)
            else:
                metadata = getattr(match, "metadata", {}) or {}
                score = getattr(match, "score", 0.0)

            output.append(
                {
                    "score": score,
                    "text": metadata.get("text", ""),
                    "source": metadata.get("source", ""),
                    "metadata": metadata,
                }
            )

        return output

    def save_user_memory(self, user_id: str, text: str) -> bool:
        lowered = text.lower()
        memory_markers = [
            "меня зовут",
            "мое имя",
            "моё имя",
            "я люблю",
            "мне нравится",
            "мой любимый",
            "я работаю",
            "я живу",
            "моя цель",
            "мне важно",
            "я интересуюсь",
        ]

        if not any(marker in lowered for marker in memory_markers):
            return False

        self.add_text(
            text=text,
            source=f"user_memory:{user_id}",
            namespace=f"user-{user_id}",
            extra_metadata={"user_id": user_id, "type": "user_memory"},
        )
        return True

    def add_user_text_memory(self, user_id: str, text: str) -> dict:
        return self.add_text(
            text=text,
            source=f"user_manual:{user_id}",
            namespace=f"user-{user_id}",
            extra_metadata={"user_id": user_id, "type": "user_memory_manual"},
        )

    def search_user_memory(self, user_id: str, query: str, top_k: int = 5) -> List[Dict]:
        return self.search_knowledge(query, top_k=top_k, namespace=f"user-{user_id}")

    def get_user_profile(self, user_id: str) -> dict:
        memories = self.search_user_memory(user_id, "информация о пользователе", top_k=10)
        facts = [item["text"] for item in memories if item.get("text")]
        return {
            "user_id": user_id,
            "facts": facts,
            "facts_count": len(facts),
        }

    def get_user_summary(self, user_id: str) -> str:
        profile = self.get_user_profile(user_id)
        if not profile["facts"]:
            return "Пока я ничего важного о вас не запомнил."

        facts = "\n".join(f"• {fact}" for fact in profile["facts"])
        return f"Вот что я запомнил о вас:\n\n{facts}"

    def get_suggestions(self, user_id: str) -> List[str]:
        profile = self.get_user_profile(user_id)
        facts_text = " ".join(profile["facts"]).lower()

        suggestions = []
        if "машин" in facts_text or "автомоб" in facts_text:
            suggestions.append("Какие города России интересны любителю автомобилей?")
        if "истори" in facts_text or "культур" in facts_text:
            suggestions.append("Какой город России подойдёт человеку, которому важны история и культура?")
        if "казань" in facts_text:
            suggestions.append("Чем Казань отличается от других городов России?")

        if not suggestions:
            suggestions = [
                "Что ты запомнил обо мне?",
                "Какие темы мне стоит изучить дальше?",
                "Какие данные есть в базе знаний?",
            ]
        return suggestions

    def get_engagement(self, user_id: str) -> str:
        profile = self.get_user_profile(user_id)
        count = profile["facts_count"]

        if count == 0:
            return "Уровень активности: начальный."
        if count < 3:
            return "Уровень активности: базовый."
        if count < 7:
            return "Уровень активности: хороший."
        return "Уровень активности: высокий."

    def forget_user(self, user_id: str) -> str:
        namespace = f"user-{user_id}"
        self.index.delete(delete_all=True, namespace=namespace)
        return "Вся сохранённая информация о вас удалена."

    def build_context_for_answer(self, query: str, user_id: Optional[str] = None) -> str:
        knowledge_chunks = self.search_knowledge(query, top_k=4, namespace="knowledge")
        user_chunks = self.search_user_memory(user_id, query, top_k=3) if user_id else []

        context_parts = []

        if user_chunks:
            context_parts.append("Память о пользователе:")
            for item in user_chunks:
                context_parts.append(f"- {item['text']}")

        if knowledge_chunks:
            context_parts.append("Данные из базы знаний:")
            for item in knowledge_chunks:
                context_parts.append(f"- {item['text']}")

        return "\n".join(context_parts).strip()

    def ask(self, question: str, user_id: Optional[str] = None, thread_id: str = "default") -> str:
        self.save_user_memory(user_id or "anonymous", question)

        urls = re.findall(r"https?://\S+", question)
        for url in urls:
            try:
                self.index_url(url)
            except Exception:
                pass

        context = self.build_context_for_answer(question, user_id=user_id)
        prompt = (
            f"Вопрос пользователя: {question}\n\n"
            f"Контекст:\n{context if context else 'Контекст не найден.'}\n\n"
            f"Ответь на русском языке, опираясь на найденные данные. "
            f"Если данных мало, скажи об этом честно."
        )

        config = {"configurable": {"thread_id": thread_id}}
        response = self.agent.invoke(
            {"messages": [{"role": "user", "content": prompt}]},
            config=config,
        )

        messages = response.get("messages", [])
        if messages:
            last_message = messages[-1]
            content = getattr(last_message, "content", None)
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                text_parts = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        text_parts.append(item.get("text", ""))
                if text_parts:
                    return "\n".join(text_parts)

        return str(response)

    def get_random_cat_fact(self) -> str:
        response = requests.get("https://catfact.ninja/fact", timeout=10)
        response.raise_for_status()
        data = response.json()
        fact = data.get("fact", "Не удалось получить факт о котах.")
        return f"Факт о котах: {fact}"

    def test_connection(self) -> Dict:
        result = {
            "pinecone_index": self.pinecone_index_name,
            "embedding_model": self.embedding_model,
            "status": "ok",
        }

        try:
            _ = self.embed_text("test connection")
        except Exception as exc:
            result["status"] = "embedding_error"
            result["error"] = str(exc)
            return result

        try:
            _ = self.search_knowledge("test", top_k=1)
        except Exception as exc:
            result["status"] = "pinecone_query_error"
            result["error"] = str(exc)
            return result

        return result