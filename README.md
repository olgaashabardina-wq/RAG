# RAG Agent + Telegram Bot

Проект реализует RAG-агента с Pinecone, OpenAI embeddings, обработкой URL и Telegram-интерфейсом.

## Возможности

- подключение к Pinecone
- эмбеддинги через OpenAI-compatible API
- поиск по векторной базе
- индексация HTML-страниц по URL
- ручное добавление текста в базу
- сохранение пользовательской памяти
- GET-запрос к API случайного факта о котах
- Telegram-бот на PyTelegramBotAPI

## Pinecone

Перед запуском создайте индекс:

- name: `rag`
- dimension: `1536`
- metric: `cosine`

Под `text-embedding-3-small`

## Установка

```bash
python -m venv venv

Тестовый запуск
python main.py

---
Запуск Telegram-бота
python telegram_bot.py

---
Команды
/start
/help
/add_url [ссылка]
/add_text [текст]
/search [вопрос]
/profile
/summary
/suggestions
/engagement
/forget_me
/catfact

---
## Пример сценария проверки

1. `/start`
2. `/help`
3. `/add_url https://www.britannica.com/place/Kazan-Russia`
4. `/search чем интересна Казань?`
5. `/catfact`

---
## Структура проекта

RAG/
├─ .env.example
├─ README.md
├─ requirements.txt
├─ tutor.md
├─ example.py
├─ rag_agent.py
├─ main.py
└─ telegram_bot.py

### Описание файлов

- `tutor.md` — текст актуальной документации LangChain Quickstart
- `example.py` — пример кода из документации LangChain
- `rag_agent.py` — основной класс RAG-агента с Pinecone, embeddings, URL parsing и поиском
- `main.py` — тестовая проверка подключения и базовой работы агента
- `telegram_bot.py` — Telegram-бот на PyTelegramBotAPI
- `.env.example` — пример переменных окружения
- `requirements.txt` — список зависимостей
