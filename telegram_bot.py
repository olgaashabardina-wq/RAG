import os
from dotenv import load_dotenv
import telebot

from rag_agent import RAGAgent

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
if not TELEGRAM_BOT_TOKEN:
    raise ValueError("TELEGRAM_BOT_TOKEN is not set")

bot = telebot.TeleBot(TELEGRAM_BOT_TOKEN, parse_mode="HTML")
agent = RAGAgent()


@bot.message_handler(commands=["start"])
def start_handler(message):
    text = (
        "Привет. Я RAG-бот.\n\n"
        "Я умею:\n"
        "— искать информацию в базе знаний\n"
        "— добавлять URL в Pinecone\n"
        "— добавлять текст в базу знаний\n"
        "— запоминать важные факты о пользователе\n"
        "— обращаться к внешнему API\n\n"
        "Напишите /help, чтобы увидеть команды."
    )
    bot.send_message(message.chat.id, text)


@bot.message_handler(commands=["help"])
def help_handler(message):
    text = (
        "Доступные команды:\n\n"
        "🔎 Поиск и вопросы:\n"
        "• Просто напишите вопрос — я попробую ответить\n"
        "• /search <запрос> — поиск по базе данных\n\n"
        "📚 Управление знаниями:\n"
        "• /add_url <URL> — добавить страницу в базу знаний\n"
        "• /add_text <текст> — добавить текст в базу знаний\n\n"
        "👤 Профиль:\n"
        "• /profile — посмотреть свой профиль\n"
        "• /summary — краткое резюме о вас\n"
        "• /suggestions — предложения, что спросить дальше\n"
        "• /engagement — уровень вашей активности\n"
        "• /forget_me — удалить всю информацию о себе\n\n"
        "ℹ️ Другое:\n"
        "• /catfact — случайный факт о котах\n"
        "• /help — это сообщение\n\n"
        "💡 Я автоматически запоминаю важную информацию о вас."
    )
    bot.send_message(message.chat.id, text)


@bot.message_handler(commands=["add_url"])
def add_url_handler(message):
    parts = message.text.split(maxsplit=1)
    if len(parts) < 2:
        bot.send_message(message.chat.id, "Использование: /add_url <URL>")
        return

    url = parts[1].strip()

    try:
        result = agent.index_url(url)
        bot.send_message(
            message.chat.id,
            f"Страница добавлена в базу знаний.\n"
            f"URL: {result['url']}\n"
            f"Чанков сохранено: {result['chunks_stored']}"
        )
    except Exception as exc:
        bot.send_message(message.chat.id, f"Ошибка при обработке URL: {exc}")


@bot.message_handler(commands=["add_text"])
def add_text_handler(message):
    parts = message.text.split(maxsplit=1)
    if len(parts) < 2:
        bot.send_message(message.chat.id, "Использование: /add_text <текст>")
        return

    text_to_add = parts[1].strip()

    try:
        result = agent.add_text(
            text=text_to_add,
            source=f"telegram_user:{message.from_user.id}",
            namespace="knowledge",
            extra_metadata={"added_by_user": str(message.from_user.id), "type": "manual_text"},
        )
        bot.send_message(
            message.chat.id,
            f"Текст добавлен в базу знаний.\nЧанков сохранено: {result['chunks_stored']}"
        )
    except Exception as exc:
        bot.send_message(message.chat.id, f"Ошибка при добавлении текста: {exc}")


@bot.message_handler(commands=["search"])
def search_handler(message):
    parts = message.text.split(maxsplit=1)
    if len(parts) < 2:
        bot.send_message(message.chat.id, "Использование: /search <запрос>")
        return

    query = parts[1].strip()

    try:
        results = agent.search_knowledge(query, top_k=5)
        if not results:
            bot.send_message(message.chat.id, "По вашему запросу ничего не найдено.")
            return

        answer = agent.ask(
            question=query,
            user_id=str(message.from_user.id),
            thread_id=str(message.chat.id),
        )
        bot.send_message(message.chat.id, answer)
    except Exception as exc:
        bot.send_message(message.chat.id, f"Ошибка поиска: {exc}")


@bot.message_handler(commands=["catfact"])
def catfact_handler(message):
    try:
        fact = agent.get_random_cat_fact()
        bot.send_message(message.chat.id, fact)
    except Exception as exc:
        bot.send_message(message.chat.id, f"Ошибка API: {exc}")


@bot.message_handler(commands=["profile"])
def profile_handler(message):
    try:
        user_id = str(message.from_user.id)
        profile = agent.get_user_profile(user_id)

        if not profile["facts"]:
            bot.send_message(message.chat.id, "Профиль пока пуст. Я ещё не запомнил о вас важных фактов.")
            return

        facts = "\n".join(f"• {fact}" for fact in profile["facts"])
        bot.send_message(
            message.chat.id,
            f"Ваш профиль:\n\nID: {profile['user_id']}\n"
            f"Фактов в памяти: {profile['facts_count']}\n\n{facts}"
        )
    except Exception as exc:
        bot.send_message(message.chat.id, f"Ошибка профиля: {exc}")


@bot.message_handler(commands=["summary"])
def summary_handler(message):
    try:
        user_id = str(message.from_user.id)
        summary = agent.get_user_summary(user_id)
        bot.send_message(message.chat.id, summary)
    except Exception as exc:
        bot.send_message(message.chat.id, f"Ошибка summary: {exc}")


@bot.message_handler(commands=["suggestions"])
def suggestions_handler(message):
    try:
        user_id = str(message.from_user.id)
        suggestions = agent.get_suggestions(user_id)
        text = "Вот что можно спросить дальше:\n\n" + "\n".join(f"• {item}" for item in suggestions)
        bot.send_message(message.chat.id, text)
    except Exception as exc:
        bot.send_message(message.chat.id, f"Ошибка suggestions: {exc}")


@bot.message_handler(commands=["engagement"])
def engagement_handler(message):
    try:
        user_id = str(message.from_user.id)
        result = agent.get_engagement(user_id)
        bot.send_message(message.chat.id, result)
    except Exception as exc:
        bot.send_message(message.chat.id, f"Ошибка engagement: {exc}")


@bot.message_handler(commands=["forget_me"])
def forget_me_handler(message):
    try:
        user_id = str(message.from_user.id)
        result = agent.forget_user(user_id)
        bot.send_message(message.chat.id, result)
    except Exception as exc:
        bot.send_message(message.chat.id, f"Ошибка forget_me: {exc}")


@bot.message_handler(func=lambda message: True)
def text_handler(message):
    try:
        user_id = str(message.from_user.id)
        agent.save_user_memory(user_id, message.text)

        answer = agent.ask(
            question=message.text,
            user_id=user_id,
            thread_id=str(message.chat.id),
        )
        bot.send_message(message.chat.id, answer)
    except Exception as exc:
        bot.send_message(message.chat.id, f"Ошибка: {exc}")


if __name__ == "__main__":
    print("Telegram bot is running...")
    bot.infinity_polling(skip_pending=True)