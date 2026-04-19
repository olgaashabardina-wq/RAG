from rag_agent import RAGAgent


def main() -> None:
    agent = RAGAgent()

    print("=== Проверка подключения ===")
    print(agent.test_connection())

    print("\n=== Тест поиска ===")
    result = agent.search_knowledge("Что находится в базе знаний?", top_k=3)
    print(result)

    print("\n=== Тест API ===")
    print(agent.get_random_cat_fact())

    print("\n=== Тест ответа агента ===")
    answer = agent.ask("Расскажи, что ты умеешь?", user_id="local-test", thread_id="test-thread")
    print(answer)


if __name__ == "__main__":
    main()