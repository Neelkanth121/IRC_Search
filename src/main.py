# src/main.py
# To run this file "python -m src.main"

from src.retrivel_pipeline.generation import answer_question
from src.retrivel_pipeline.Retrieval import RetrievalEngine


retriever = RetrievalEngine()  


def interactive_loop(default_model: str = "openai/gpt-oss-120b", top_k: int = 5) -> None:
    print("--- IRC RAG Assistant (type 'quit' or 'exit' to stop) ---")

    # Holds recent question-and-answer pairs for this running session.
    conversation_history = []

    while True:
        question = input("\nYour question: ").strip()
        if question.lower() in {"quit", "exit"}:
            print("Good‑bye!")
            break
        if not question:
            print("Please enter a non‑empty question.")
            continue
        answer = answer_question(
            question=question,
            retriever=retriever,
            top_k=top_k,
            llm_model=default_model,
            conversation_history=conversation_history,
        )
        print(f"\nAnswer:\n{answer}\n")

        # Save this turn so the next question can refer to it.
        conversation_history.append({
            "question": question,
            "answer": answer,
        })

        # Keep only the latest 3 turns to limit prompt size.
        conversation_history = conversation_history[-3:]


if __name__ == "__main__":
    interactive_loop()

