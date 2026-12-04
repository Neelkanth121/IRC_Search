from typing import Any, Dict, List

from src.retrivel_pipeline.Groq_llm import GroqLLM
from src.retrivel_pipeline.Retrieval import RetrievalEngine


FOLLOW_UP_PROMPT = """
Rewrite the latest user message as a standalone search question about
Indian Roads Congress (IRC) standards.

Use the recent conversation only to understand references such as "this",
"that", or "it". Keep the user's requested action, such as "explain in
detail." If the latest message is already a standalone question, return it
unchanged. Do not answer the question or add facts.

Recent conversation:
{history}

Latest user message:
{question}

Standalone search question:
"""


PROMPT_TEMPLATE = """
You are an expert on Indian Roads Congress (IRC) standards.

Answer the user's latest question using ONLY the information in the
retrieved document context below. Use the recent conversation to understand
what the user is referring to, but do not treat previous assistant answers
as evidence.

If you use any fact, cite its source using [source], where the source is
the file name or clause number available in the metadata.

If the provided context does not contain information relevant to the user's
question or if no relevant context is provided, respond exactly:
"No relevant information was found in the IRC PDFs. Please ask a question
related to the contents of those documents."
Do not guess or use outside knowledge.

--- RECENT CONVERSATION ---
{history}
--- END RECENT CONVERSATION ---

--- RETRIEVED DOCUMENT CONTEXT ---
{context}
--- END RETRIEVED DOCUMENT CONTEXT ---

Latest user question: {question}

Answer:
"""


def format_context(results: List[Dict[str, Any]]) -> str:
    """Format retrieved document chunks into a single context string."""

    context_parts = []

    for result in results:
        metadata = result["metadata"]

        source = (
            metadata.get("source")
            or metadata.get("file_path")
            or metadata.get("filename")
            or "unknown"
        )

        content = result["content"].replace("\n", " ").strip()
        clause = metadata.get("clause_number", "")
        page_start = metadata.get("page_start", -1)
        page_end = metadata.get("page_end", -1)

        page_reference = ""
        if page_start != -1:
            page_reference = (
                f"p. {page_start}"
                if page_start == page_end
                else f"pp. {page_start}-{page_end}"
            )

        citation = " | ".join(
            value for value in (source, clause, page_reference) if value
        )
        context_parts.append(f"[{citation}]: {content}")

    return "\n".join(context_parts)


def answer_question(
    question: str,
    retriever: RetrievalEngine,
    top_k: int = 5,
    llm_model: str = "openai/gpt-oss-120b",
    conversation_history: List[Dict[str, str]] | None = None,
) -> str:
    """Retrieve relevant chunks and answer, using recent turns for follow-ups."""

    conversation_history = conversation_history or []
    recent_history = conversation_history[-3:]

    history_text = "\n".join(
        f"User: {turn['question']}\nAssistant: {turn['answer']}"
        for turn in recent_history
    )

    groq = GroqLLM(model_name=llm_model)

    # Resolve references like "this" before searching the vector store.
    retrieval_question = question

    if recent_history:
        rewritten_question = groq.generate_response(
            FOLLOW_UP_PROMPT.format(
                history=history_text,
                question=question,
            )
        ).strip()

        if rewritten_question:
            retrieval_question = rewritten_question

        print(f"Search question: {retrieval_question}")

    # Retrieve using the clarified search question.
    results = retriever.retrieve(retrieval_question, top_k=top_k)

    if not results:
        return "I couldn't find any relevant information in the IRC documents."

    for i, result in enumerate(results, start=1):
        print(
            f"\nMatch {i} | distance={result['distance']:.4f}"
            f"\nSource: {result['metadata'].get('source')}"
            f"\nText: {result['content'][:500]}"
        )

    context = format_context(results)

    prompt = PROMPT_TEMPLATE.format(
        history=history_text or "No previous conversation.",
        context=context,
        question=question,
    )

    return groq.generate_response(prompt)