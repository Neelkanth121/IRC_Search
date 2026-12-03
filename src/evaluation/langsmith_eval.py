from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from langsmith import Client

from src.retrivel_pipeline.Retrieval import RetrievalEngine


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

DATASET_FILE = ROOT_DIR / "data" / "eval_dataset.jsonl"
DATASET_NAME = os.getenv("LANGSMITH_DATASET", "IRC RAG evaluation")
EXPERIMENT_PREFIX = os.getenv(
    "EVAL_EXPERIMENT_PREFIX",
    "irc-rag-retrieval",
)
JUDGE_MODEL = os.getenv("GEMINI_JUDGE_MODEL", "gemini-3.6-flash")
TOP_K = int(os.getenv("RAG_TOP_K", "5"))

if TOP_K < 1:
    raise ValueError("RAG_TOP_K must be at least 1.")


# ---------------------------------------------------------------------
# Judge prompt
# ---------------------------------------------------------------------

JUDGE_SYSTEM_PROMPT = """
You are an evaluator for a retrieval-augmented generation system about
Indian Roads Congress (IRC) documents.

Evaluate retrieval using ONLY:
1. The user's question.
2. The human-verified reference answer.
3. The retrieved chunks.

Treat each retrieved chunk as a separate chunk. Chunk indexes start at 1.

First, split the reference answer into the smallest useful set of distinct,
material factual claims. Do not add claims that are absent from the reference
answer. A claim may include a value, unit, condition, exception, or clause
reference when those are part of the answer.

For each claim, decide whether at least one retrieved chunk provides evidence
that supports it. Equivalent wording is acceptable. A chunk need not repeat
the reference answer word for word. Do not count a claim as supported based
only on shared keywords.

For each retrieved chunk, decide whether it contains useful evidence for
answering the question according to the reference answer. Mark a chunk
relevant if it supports at least one material reference-answer claim. Do not
mark it relevant just because it mentions the same broad topic or shares
keywords.

Return only valid JSON with this shape:
{
  "claims": [
    {
      "claim": "one atomic claim from the reference answer",
      "supported": true
    }
  ],
  "chunk_relevance": [
    {
      "chunk_index": 1,
      "relevant": true
    }
  ]
}

Include every material claim from the reference answer and one relevance
judgment for every retrieved chunk. If the reference answer contains no
factual claims, return an empty claims array. If there are no retrieved
chunks, return an empty chunk_relevance array. Do not include explanations
or markdown.
"""


# ---------------------------------------------------------------------
# Dataset loading and LangSmith setup
# ---------------------------------------------------------------------

def load_dataset_rows() -> list[dict[str, str]]:
    """Load question/reference-answer pairs from the project's JSONL file."""
    if not DATASET_FILE.exists():
        raise FileNotFoundError(f"Dataset file not found: {DATASET_FILE}")

    rows: list[dict[str, str]] = []

    with DATASET_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {DATASET_FILE}"
                ) from exc

            question = str(row.get("question", "")).strip()
            answer = str(
                row.get("reference_answer", row.get("answer", ""))
            ).strip()

            if not question or not answer:
                raise ValueError(
                    f'Line {line_number} must contain non-empty "question" '
                    'and "reference_answer" fields.'
                )

            rows.append({
                "question": question,
                "answer": answer,
            })

    if not rows:
        raise ValueError(f"No evaluation examples found in {DATASET_FILE}")

    return rows


def ensure_langsmith_dataset(client: Client) -> None:
    """Create the dataset if needed and add any missing examples."""
    if not client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.create_dataset(
            dataset_name=DATASET_NAME,
            description=(
                "Human-verified question-answer pairs "
                "for IRC retrieval evaluation."
            ),
        )
    else:
        dataset = client.read_dataset(dataset_name=DATASET_NAME)

    existing_answers_by_question: dict[str, str] = {}

    for example in client.list_examples(dataset_id=dataset.id):
        inputs = example.inputs or {}
        outputs = example.outputs or {}

        question = str(inputs.get("question", "")).strip()
        answer = str(outputs.get("answer", "")).strip()

        if question:
            existing_answers_by_question[question] = answer

    new_inputs: list[dict[str, str]] = []
    new_outputs: list[dict[str, str]] = []

    for row in load_dataset_rows():
        question = row["question"]
        answer = row["answer"]

        if question in existing_answers_by_question:
            if existing_answers_by_question[question] != answer:
                raise ValueError(
                    "The LangSmith dataset already has this question with a "
                    "different answer:\n"
                    f"{question}\n"
                    "Update the LangSmith example or use a new dataset name."
                )
            continue

        new_inputs.append({"question": question})
        new_outputs.append({"answer": answer})

    if new_inputs:
        client.create_examples(
            inputs=new_inputs,
            outputs=new_outputs,
            dataset_id=dataset.id,
        )


# ---------------------------------------------------------------------
# Retrieval target
# ---------------------------------------------------------------------

def build_retrieval_target():
    """Create a target that returns the top-k retrieved chunks."""
    retriever = RetrievalEngine(top_k=TOP_K)

    def retrieval_target(inputs: dict[str, Any]) -> dict[str, Any]:
        question = str(inputs["question"])
        documents = retriever.retrieve(question, top_k=TOP_K)

        chunks = []

        for index, document in enumerate(documents, start=1):
            metadata = document.get("metadata") or {}
            source = (
                metadata.get("source")
                or metadata.get("file_path")
                or metadata.get("filename")
                or "unknown"
            )

            chunks.append({
                "chunk_index": index,
                "source": str(source),
                "content": str(document.get("content", "")),
            })

        return {"chunks": chunks}

    return retrieval_target


# ---------------------------------------------------------------------
# Gemini LLM-as-judge evaluator
# ---------------------------------------------------------------------

def build_retrieval_evaluator(gemini_client):
    """Create an evaluator that returns recall@k and precision@k."""

    def score_retrieval(
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        reference_outputs: dict[str, Any],
    ) -> list[dict[str, Any]]:
        chunks = outputs.get("chunks", [])
        reference_answer = str(
            reference_outputs.get("answer", "")
        ).strip()

        if not reference_answer:
            raise ValueError(
                'The LangSmith example has no reference_outputs["answer"].'
            )

        numbered_chunks = "\n\n".join(
            f"CHUNK {chunk['chunk_index']} | SOURCE: {chunk['source']}\n"
            f"{chunk['content']}"
            for chunk in chunks
        ) or "[No chunks retrieved]"

        user_prompt = f"""
QUESTION:
{inputs["question"]}

HUMAN-VERIFIED REFERENCE ANSWER:
{reference_answer}

RETRIEVED CHUNKS (configured k={TOP_K}; indexes are 1-based):
{numbered_chunks}
"""

        response = gemini_client.models.generate_content(
            model=JUDGE_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=JUDGE_SYSTEM_PROMPT,
                temperature=0,
                response_mime_type="application/json",
            ),
        )

        response_text = response.text
        if not response_text:
            raise ValueError("The Gemini judge returned an empty response.")

        try:
            judgment = json.loads(response_text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "The Gemini judge did not return valid JSON."
            ) from exc

        claims = judgment.get("claims", [])
        chunk_judgments = judgment.get("chunk_relevance", [])

        if not isinstance(claims, list) or not claims:
            raise ValueError(
                "The Gemini judge returned no claims from the reference "
                "answer; recall@k cannot be calculated. Check the reference "
                "answer and judge response."
            )

        if not isinstance(chunk_judgments, list):
            raise ValueError(
                "The Gemini judge returned an invalid chunk_relevance value."
            )

        # Recall@k = supported reference-answer claims / all claims.
        valid_claims = [
            claim for claim in claims if isinstance(claim, dict)
        ]
        if not valid_claims:
            raise ValueError(
                "The Gemini judge returned no valid claim objects; "
                "recall@k cannot be calculated."
            )

        supported_claim_count = sum(
            claim.get("supported") is True for claim in valid_claims
        )
        recall_at_k = supported_claim_count / len(valid_claims)

        # Precision@k = relevant returned chunks / configured TOP_K.
        # Missing chunks count as irrelevant.
        relevant_chunk_indexes = {
            int(item["chunk_index"])
            for item in chunk_judgments
            if (
                isinstance(item, dict)
                and item.get("relevant") is True
                and "chunk_index" in item
            )
        }

        relevant_chunk_count = sum(
            chunk.get("chunk_index") in relevant_chunk_indexes
            for chunk in chunks
        )
        precision_at_k = relevant_chunk_count / TOP_K

        return [
            {
                "key": "recall_at_k",
                "score": recall_at_k,
                "comment": (
                    f"{supported_claim_count}/{len(valid_claims)} "
                    "reference-answer claims are supported by retrieved chunks."
                ),
            },
            {
                "key": "precision_at_k",
                "score": precision_at_k,
                "comment": (
                    f"{relevant_chunk_count}/{TOP_K} configured retrieval "
                    "slots are relevant; missing chunks count as irrelevant."
                ),
            },
        ]

    return score_retrieval


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    gemini_api_key = (
        os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
    )
    langsmith_api_key = os.getenv("LANGSMITH_API_KEY")

    missing_variables = []
    if not gemini_api_key:
        missing_variables.append(
            "GOOGLE_API_KEY or GEMINI_API_KEY"
        )
    if not langsmith_api_key:
        missing_variables.append("LANGSMITH_API_KEY")

    if missing_variables:
        raise EnvironmentError(
            "Add these variables to the project-root .env file: "
            + ", ".join(missing_variables)
        )

    gemini_client = genai.Client(api_key=gemini_api_key)
    langsmith_client = Client(api_key=langsmith_api_key)

    ensure_langsmith_dataset(langsmith_client)

    results = langsmith_client.evaluate(
        build_retrieval_target(),
        data=DATASET_NAME,
        evaluators=[
            build_retrieval_evaluator(gemini_client),
        ],
        experiment_prefix=EXPERIMENT_PREFIX,
        metadata={
            "judge_model": JUDGE_MODEL,
            "top_k": TOP_K,
            "evaluation": (
                "claim recall@k and relevant-chunk precision@k"
            ),
        },
        description=(
            "IRC retrieval evaluation using Gemini to judge reference-answer "
            "claims and retrieved-chunk relevance."
        ),
    )

    print(results)


if __name__ == "__main__":
    main()