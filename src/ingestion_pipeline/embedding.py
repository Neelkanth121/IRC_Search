import re

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from src.ingestion_pipeline.data_loader import load_all_documents


PAGE_RE = re.compile(r"^\[\[PAGE:\s*(\d+)\s*\]\]$")

SECTION_RE = re.compile(
    r"^\s*SECTION\s*[-:]?\s*(\d+)\s*(?:[:\-]\s*|\s+)?(.*?)\s*$",
    re.IGNORECASE,
)

ANNEX_RE = re.compile(
    r"^\s*(ANNEX(?:URE)?|APPENDIX)\s+([A-Z0-9IVX.-]+)\s*[:\-]?\s*(.*?)\s*$",
    re.IGNORECASE,
)

CLAUSE_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)+)\.?\s+(.+?)\s*$"
)

STANDALONE_CLAUSE_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)+)\.?\s*$"
)


class EmbeddingPipeline:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", chunk_size: int = 1800, chunk_overlap: int = 250,):
        self.model = SentenceTransformer(model_name)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "; ", " ", ""],
        )

    def chunk_documents(self, documents: list[Document]) -> list[Document]:
        chunks = []

        for document in documents:
            lines = document.page_content.splitlines()
            metadata = dict(document.metadata)

            current_page = 1
            section_number = ""
            section_title = ""
            clause_number = ""
            clause_title = ""
            current_lines = []
            current_pages = []

            def save_chunk():
                text = "\n".join(current_lines).strip()
                if not text:
                    return

                pages = [page for page in current_pages if page is not None]
                chunk_metadata = {
                    **metadata,
                    "section_number": section_number,
                    "section_title": section_title,
                    "clause_number": clause_number,
                    "clause_title": clause_title,
                    "parent_clause": (
                        clause_number.rpartition(".")[0] or section_number
                    ),
                    "page_start": min(pages) if pages else -1,
                    "page_end": max(pages) if pages else -1,
                }

                chunk = Document(
                    page_content=text,
                    metadata=chunk_metadata,
                )
                chunks.extend(self.splitter.split_documents([chunk]))

            i = 0
            while i < len(lines):
                line = lines[i].strip()

                page_match = PAGE_RE.match(line)
                if page_match:
                    current_page = int(page_match.group(1))
                    i += 1
                    continue

                if not line:
                    i += 1
                    continue

                section_match = SECTION_RE.match(line)
                if section_match:
                    save_chunk()
                    section_number = section_match.group(1)
                    section_title = section_match.group(2).strip(" :-")
                    clause_number = ""
                    clause_title = ""
                    current_lines = []
                    current_pages = []
                    i += 1
                    continue

                annex_match = ANNEX_RE.match(line)
                if annex_match:
                    save_chunk()
                    kind, number, title = annex_match.groups()
                    section_number = f"{kind.upper()} {number}"
                    section_title = title.strip(" :-")
                    clause_number = ""
                    clause_title = ""
                    current_lines = []
                    current_pages = []
                    i += 1
                    continue

                clause_match = CLAUSE_RE.match(line)

                # Also accept a clause number on one line and its title on the next.
                if not clause_match and i + 1 < len(lines):
                    standalone_match = STANDALONE_CLAUSE_RE.match(line)
                    next_line = lines[i + 1].strip()

                    if standalone_match and next_line and not PAGE_RE.match(next_line):
                        number = standalone_match.group(1)
                        clause_match = (number, next_line)
                        i += 1

                if clause_match:
                    if isinstance(clause_match, tuple):
                        number, title = clause_match
                    else:
                        number, title = clause_match.groups()

                    # Avoid treating common sentence starts as clause headings.
                    if not re.match(
                        r"^(shall|should|must|may|will|is|are|was|were)\b",
                        title,
                        re.IGNORECASE,
                    ):
                        save_chunk()
                        clause_number = number
                        clause_title = title.strip()
                        current_lines = [f"{number} {clause_title}"]
                        current_pages = [current_page]
                        i += 1
                        continue

                current_lines.append(line)
                current_pages.append(current_page)
                i += 1

            save_chunk()

        print(f"Created {len(chunks)} chunks from {len(documents)} documents")
        return chunks

    def embed_chunks(self, chunks: list[Document]) -> np.ndarray:
        texts = [chunk.page_content for chunk in chunks]
        return self.model.encode(
            texts,
            show_progress_bar=True,
            normalize_embeddings=True,
        )


if __name__ == "__main__":
    # Load documents
    docs = load_all_documents("data")
    print(f"Total documents loaded: {len(docs)}")

    # Initialize EmbeddingPipeline
    embedding_pipeline = EmbeddingPipeline()

    # Chunk documents
    chunks = embedding_pipeline.chunk_documents(docs)
    print(f"Total chunks created: {len(chunks)}")

    # Generate embeddings
    embeddings = embedding_pipeline.embed_chunks(chunks)
    print(f"Embeddings shape: {embeddings.shape}")
    
