import math
import re
from pathlib import Path
from typing import Dict, List, Set


KNOWLEDGE_DIR = Path(__file__).parent / "docs" / "knowledge"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
MIN_CHUNK_WORDS = 300
MAX_CHUNK_WORDS = 500
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
    "from", "how", "i", "in", "is", "it", "me", "of", "on", "or", "should",
    "that", "the", "this", "to", "was", "what", "when", "where", "which",
    "with", "would", "you",
}
WORD_PATTERN = re.compile(r"[a-z0-9]+")


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    """Split text into overlapping chunks, targeting 300-500 words."""
    if chunk_size < MIN_CHUNK_WORDS or chunk_size > MAX_CHUNK_WORDS:
        raise ValueError("chunk_size must be between 300 and 500 words.")
    if overlap < 0 or overlap >= MIN_CHUNK_WORDS:
        raise ValueError("overlap must be between 0 and 299 words.")

    words = text.split()
    if not words:
        return []
    if len(words) <= MAX_CHUNK_WORDS:
        return [" ".join(words)]

    count = max(
        2,
        int(math.ceil(float(len(words) - overlap) / (chunk_size - overlap))),
    )
    effective_overlap = max(overlap, count * MIN_CHUNK_WORDS - len(words))
    words_per_chunk = int(
        math.ceil(
            float(len(words) + effective_overlap * (count - 1)) / count
        )
    )
    step = words_per_chunk - effective_overlap

    return [
        " ".join(words[index * step : min(index * step + words_per_chunk, len(words))])
        for index in range(count)
    ]


def load_knowledge_base() -> List[Dict[str, str]]:
    """Load Markdown files and return their overlapping text chunks."""
    if not KNOWLEDGE_DIR.is_dir():
        raise FileNotFoundError(
            "Road-safety knowledge directory not found: {}".format(KNOWLEDGE_DIR)
        )

    files = sorted(KNOWLEDGE_DIR.glob("*.md"))
    if not files:
        raise FileNotFoundError(
            "No Markdown knowledge files found in {}".format(KNOWLEDGE_DIR)
        )

    chunks = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        document_chunks = chunk_text(text)
        if not document_chunks:
            raise ValueError("Knowledge file is empty: {}".format(path.name))
        for index, content in enumerate(document_chunks):
            chunks.append(
                {
                    "source": path.name,
                    "chunk_index": str(index),
                    "content": content,
                }
            )
    return chunks


def _keywords(text: str) -> Set[str]:
    return set(WORD_PATTERN.findall(text.lower())) - STOP_WORDS


def search_knowledge_base(query: str, top_k: int = 3) -> List[Dict[str, str]]:
    """Return up to top_k chunks ranked by unique keyword overlap."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("A non-empty search query is required.")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be at least 1.")

    query_keywords = _keywords(query)
    if not query_keywords:
        return []

    ranked_chunks = []
    for chunk in load_knowledge_base():
        overlap_count = len(query_keywords & _keywords(chunk["content"]))
        if overlap_count:
            ranked_chunks.append(
                (
                    overlap_count,
                    chunk["source"],
                    int(chunk["chunk_index"]),
                    chunk,
                )
            )

    ranked_chunks.sort(key=lambda result: (-result[0], result[1], result[2]))
    return [result[3] for result in ranked_chunks[:top_k]]
