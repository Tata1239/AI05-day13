"""Task 1: Compare fixed 500-char chunking vs. recursive 800/100 overlap on 5 queries."""

from pathlib import Path
from typing import Callable

import chromadb

from embed_cache import embed


DOCS_DIR = Path(__file__).resolve().parent / "docs"
CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"

TEST_QUERIES = [
    "How many unused annual leave days carry over into next year?",
    "What is the daily meal allowance and receipt deadline for work travel?",
    "What is the minimum corporate password length and rotation rule?",
    "Are SMS codes allowed for multi-factor authentication?",
    "When do cloud sandbox instances shut down automatically?",
]


def load_section_handbooks(docs_dir: Path = DOCS_DIR) -> list[dict]:
    """Group the 20 Day 12 Markdown files into multi-policy HR and IT handbooks.

    Combining individual ~300-char policy files into multi-section handbooks makes
    500-char vs. 800/100 recursive chunking boundaries clearly observable.
    """
    grouped: dict[str, list[str]] = {}
    for path in sorted(docs_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8").strip()
        section = "general"
        for line in raw.splitlines()[:5]:
            if line.lower().startswith("section:"):
                section = line.split(":", 1)[1].strip().lower()
                break
        grouped.setdefault(section, []).append(f"[Source: {path.name}]\n{raw}")

    return [
        {"id": f"{section}_handbook", "source": f"{section}_handbook.md", "section": section, "text": "\n\n".join(parts)}
        for section, parts in sorted(grouped.items())
    ]


def fixed_char_chunk(text: str, chunk_size: int = 500, overlap: int = 0) -> list[str]:
    """Split text strictly every chunk_size characters (no boundary awareness)."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    step = max(1, chunk_size - overlap)
    return [text[i : i + chunk_size].strip() for i in range(0, len(text), step) if text[i : i + chunk_size].strip()]


def recursive_chunk(
    text: str,
    chunk_size: int = 800,
    overlap: int = 100,
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " "),
) -> list[str]:
    """Recursively split text on natural boundaries, then merge with overlap."""
    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    pieces: list[str] = [text]
    for sep in separators:
        if sep in text:
            raw_parts = text.split(sep)
            pieces = [p + (sep if sep == ". " and not p.endswith(".") else "") for p in raw_parts if p.strip()]
            break

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if len(piece) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            next_seps = separators[1:]
            if next_seps:
                chunks.extend(recursive_chunk(piece, chunk_size=chunk_size, overlap=overlap, separators=next_seps))
            else:
                chunks.extend(fixed_char_chunk(piece, chunk_size=chunk_size, overlap=overlap))
            continue

        candidate = f"{current}\n\n{piece}".strip() if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current.strip())
            tail = current[-overlap:].strip() if overlap > 0 else ""
            current = f"{tail}\n{piece}".strip() if tail and len(tail) + len(piece) + 1 <= chunk_size else piece

    if current:
        chunks.append(current.strip())
    return chunks


def build_chunk_records(
    handbooks: list[dict],
    strategy: str,
) -> list[dict]:
    """Chunk handbooks with either 'fixed_500' or 'recursive_800_100'."""
    records: list[dict] = []
    for doc in handbooks:
        if strategy == "fixed_500":
            parts = fixed_char_chunk(doc["text"], chunk_size=500, overlap=0)
        elif strategy == "recursive_800_100":
            parts = recursive_chunk(doc["text"], chunk_size=800, overlap=100)
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")

        for idx, part in enumerate(parts):
            records.append(
                {
                    "chunk_id": f"{doc['id']}_{strategy}#c{idx}",
                    "source": doc["source"],
                    "section": doc["section"],
                    "strategy": strategy,
                    "text": part,
                }
            )
    return records


def index_and_query(
    chunks: list[dict],
    collection_name: str,
    queries: list[str],
    k: int = 3,
    chroma_dir: Path = CHROMA_DIR,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> dict[str, list[dict]]:
    """Index chunks into ChromaDB and return top-k hits per query."""
    vectors = embed([c["text"] for c in chunks], embed_fn=embed_fn)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    col = client.create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[c["chunk_id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=vectors,
        metadatas=[{"source": c["source"], "section": c["section"]} for c in chunks],
    )

    q_vecs = embed(queries, embed_fn=embed_fn)
    results: dict[str, list[dict]] = {}
    for query, q_vec in zip(queries, q_vecs):
        res = col.query(query_embeddings=[q_vec], n_results=min(k, len(chunks)), include=["documents", "distances"])
        hits = []
        for cid, doc_text, dist in zip(res["ids"][0], res["documents"][0], res["distances"][0]):
            hits.append({"chunk_id": cid, "score": round(1.0 - float(dist), 4), "text": doc_text})
        results[query] = hits
    return results


def main() -> int:
    handbooks = load_section_handbooks()
    fixed_chunks = build_chunk_records(handbooks, "fixed_500")
    rec_chunks = build_chunk_records(handbooks, "recursive_800_100")

    print(f"Handbook docs: {len(handbooks)}")
    print(f"Fixed 500-char chunks:      {len(fixed_chunks)} (avg len {sum(len(c['text']) for c in fixed_chunks)//len(fixed_chunks)} chars)")
    print(f"Recursive 800/100 chunks:   {len(rec_chunks)} (avg len {sum(len(c['text']) for c in rec_chunks)//len(rec_chunks)} chars)\n")

    fixed_res = index_and_query(fixed_chunks, "day13_fixed_500", TEST_QUERIES, k=3)
    rec_res = index_and_query(rec_chunks, "day13_recursive_800_100", TEST_QUERIES, k=3)

    for idx, query in enumerate(TEST_QUERIES, start=1):
        print(f"=== Query {idx}: {query} ===")
        print("  [Fixed 500 Top-3]")
        for rank, h in enumerate(fixed_res[query], start=1):
            preview = " ".join(h["text"].split())[:105]
            print(f"    {rank}. {h['chunk_id']} (score={h['score']:.4f}) -> {preview}...")
        print("  [Recursive 800/100 Top-3]")
        for rank, h in enumerate(rec_res[query], start=1):
            preview = " ".join(h["text"].split())[:105]
            print(f"    {rank}. {h['chunk_id']} (score={h['score']:.4f}) -> {preview}...")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
