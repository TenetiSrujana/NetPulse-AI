"""
RAG over the knowledge base: TRAI quality-of-service rules, network runbooks and the customer policy.

Each '## ' section of the markdown files becomes one chunk. Chunks are embedded with
Google's gemini-embedding-001 model and stored in a persistent ChromaDB vector database. search() returns the closest chunks with their source, so every
answer can cite where it came from.
"""
import re

import chromadb

from netpulse import config

COLLECTION = "netpulse_knowledge"
EMBED_MODEL = "gemini-embedding-001"


class GeminiEmbeddings(chromadb.EmbeddingFunction):
    """Turns text into vectors with Gemini (documents and questions use different task types)."""

    def __init__(self, task="RETRIEVAL_DOCUMENT"):
        self.task = task

    def __call__(self, input):
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=config.GEMINI_API_KEY)
        r = client.models.embed_content(model=EMBED_MODEL, contents=list(input),
                                        config=types.EmbedContentConfig(task_type=self.task, output_dimensionality=768))
        return [e.values for e in r.embeddings]

    @staticmethod
    def name():
        return "gemini-embedding-001"


def chunks():
    out = []
    for f in sorted(config.KNOWLEDGE_DIR.glob("*.md")):
        text = f.read_text()
        title = text.splitlines()[0].lstrip("# ").strip()
        intro = text.split("\n## ")[0]
        source = re.search(r"Source:(.*)", intro)
        for part in text.split("\n## ")[1:]:
            heading, _, body = part.partition("\n")
            out.append({"id": f"{f.stem}:{heading.strip()}", "doc": f"{heading.strip()}\n{body.strip()}",
                        "meta": {"file": f.name, "section": heading.strip(), "title": title,
                                 "source": (source.group(1).strip()[:300] if source else title)}})
    return out


def _collection(rebuild=False):
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    if rebuild:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    col = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=None)
    if col.count() == 0:
        cs = chunks()
        col.add(ids=[c["id"] for c in cs], documents=[c["doc"] for c in cs], metadatas=[c["meta"] for c in cs],
                embeddings=GeminiEmbeddings("RETRIEVAL_DOCUMENT")([c["doc"] for c in cs]))
    return col


def search(query: str, k: int = 3):
    col = _collection()
    r = col.query(query_embeddings=GeminiEmbeddings("RETRIEVAL_QUERY")([query]), n_results=k)
    return [{"section": m["section"], "file": m["file"], "source": m["source"], "text": d, "similarity": round(1 - dist, 3)}
            for d, m, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]


if __name__ == "__main__":
    _collection(rebuild=True)
    for q in ["outage longer than 24 hours compensation", "many towers down at once in one area", "slow internet every evening"]:
        print(q, "->", [(h["section"], h["similarity"]) for h in search(q, 2)])
