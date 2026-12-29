import json, time, uuid
from pathlib import Path
from typing import Literal
from mcp.server import MCPServer
import rag

mcp = MCPServer("AdaptiveRAG")
LOG = Path(__file__).parent / "feedback.jsonl"

def log(row):
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")

@mcp.tool()
def search(query: str, strategy: Literal["bm25", "dense", "hybrid", "rerank"] = "hybrid",
           k: int = 5) -> list[dict]:
    """Return the top chunks from the document corpus using one retrieval strategy."""
    docs = rag.RETRIEVERS[strategy](query, k=max(1, min(k, 10)))
    return [{"source": d.metadata["source"], "text": d.page_content} for d in docs]

@mcp.tool()
def ask(question: str) -> dict:
    """Answer a question from the corpus with citations, choosing the retrieval strategy."""
    start = time.perf_counter()
    result = rag.ask(question)
    result.update(answer_id=uuid.uuid4().hex[:8], seconds=round(time.perf_counter() - start, 2))
    log({"type": "answer", "question": question, **result})
    return result

@mcp.tool()
def feedback(answer_id: str, score: float) -> str:
    """Record how good an answer was, from 0 (wrong) to 1 (correct)."""
    log({"type": "feedback", "answer_id": answer_id, "score": max(0.0, min(score, 1.0))})
    return "saved"

if __name__ == "__main__":
    mcp.run()   # stdio
