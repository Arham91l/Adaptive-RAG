# AdaptiveRAG-MCP

Adaptive Retrieval-Augmented Generation with an evidence judge, cited answers and an MCP server.

Most RAG systems use one retrieval method for every question. This one classifies each question, picks a retriever to suit it, checks the evidence and searches the web when the documents fall short.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> C[Query analyzer<br/>gpt-oss-20b]
    C -->|lookup| B[BM25]
    C -->|conceptual| D[Dense]
    C -->|mixed| H[Hybrid RRF]
    C -->|multi_hop| R[Split + rerank]
    B & D & H & R --> J[Evidence judge<br/>qwen3.8-27b]
    J -->|sufficient| G[Generator<br/>gpt-oss-120b]
    J -->|partial or none| W[Web search<br/>Tavily] --> G
    J -->|off topic| I[I don't know]
    G --> A[Cited answer]
```

| Component | Choice |
|---|---|
| Sparse retrieval | BM25 |
| Dense retrieval | `BAAI/bge-small-en-v1.5` + FAISS |
| Fusion | Reciprocal Rank Fusion, `score(d) = Σ 1/(60 + rank_i(d))` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLMs | Groq |

## Results

30 questions per corpus (26 answerable, 4 unanswerable). Answers were judged by `qwen3.8-27b`.

| Metric | FastAPI corpus | Transformer corpus |
|---|---|---|
| level_ok | 0.433 | 0.533 |
| recall | 0.865 | 0.885 |
| correctness | 0.890 | 0.887 |
| faithfulness | 0.969 | 0.926 |
| hallucinated | 0.033 | 0.033 |
| citations_ok | 0.962 | 0.960 |

- **level_ok:** how often the classifier's label matched the hand-assigned one.
- **recall:** share of gold files retrieved (file-level).
- **correctness / faithfulness:** agreement with the reference answer / share of claims supported by the context.
- **hallucinated:** share of questions with an unsupported claim.
- **citations_ok:** share of judged answers whose citations support them.

The FastAPI questions were also used during development. The Transformer set (Transformer, BERT, RoBERTa, DistilBERT, ViT) reused the same prompts.

These scores come from the evaluation pipeline in `experiments/`. The packaged server (`rag.py`), which adds the evidence judge and web search, has not been scored separately.

### Retriever comparison (20 FastAPI questions, top 5)

| Method | Recall | MRR | Seconds (CPU) |
|---|---|---|---|
| BM25 | 0.850 | 0.71 | 0.003 |
| Dense | 0.875 | 0.88 | 0.031 |
| Hybrid | 0.850 | 0.78 | 0.033 |
| Hybrid + rerank | 0.925 | 0.87 | 2.6 |

Dense was the strongest single fast method. Reranking gave the best recall at a much higher latency.

## Demo: VS Code Copilot Chat

Copilot calling the server's `search` tool over MCP. Copilot writes the final answer from the returned chunks, so these show retrieval, not the full `ask` pipeline.

**UploadFile attributes** (`size` and `headers` come from the installed library, not from the retrieved page):

<img width="1308" height="586" alt="Screenshot 2026-12-29 160821" src="https://github.com/user-attachments/assets/82289fd1-5cbe-4899-a259-08712660ef0c" />

**Default status code:**

<img width="1317" height="567" alt="Screenshot 2026-12-29 160932" src="https://github.com/user-attachments/assets/27d43368-b114-4b29-907d-2a4ba551825a" />

## Setup

Requires Python 3.10+, a Groq API key and, for web search, a Tavily API key.

```powershell
git clone https://github.com/Arham91l/AdaptiveRAG-MCP.git
cd AdaptiveRAG-MCP
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
$env:GROQ_API_KEY="your_key"
$env:TAVILY_API_KEY="your_key"
python client.py                # smoke test
```

For VS Code, set `command` in `.vscode/mcp.json` to `${workspaceFolder}/.venv/Scripts/python.exe`, start the server and use Copilot Chat in Agent mode.

## MCP tools

| Tool | What it does |
|---|---|
| `search` | Returns top chunks using `bm25`, `dense`, `hybrid` or `rerank` |
| `ask` | Full pipeline: route, retrieve, judge, answer with citations |
| `feedback` | Logs a 0 to 1 score for an answer |

## Your own documents

Set `CORPUS` (folder of PDF, Markdown or text files), `DOMAIN` (what they are about) and optionally `SITES` (comma-separated web search domains).

## Limitations and next steps

- Routing is rule-based on an LLM label, and the label often differs from the hand-assigned one. `feedback` is logged but not yet used.
- Small test sets and an LLM judge, so scores are indicative.
- Groq free-tier rate limits add latency.
- Next: a feedback-trained router, comparison against always-dense and always-rerank, and a Streamlit demo.

## Live link
https://adaptive-rag-blqdtb6zdmcwyeqqgxs5re.streamlit.app/

## Credits

The corpus in `corpus/` is the [FastAPI](https://github.com/fastapi/fastapi) documentation, MIT licensed (see `corpus/LICENSE`).
