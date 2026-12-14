# Research Gap Analyzer

Type a research topic and see where the open problems are. The app runs semantic search over **3,043,204 arXiv papers** and surfaces limitations authors state, unresolved debates, and emerging subtopics.

## Why

Finding out what hasn't been done in a field usually means weeks of reading. Authors often state the gaps themselves ("future work", "remains to be", "unresolved"), but those statements are scattered across millions of abstracts, and keyword search misses papers that describe the same idea in different words.

## Features

- **Semantic search:** finds papers by meaning, not only by matching words
- **Methodological gaps:** related papers that mention limitations or future work
- **Contradictions:** related papers that mention conflicts, debates or unresolved questions
- **Emerging areas:** the most prominent phrase in recent papers on the topic
- **Publication trends:** papers per year for the topic
- **Knowledge graph:** an interactive graph linking top papers to shared concepts
- **Domain filter** and dark mode

## How it works

```mermaid
flowchart LR
    subgraph Offline
        A[arXiv metadata dump] --> B[indexer.py]
        B --> C[(SQLite + FTS5)]
        C --> D[ir_embedder.py on GPU]
        D --> E[(FAISS index)]
    end
    subgraph Online
        Q[Topic] --> M[MiniLM embedding]
        M --> S[Top 2,000 papers from FAISS]
        S --> F[FTS5 gap phrases + TF-IDF]
        F --> R[Gaps, trends, graph]
    end
    E --> S
    C --> F
```

1. **Recall:** the topic is embedded with `all-MiniLM-L6-v2` (384 dimensions), and FAISS returns the 2,000 closest papers.
2. **Filtering:** SQLite FTS5 searches only those papers for phrases that signal a gap, and TF-IDF picks out the leading phrase in recent abstracts.

FAISS ids are SQLite `rowid`s, so search results map straight to database rows. Embedding all the papers is done once on a GPU; at query time only the topic is embedded, on a CPU.

## Tech stack

Python 3.10, FastAPI, FAISS, Sentence-Transformers, SQLite FTS5, scikit-learn, NetworkX, PyVis, Tailwind CSS, Chart.js

## Setup

You need [uv](https://docs.astral.sh/uv/), about 11 GB of disk space for the data, and enough free RAM for the 4.7 GB index.

```bash
git clone https://github.com/AdityaParecha/Reseach-gap-analyzer.git
cd Reseach-gap-analyzer
uv venv --python 3.10
uv pip install -r requirements.txt
```

### Build the data

The database (6 GB) and the index (4.7 GB) are too large for GitHub, so they have to be built:

1. Download the [arXiv metadata dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv) from Kaggle.
2. Set the path to the JSON file at the bottom of `indexer.py`, then run `uv run python indexer.py`. This creates `arxiv_papers.db`.
3. Set the database and output paths in `ir_embedder.py` (they default to `/tmp`), then run `uv run python ir_embedder.py`. This creates `arxiv.faiss`. A GPU is strongly recommended.
4. Put both files in the project root.

### Run

```bash
uv run uvicorn main4:app --port 8000
```

Open http://localhost:8000. Loading the index took about 90 seconds on a laptop.

## API

`POST /api/analyze`

```json
{ "topic": "graph neural networks", "domain": "Computer Science" }
```

Returns `overview` (top papers), `gaps` (type, description, related papers, yearly trend) and `graph_url`. Use `"All"` to search every domain.

## Performance

Measured on a laptop CPU with 3 million vectors:

| Step | Time |
| --- | --- |
| Vector search | 0.2–0.4 s |
| Full analysis, warm | 3–4 s |
| First query after startup | up to about 45 s, while the database is read from disk |

## Project structure

| File | Purpose |
| --- | --- |
| `main4.py` | FastAPI app and API endpoint |
| `analyzer3.py` | Semantic search and gap detection |
| `graph_builder.py` | Knowledge graph |
| `indexer.py` | Loads the arXiv dump into SQLite |
| `ir_embedder.py` | Builds the FAISS index |
| `scrape.py` | Fetches newer papers through arXiv's OAI-PMH API |
| `static/index4.html` | Web interface |

## Limitations and next steps

- Gap detection matches phrases in abstracts, so some results are false positives. A trained classifier or an LLM could improve it.
- Papers added by `scrape.py` are not searchable until the FAISS index is rebuilt. Incremental indexing would fix this.
- Yearly trends are currently filled in only for the emerging area result.
- The index does an exact search. IVF or HNSW would be faster, with a small loss in accuracy.
- The app is a local demo and is not hardened for public deployment.

## Acknowledgements

Paper metadata comes from [arXiv](https://arxiv.org). This project is not affiliated with or endorsed by arXiv.
