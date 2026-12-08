# RAGLite

> 🚧 **Work in progress.** The core pipeline works end to end, but the code is still being restructured and the evaluation numbers are not final. See [Status](#status) and [Roadmap](#roadmap).

A minimal, fully local **Retrieval-Augmented Generation (RAG)** pipeline built from scratch, with no LangChain or LlamaIndex, so every step (chunking, embedding, retrieval, prompting, evaluation) is visible and easy to change.

It answers questions about a document using only that document, says *"I don't know"* when the answer isn't there, and measures how well it does both.

---

## How it works

```mermaid
flowchart LR
    A[sample.txt / sample.pdf] --> B[Chunk<br/>300 words, 50 overlap]
    B --> C[Embed<br/>all-MiniLM-L6-v2]
    C --> D[(FAISS index<br/>cosine similarity)]
    Q[Question] --> E[Embed question]
    E --> D
    D -->|top 5 chunks| F[Prompt:<br/>answer only from context]
    F --> G[Llama 3 via Ollama]
    G --> H[Answer]
    G --> T[telemetry.jsonl]
```

1. **Chunking:** the source text is split into 300-word windows that overlap by 50 words, so a fact sitting on a boundary still appears whole in at least one chunk.
2. **Embedding:** each chunk is encoded with `sentence-transformers/all-MiniLM-L6-v2` (384-dim), L2-normalised.
3. **Indexing:** vectors go into a FAISS `IndexFlatIP`. Because the vectors are normalised, inner product = cosine similarity, and the search is exact.
4. **Retrieval:** the question is embedded the same way and the top-5 chunks are fetched.
5. **Generation:** the chunks are put into a prompt that tells the model to answer **only from the context** and to say it doesn't know otherwise. Generation runs locally on **Llama 3 through Ollama** (`temperature 0.1`, `num_ctx 4096`).
6. **Telemetry:** every query logs its timings and token counts to `telemetry.jsonl`.

## Evaluation

The project has a hand-written test set, `evaluation.json`, with **47 questions** about the source document (the Wikipedia article on astronomer Nancy Grace Roman). The questions are designed to stress different failure modes:

| Type | Count | What it tests |
|---|---|---|
| `easy` | 15 | Direct fact lookup ("When was she born?") |
| `paraphrase` | 8 | Same facts, different wording, so retrieval can't rely on exact word matches |
| `near_miss` | 8 | Similar-looking but different facts (1959 vs 1979, faster vs slower stars) |
| `multi_part` | 8 | Answers that need several chunks combined |
| `unanswerable` | 8 | Not in the document; the model should refuse |

Each question has a `gold_answer`, a `gold_chunk_hint` (a phrase that must appear in the right chunk) and an `answerable` flag.

**Metrics computed in `main.py`:**

| Metric | Measures | How |
|---|---|---|
| **Hit@5** | Retrieval | Share of answerable questions where a top-5 chunk contains the gold hint |
| **MRR** | Retrieval ranking | Mean of $1/\text{rank}$ of the first correct chunk (0 if missed) |
| **Judge score (1–5)** | Answer quality | Llama 3 (temperature 0) grades the generated answer against the gold answer |
| **Refusal accuracy** | Hallucination resistance | Share of unanswerable questions where the model says it doesn't know |

**Telemetry** (`telemetry.jsonl`): one JSON line per query with `top_score`, `embed_ms`, `search_ms`, `llm_ms`, `prompt_tokens`, `output_tokens` and the answer. Early runs on a laptop CPU show embedding ≈ 15 ms and FAISS search ≈ 1 ms; nearly all the latency is the LLM (10–16 s).

## Project structure

```
RAGLite/
├── ingest.py          # read .txt/.pdf → chunk → embed → write index.faiss + chunks.json
├── main.py            # retrieval + generation, evaluation, refusal test, interactive Q&A
├── evaluation.json    # 47-question test set
├── sample.txt         # source document (Wikipedia: Nancy Grace Roman)
├── sample.pdf         # same source as PDF
├── index.faiss        # generated vector index (not committed)
├── chunks.json        # generated chunk texts, aligned with index ids (not committed)
└── telemetry.jsonl    # generated per-query log (not committed)
```

## Setup and running

**Requirements:** Python 3.10+, and [Ollama](https://ollama.com) with the Llama 3 model.

```bash
pip install faiss-cpu sentence-transformers numpy pypdf ollama
ollama pull llama3
```

```bash
python main.py
```

`main.py` currently does everything in one go: it builds the index from `sample.txt`, runs the evaluation (prints Hit@5, MRR and the average judge score), runs the refusal test, then opens an interactive prompt (type `exit` to quit).

> The full evaluation makes ~100 LLM calls, so expect it to take a while on CPU.

## Status

**Done**
- [x] Word-level chunking with overlap
- [x] MiniLM embeddings + FAISS cosine index, saved to disk
- [x] Grounded prompting with an "I don't know" instruction
- [x] Local generation via Ollama (Llama 3)
- [x] 47-question evaluation set across 5 question types
- [x] Hit@5, MRR, LLM-as-judge score, refusal accuracy
- [x] Per-query latency and token telemetry
- [x] PDF reading in `ingest.py` (`pypdf`)

**In progress / known issues**
- [ ] `main.py` still rebuilds the index from `sample.txt` on every run instead of loading what `ingest.py` produced.
- [ ] `main.py` runs everything at import time; it should be split into functions behind `if __name__ == "__main__":`.
- [ ] The judge's reply goes straight into `int()`, so any extra text from the model crashes the evaluation.
- [ ] Refusal detection is a fixed phrase list and misses other ways of saying "I don't know".
- [ ] The judge also scores unanswerable questions against a gold answer, which skews the average.
- [ ] Results aren't saved yet; the metrics are only printed.

## Roadmap

- Separate `ingest.py` / `query.py` / `evaluate.py` with command-line arguments (source file, model, top-k)
- Save every evaluation run (metrics per question type) to compare changes
- Experiments: chunk size and overlap, top-k, sentence-aware chunking
- Hybrid retrieval (BM25 + dense) and a cross-encoder re-ranker
- A similarity-score threshold to refuse before calling the LLM
- Answers with citations to the chunks used
- A `requirements.txt`

## Tech stack

Python · FAISS · sentence-transformers (all-MiniLM-L6-v2) · Ollama (Llama 3) · pypdf · NumPy
