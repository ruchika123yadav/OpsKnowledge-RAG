# OpsKnowledge · Runbook RAG
A local-first copilot for data-platform incident runbooks. It retrieves relevant passages, answers with source references, and declines unsupported questions.

![Retrieval and answering architecture](docs/architecture.svg)

## What works
- PDF/text/Markdown ingestion with source and page metadata; overlapping chunks.
- Actual Chroma vector retrieval with TF-IDF embeddings (offline); optional open MiniLM semantic embeddings.
- LangChain structured evidence selection with a free local Ollama model; only verified source sentences are displayed, with explicit abstention.
- FastAPI web app, retrieval evaluation, and API tests.

## Run
```bash
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Open http://localhost:8000 (Swagger: /docs). Try “How do I prevent duplicate orders on replay?”. **Offline evidence search** works without a model download. For LLM-selected evidence, install [Ollama](https://ollama.com/download), run `ollama pull qwen2.5:3b`, start Ollama and choose **Local LLM**. Set `LOCAL_MODEL` and `LOCAL_LLM_URL` for another free local OpenAI-compatible engine.

Use `DOCS_DIR` to point at a directory of your own documents. Set `SEMANTIC_EMBEDDINGS=1` for Chroma's MiniLM vector encoder (first run downloads model weights); the index rebuilds in memory at process startup.

## Verified retrieval
![Retrieval results](docs/evaluation.svg)

```bash
python -m app.evaluate
python -m unittest discover -s tests -v
```
[TF-IDF evaluation](docs/evaluation.json) · [MiniLM evaluation](docs/semantic_evaluation.json) covers six synthetic incident questions and one out-of-scope question. This is a small retrieval test, not a claim of production accuracy. LLM mode chooses source sentences by ID, avoiding invented quotations; it still may select incomplete evidence. No production accuracy is asserted. Only text-based PDFs are supported.

Docker (offline mode): `docker build -t opsknowledge-rag . && docker run --rm -p 8000:8000 opsknowledge-rag`. A local LLM in a separate container/host requires setting its reachable base URL.

[Local-model smoke test](docs/local_model_smoke.json): Qwen2.5-1.5B through a local llama.cpp server selected a verified sentence from the duplicate-order runbook.
