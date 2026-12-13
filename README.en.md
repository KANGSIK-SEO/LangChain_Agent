# LangChain Forgery/CNN/Quantum Agent

LangChain tool-calling agent that:

1. Downloads one art-forgery-related image from Wikimedia Commons (`Category:Art forgery`).
2. Extracts 2 summary features from a pretrained ResNet18 CNN embedding.
3. Angle-encodes those features into a 2-qubit circuit and runs it on IBM Quantum
   Platform (real hardware) via Qiskit Runtime.

The orchestration LLM is an OpenAI-compatible endpoint (configured for EXAONE by default).

## Setup

```bash
python3.12 -m venv venv
./venv/bin/pip install -r requirements.txt
```

Create a `.env` file (not committed) with:

```
EXAONE_API_KEY=...
EXAONE_BASE_URL=...
IBM_QUANTUM_API_KEY=...   # IBM Cloud API key
IBM_QUANTUM_CRN=...       # IBM Quantum Platform instance CRN
```

By default `agent.py` / `tools.py` load this from `/Users/kangsikseo/Desktop/.env` —
update `load_dotenv(...)` to point at your own `.env` path.

## Run

CLI:

```bash
./venv/bin/python agent.py
```

Web UI (FastAPI):

```bash
./venv/bin/uvicorn app:app --host 127.0.0.1 --port 8787
```

Then open http://127.0.0.1:8787/ and click "실행 (Run pipeline)".

## Note

The 2-qubit quantum circuit is a demo, not a validated forgery-detection model.
