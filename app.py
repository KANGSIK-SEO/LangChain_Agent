"""FastAPI web UI that starts the pipeline and polls its progress."""

import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    Response,
)

import state
from agent import run_pipeline

app = FastAPI()

IMAGE_PATH = Path(__file__).parent / "downloads" / "forgery_sample.jpg"

INDEX_HTML = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Forgery + CNN + Quantum Agent</title>
<style>
  :root { color-scheme: light dark; }
  body { font-family: -apple-system, system-ui, sans-serif; max-width: 760px; margin: 40px auto; padding: 0 16px; }
  h1 { font-size: 1.4rem; }
  button { font-size: 1rem; padding: 10px 18px; border-radius: 8px; border: 1px solid #888; cursor: pointer; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  #log { background: #11121a; color: #d7e1ff; padding: 14px; border-radius: 8px; font-family: ui-monospace, monospace; font-size: 0.85rem; height: 320px; overflow-y: auto; white-space: pre-wrap; margin-top: 16px; }
  #result { margin-top: 16px; padding: 14px; border-radius: 8px; border: 1px solid #4caf50; background: rgba(76,175,80,0.08); white-space: pre-wrap; }
  #error { margin-top: 16px; padding: 14px; border-radius: 8px; border: 1px solid #e53935; background: rgba(229,57,53,0.08); white-space: pre-wrap; }
  .status { font-weight: 600; }
  #preview { display: none; max-width: 100%; border-radius: 8px; margin-top: 16px; border: 1px solid #333; }
</style>
</head>
<body>
  <h1>Wikimedia Forgery Image &rarr; CNN(2-feature) &rarr; IBM Quantum Agent</h1>
  <p>LangChain tool-calling agent: Commons 위작 이미지 1장 다운로드 &rarr; ResNet18로 feature 2개 추출 &rarr; Qiskit으로 IBM Quantum Platform에서 분석.</p>
  <button id="runBtn" onclick="run()">실행 (Run pipeline)</button>
  <span class="status" id="status"></span>
  <div id="log"></div>
  <img id="preview" alt="downloaded forgery sample" />
  <div id="result" style="display:none"></div>
  <div id="error" style="display:none"></div>

<script>
let polling = null;

async function run() {
  document.getElementById('runBtn').disabled = true;
  document.getElementById('result').style.display = 'none';
  document.getElementById('error').style.display = 'none';
  document.getElementById('log').textContent = '';
  document.getElementById('preview').style.display = 'none';
  await fetch('/api/run', { method: 'POST' });
  if (polling) clearInterval(polling);
  polling = setInterval(poll, 1000);
  poll();
}

async function poll() {
  const res = await fetch('/api/status');
  const data = await res.json();
  document.getElementById('status').textContent = data.status;
  document.getElementById('log').textContent = data.log.map(l => l.msg).join('\\n');
  document.getElementById('log').scrollTop = document.getElementById('log').scrollHeight;

  if (data.log.some(l => l.msg.includes('다운로드 완료'))) {
    const img = document.getElementById('preview');
    img.onerror = () => { img.style.display = 'none'; };
    img.onload = () => { img.style.display = 'block'; };
    img.src = '/api/image?t=' + Date.now();
  }

  if (data.status === 'done') {
    clearInterval(polling);
    document.getElementById('runBtn').disabled = false;
    const r = document.getElementById('result');
    r.style.display = 'block';
    r.textContent = data.result;
  } else if (data.status === 'error') {
    clearInterval(polling);
    document.getElementById('runBtn').disabled = false;
    const e = document.getElementById('error');
    e.style.display = 'block';
    e.textContent = 'Error: ' + data.error;
  }
}

(function initPreview() {
  const img = document.getElementById('preview');
  img.onerror = () => { img.style.display = 'none'; };
  img.onload = () => { img.style.display = 'block'; };
  img.src = '/api/image?t=' + Date.now();
})();
poll();
</script>
</body>
</html>
"""  # noqa: E501


@app.get("/", response_class=HTMLResponse)
def index():
    """Return the single-page UI."""
    return INDEX_HTML


@app.post("/api/run")
def api_run():
    """Start the pipeline in a background thread unless one is running."""
    snap = state.snapshot()
    if snap["status"] == "running":
        return JSONResponse({"started": False, "reason": "already running"})
    thread = threading.Thread(target=run_pipeline, daemon=True)
    thread.start()
    return JSONResponse({"started": True})


@app.get("/api/status")
def api_status():
    """Return the current run state as JSON."""
    return JSONResponse(state.snapshot())


@app.get("/api/image")
def api_image():
    """Return the downloaded sample image, or 404 if there is none."""
    if not IMAGE_PATH.exists():
        return Response(status_code=404)
    return FileResponse(IMAGE_PATH, media_type="image/jpeg")
