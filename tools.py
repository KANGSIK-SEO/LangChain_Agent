"""Tools for the forgery-image quantum-feature analysis agent.

Pipeline:
  1. download_forgery_image - fetch one forgery-related artwork image
     from Wikimedia Commons
  2. extract_cnn_features - run a pretrained CNN (ResNet18) and reduce its
     embedding to 2 numbers
  3. quantum_analyze - angle-encode those 2 numbers into a 2-qubit circuit
     and run it on IBM Quantum Platform via Qiskit Runtime

The docstring of each @tool function is the prompt the LLM reads, so its
text and line breaks are kept as they are.
"""

from __future__ import annotations

import math
import os
import random
from pathlib import Path

import requests
from langchain_core.tools import tool
from PIL import Image

import state

DOWNLOAD_DIR = Path(__file__).parent / "downloads"
DOWNLOAD_DIR.mkdir(exist_ok=True)

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
COMMONS_CATEGORY = "Category:Art forgery"


def _find_image_url(
    session: requests.Session, headers: dict[str, str], title: str
) -> str | None:
    """Return the file's URL, or None if it is not a raster image."""
    response = session.get(
        COMMONS_API,
        params={
            "action": "query",
            "titles": title,
            "prop": "imageinfo",
            "iiprop": "url|mime",
            "format": "json",
        },
        headers=headers,
        timeout=30,
    )
    response.raise_for_status()
    pages = response.json()["query"]["pages"]
    page = next(iter(pages.values()))
    imageinfo = page["imageinfo"][0]
    mime = imageinfo.get("mime", "")
    url = imageinfo["url"]
    if not mime.startswith("image/") or mime == "image/svg+xml":
        return None
    return url


def _save_as_jpeg(
    session: requests.Session, headers: dict[str, str], title: str, url: str
) -> Path:
    """Download one image and save it as downloads/forgery_sample.jpg."""
    response = session.get(url, headers=headers, timeout=60)
    response.raise_for_status()

    safe_name = "".join(c if c.isalnum() or c in ".-_" else "_" for c in title)
    raw_path = DOWNLOAD_DIR / safe_name
    raw_path.write_bytes(response.content)

    # Normalize to RGB JPEG so the CNN step can load it reliably.
    out_path = DOWNLOAD_DIR / "forgery_sample.jpg"
    with Image.open(raw_path) as im:
        im.convert("RGB").save(out_path, "JPEG", quality=92)
    raw_path.unlink(missing_ok=True)
    return out_path


@tool
def download_forgery_image() -> str:
    """Download exactly one art-forgery-related image from Wikimedia Commons
    (category: Art forgery) to local disk and return the saved file path.
    """  # noqa: D205
    state.log(
        f"Wikimedia Commons에서 '{COMMONS_CATEGORY}' 카테고리 조회 중..."
    )
    session = requests.Session()
    headers = {
        "User-Agent": "forgery-quantum-agent/0.1 (research/education use)"
    }

    resp = session.get(
        COMMONS_API,
        params={
            "action": "query",
            "list": "categorymembers",
            "cmtitle": COMMONS_CATEGORY,
            "cmtype": "file",
            "cmlimit": "50",
            "format": "json",
        },
        headers=headers,
        timeout=30,
    )
    resp.raise_for_status()
    members = resp.json().get("query", {}).get("categorymembers", [])
    if not members:
        raise RuntimeError(
            f"No files found in Commons category '{COMMONS_CATEGORY}'"
        )

    random.shuffle(members)
    last_error = None
    for member in members:
        title = member["title"]
        try:
            url = _find_image_url(session, headers, title)
            if url is None:
                continue  # skip non-raster files, SVG logos, etc.
            out_path = _save_as_jpeg(session, headers, title, url)
            state.log(f"이미지 다운로드 완료: '{title}' -> {out_path}")
            return (
                f"Downloaded Commons file '{title}' -> {out_path} "
                f"(source: {url})"
            )
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            continue

    raise RuntimeError(
        f"Could not download any usable image from Commons: {last_error}"
    )


@tool
def extract_cnn_features(image_path: str) -> str:
    """Run a pretrained ResNet18 CNN over the given image file and reduce its
    512-dim embedding down to exactly 2 numeric features, returned as
    'feature_1,feature_2' normalized to roughly the [0, 1] range.
    """  # noqa: D205
    import torch
    from torchvision import models, transforms

    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    state.log("ResNet18 사전학습 CNN 로드 중...")
    preprocess = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )

    image = Image.open(path).convert("RGB")
    input_tensor = preprocess(image).unsqueeze(0)

    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.eval()
    # drop final FC
    feature_extractor = torch.nn.Sequential(*list(model.children())[:-1])

    with torch.no_grad():
        embedding = feature_extractor(input_tensor).flatten()  # shape: (512,)

    vec = embedding.numpy()
    half = len(vec) // 2
    # Reduce the 512-channel CNN embedding to 2 summary features: mean
    # activation of the first half vs. second half of the channels.
    feature_1 = float(vec[:half].mean())
    feature_2 = float(vec[half:].mean())

    # Squash with sigmoid so both features land in (0, 1), independent of
    # the particular image's raw activation scale.
    feature_1 = 1 / (1 + math.exp(-feature_1))
    feature_2 = 1 / (1 + math.exp(-feature_2))

    state.log(
        f"CNN 특징 추출 완료: feature_1={feature_1:.6f}, "
        f"feature_2={feature_2:.6f}"
    )
    return f"{feature_1:.6f},{feature_2:.6f}"


@tool
def quantum_analyze(features: str) -> str:
    """Encode two features ('f1,f2', each in [0,1]) as rotation angles on a
    2-qubit circuit and run it on IBM Quantum Platform via Qiskit Runtime.
    Returns the measured bitstring counts and a simple derived verdict.
    """  # noqa: D205
    from dotenv import load_dotenv
    from qiskit import QuantumCircuit
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    load_dotenv("/Users/kangsikseo/Desktop/.env")
    token = os.environ.get("IBM_QUANTUM_API_KEY")
    crn = os.environ.get("IBM_QUANTUM_CRN")
    if not token or not crn:
        raise RuntimeError(
            "IBM_QUANTUM_API_KEY / IBM_QUANTUM_CRN not set in "
            "/Users/kangsikseo/Desktop/.env"
        )

    f1_str, f2_str = (p.strip() for p in features.split(","))
    f1, f2 = float(f1_str), float(f2_str)
    state.log(
        f"양자 회로 구성: RY(theta1={f1 * math.pi:.3f}) q0, "
        f"RY(theta2={f2 * math.pi:.3f}) q1, CX(0,1)"
    )

    # Map each feature in [0,1] to a rotation angle in [0, pi].
    theta1 = f1 * math.pi
    theta2 = f2 * math.pi

    qc = QuantumCircuit(2, 2)
    qc.ry(theta1, 0)
    qc.ry(theta2, 1)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])

    state.log("IBM Quantum Platform 접속 중 (channel=ibm_cloud)...")
    service = QiskitRuntimeService(
        channel="ibm_cloud", token=token, instance=crn
    )
    backend = service.least_busy(operational=True, simulator=False)
    state.log(f"least-busy 백엔드 선택: {backend.name}")

    from qiskit.transpiler.preset_passmanagers import (
        generate_preset_pass_manager,
    )

    pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
    isa_circuit = pm.run(qc)

    sampler = SamplerV2(mode=backend)
    state.log(
        f"{backend.name}에 잡 제출 (shots=1024). 큐 대기가 있을 수 있습니다..."
    )
    job = sampler.run([isa_circuit], shots=1024)
    result = job.result()
    counts = result[0].data.c.get_counts()
    state.log(f"잡 완료. counts={counts}")

    total = sum(counts.values())
    top_bitstring, top_count = max(counts.items(), key=lambda kv: kv[1])
    confidence = top_count / total

    verdict = (
        "likely-forgery-signature"
        if top_bitstring in ("11", "01")
        else "likely-authentic-signature"
    )

    return (
        f"backend={backend.name}, counts={counts}, "
        f"dominant_state={top_bitstring} ({confidence:.1%}), "
        f"heuristic_verdict={verdict} "
        "(NOTE: this 2-qubit toy circuit is a demo, not a "
        "validated forgery detector)"
    )
