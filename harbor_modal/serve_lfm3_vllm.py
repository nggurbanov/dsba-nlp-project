"""Modal single-GPU vLLM 0.34.0 server for unquantized LiquidAI/LFM3-1.7B (BF16).

Cost-safety guarantees:
- Standard Modal Function/Web-Server GPU pricing (1x, NOT 3x Sandbox pricing).
- Hard `max_containers=1` (never scales out).
- `scaledown_window=90` (shuts down GPU automatically 90s after traffic stops).
- `timeout=3600` (1-hour hard ceiling).
- Protected by a private bearer token passed via `MODAL_VLLM_API_KEY` secret/env.

Deploy:
    modal deploy harbor_modal/serve_lfm3_vllm.py

Stop immediately after runs finish:
    modal app stop ttc-lfm3-vllm
"""
from __future__ import annotations

import os
import subprocess
import modal

APP_NAME = "ttc-lfm3-vllm"
MODEL_ID = "LiquidAI/LFM3-1.7B-FP8"
HF_CACHE_DIR = "/root/.cache/huggingface"
VLLM_PORT = 8000

hf_volume = modal.Volume.from_name("ttc-lfm3-hf-cache", create_if_missing=True)

vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.12",
    )
    .entrypoint([])
    .uv_pip_install(
        "vllm==0.34.0",
        "huggingface_hub[hf_transfer]",
    )
    .env(
        {
            "HF_HOME": HF_CACHE_DIR,
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "VLLM_USAGE_SOURCE": "production-docker-image",
        }
    )
)

app = modal.App(APP_NAME)


@app.function(
    image=vllm_image,
    gpu="H100",
    volumes={HF_CACHE_DIR: hf_volume},
    secrets=[modal.Secret.from_name("ttc-lfm3-vllm-auth")],
    max_containers=1,
    scaledown_window=90,
    timeout=3600,
)
@modal.concurrent(max_inputs=256)
@modal.web_server(port=VLLM_PORT, startup_timeout=600)
def serve():
    api_key = os.environ["MODAL_VLLM_API_KEY"]
    cmd = [
        "vllm",
        "serve",
        MODEL_ID,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--served-model-name",
        MODEL_ID,
        "--api-key",
        api_key,
        "--trust-remote-code",
        "--reasoning-parser",
        "qwen3",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--max-model-len",
        "131072",
        "--max-num-seqs",
        "256",
        "--gpu-memory-utilization",
        "0.90",
        "--disable-log-requests",
    ]
    print("Launching vLLM:", " ".join(x if x != api_key else "***" for x in cmd), flush=True)
    subprocess.Popen(cmd)
