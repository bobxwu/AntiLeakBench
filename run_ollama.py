"""Run the upstream documented example on the explicitly selected local backend."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
DATASET = "releases/en_20220101_20230101/singlehop-gold.json"
CONFIG = "configs/llama-2-7b-chat.yaml"


def main():
    if len(sys.argv) != 1:
        raise SystemExit(
            "No additional arguments are required for this documented example. "
            "Use main.py for original evaluation arguments."
        )
    for name in ("main.py", DATASET, CONFIG, "LLMs/OllamaLLM.py", "models/VanillaModel.py"):
        if not (ROOT / name).is_file():
            raise SystemExit(f"Required project file missing: {name}")
    try:
        from models.VanillaModel import create_llm
    except ImportError as exc:
        raise SystemExit(
            "Cannot load the Ollama backend factory. Verify the installation "
            "and evaluation dependencies."
        ) from exc
    if not callable(create_llm):
        raise SystemExit("Invalid inference backend factory.")
    # Select Ollama explicitly and isolate each run from previous results.
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "output_ollama" / f"llama2-q4_K_M-{timestamp}-{uuid4().hex[:8]}"
    out_dir.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env["ANTILEAKBENCH_BACKEND"] = "ollama"
    env["ANTILEAKBENCH_OLLAMA_RUN_DIR"] = str(out_dir)
    print(f"Explicit backend: Ollama / llama2:7b-chat-q4_K_M\nOutput: {out_dir}", flush=True)
    result = subprocess.run(
        [
            sys.executable, "-u", str(ROOT / "main.py"),
            "--dataset_path", DATASET, "--config_path", CONFIG,
            "--out_dir", str(out_dir),
        ],
        cwd=ROOT,
        env=env,
    )
    if result.returncode != 0:
        print("Evaluation failed; no alternative model or data was selected.", file=sys.stderr)
    else:
        print(
            "Evaluation process exited successfully. "
            "Check JSON and log files in the output directory."
        )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
