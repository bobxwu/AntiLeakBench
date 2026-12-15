"""Run the released benchmark using an explicitly selected local model."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from uuid import uuid4

from LLMs.ollama_profiles import LLAMA, PROFILES, get_profile, released_datasets

ROOT = Path(__file__).resolve().parent
DATASET = "releases/en_20220101_20230101/singlehop-gold.json"
CONFIG = LLAMA.config


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=LLAMA.tag, choices=PROFILES,
                        help="Exact supported Ollama tag (default: validated Llama 2).")
    parser.add_argument("--dataset", default=DATASET,
                        help="Path to a released dataset, relative to the project root.")
    parser.add_argument("--list-models", action="store_true", help="List installed model tags and support status.")
    parser.add_argument("--list-datasets", action="store_true", help="List released datasets.")
    parser.add_argument("--limit", type=int, help="Run only the first N samples as a labeled smoke test.")
    return parser.parse_args()


def select_dataset(path):
    """Restrict evaluation to the existing release files, not arbitrary inputs."""
    candidate = (ROOT / path).resolve()
    if not candidate.is_file() or candidate not in [p.resolve() for p in released_datasets(ROOT)]:
        raise ValueError(f"Not an available released dataset: {path}. Use --list-datasets.")
    return candidate.relative_to(ROOT.resolve()).as_posix()


def smoke_dataset(dataset, limit, out_dir):
    """Create a separate, labeled subset without modifying the released dataset."""
    source = ROOT / dataset
    raw = source.read_bytes()
    samples = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(samples, list) or not 1 <= limit <= len(samples):
        raise ValueError("--limit must be between 1 and the dataset sample count.")
    dest = out_dir / "smoke_input" / source.parent.name / source.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(samples[:limit], ensure_ascii=True), encoding="utf-8")
    return str(dest), len(samples), hashlib.sha256(raw).hexdigest()


def main():
    args = parse_args()
    if args.list_models:
        from LLMs.OllamaLLM import request_json

        for entry in request_json("/api/tags").get("models", []):
            tag = entry.get("name") or entry.get("model")
            print(f"{tag}: {'supported profile' if tag in PROFILES else 'not validated'}")
        return 0
    if args.list_datasets:
        for path in released_datasets(ROOT):
            print(path.relative_to(ROOT).as_posix())
        return 0
    profile = get_profile(args.model)
    dataset = select_dataset(args.dataset)
    for name in ("main.py", dataset, profile.config, "LLMs/OllamaLLM.py", "models/VanillaModel.py"):
        if not (ROOT / name).is_file():
            raise SystemExit(f"Required project file missing: {name}")
    try:
        from models.VanillaModel import create_llm
    except ImportError as exc:
        raise SystemExit("Cannot load the backend factory. Verify the evaluation environment.") from exc
    if not callable(create_llm):
        raise SystemExit("Invalid inference backend factory.")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive.")
    # Keep the no-argument Llama invocation and its output naming compatible.
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    prefix = profile.slug if args.limit is None else f"{profile.slug}-smoke{args.limit}"
    out_dir = ROOT / "output_ollama" / f"{prefix}-{timestamp}-{uuid4().hex[:8]}"
    out_dir.mkdir(parents=True, exist_ok=False)
    source_hash = hashlib.sha256((ROOT / dataset).read_bytes()).hexdigest()
    input_path = dataset
    sample_count = None
    if args.limit is not None:
        input_path, sample_count, source_hash = smoke_dataset(dataset, args.limit, out_dir)
    # Separate run provenance from the established backend-specific metadata.
    manifest = {
        "model": profile.tag,
        "backend": profile.backend,
        "dataset": dataset,
        "dataset_sha256": source_hash,
        "config": profile.config,
        "config_sha256": hashlib.sha256((ROOT / profile.config).read_bytes()).hexdigest(),
        "mode": "full" if args.limit is None else "smoke_only",
        "sample_limit": args.limit,
        "source_sample_count": sample_count,
        "python": sys.version.split()[0],
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env["ANTILEAKBENCH_BACKEND"] = profile.backend
    env["ANTILEAKBENCH_OLLAMA_RUN_DIR"] = str(out_dir)
    print(f"Explicit backend: {profile.backend} / {profile.tag}\nOutput: {out_dir}", flush=True)
    if args.limit is not None:
        print(f"SMOKE TEST ONLY: first {args.limit} samples, not a full benchmark.", flush=True)
    result = subprocess.run(
        [sys.executable, "-u", str(ROOT / "main.py"),
         "--dataset_path", input_path, "--config_path", profile.config,
         "--out_dir", str(out_dir)],
        cwd=ROOT, env=env,
    )
    if result.returncode:
        print("Evaluation failed; no alternate model or data was selected.", file=sys.stderr)
    else:
        print("Evaluation process exited successfully. Check the JSON and log files.")
    return result.returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Evaluation stopped: {exc}") from exc
