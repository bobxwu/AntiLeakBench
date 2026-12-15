"""Run or resume a released benchmark using an explicit local model profile."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

from LLMs.ollama_profiles import LLAMA, PROFILES, get_profile, released_datasets
from LLMs.ollama_resume import load_json, snapshot_prefix
from LLMs.ollama_runtime import current_environment, select_python, setup_environment

ROOT = Path(__file__).resolve().parent
DATASET = "releases/en_20220101_20230101/singlehop-gold.json"
CONFIG = LLAMA.config
SCHEMA_VERSION = 2


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=PROFILES,
                        help="Supported Ollama tag (default: validated Llama 2).")
    parser.add_argument("--dataset", help="Path to a released dataset.")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--list-models", action="store_true", help="List installed model tags.")
    actions.add_argument("--list-datasets", action="store_true", help="List released datasets.")
    actions.add_argument("--resume", type=Path, help="Resume a stopped schema-2 run directory.")
    actions.add_argument("--setup-env", action="store_true",
                         help="Explicitly create a compatible local environment; do not evaluate.")
    parser.add_argument("--limit", type=int, help="Evaluate the first N samples as a smoke test.")
    parser.add_argument("--python", type=Path, help="Use an existing compatible Python interpreter.")
    return parser.parse_args()


def select_dataset(path):
    """Keep the source release immutable and restrict selection to released JSON."""
    candidate = (ROOT / path).resolve()
    if not candidate.is_file() or candidate not in [p.resolve() for p in released_datasets(ROOT)]:
        raise ValueError(f"Not an available released dataset: {path}. Use --list-datasets.")
    return candidate.relative_to(ROOT.resolve()).as_posix()


def resolve_args(args):
    """Restore the original selection on resume, with no silent overrides."""
    if args.resume is None:
        args.model = args.model or LLAMA.tag
        args.dataset = args.dataset or DATASET
        return args
    if args.model is not None or args.dataset is not None or args.limit is not None:
        raise ValueError("Use --resume alone for model, dataset and sample-limit selection.")
    source = args.resume.resolve()
    if not source.is_dir():
        source = (ROOT / "output_ollama" / args.resume).resolve()
    if not source.is_dir() or source.parent != (ROOT / "output_ollama").resolve():
        raise ValueError("Select a previous run directory directly under output_ollama.")
    manifest = load_json(source / "run_manifest.json")
    if manifest.get("schema_version") != SCHEMA_VERSION or not isinstance(manifest.get("identity"), dict):
        raise ValueError("Resume requires a run created by version 1.3 or later (schema 2).")
    identity = manifest["identity"]
    args.model = identity["model"]
    args.dataset = identity["dataset"]
    args.limit = identity["sample_limit"]
    args.resume = source
    return args


def source_hashes():
    """Hash the actual inference and evaluation sources, including prompt YAMLs."""
    paths = [ROOT / "main.py"]
    for directory in ("LLMs", "models", "utils", "configs"):
        paths.extend(path for path in (ROOT / directory).rglob("*")
                     if path.is_file() and path.suffix in {".py", ".yaml", ".yml"}
                     and "__pycache__" not in path.parts)
    hashes = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(set(paths))}
    hashes["run_ollama.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return hashes


def write_json(path, value):
    """Replace small status artifacts atomically, on the same filesystem."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_input(dataset, limit):
    """Build the exact effective input bytes before creating a new run."""
    raw = (ROOT / dataset).read_bytes()
    samples = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(samples, list) or not samples:
        raise ValueError("The released dataset must be a nonempty JSON list.")
    if limit is not None and (type(limit) is not int or not 1 <= limit <= len(samples)):
        raise ValueError("--limit must be between 1 and the dataset sample count.")
    effective = raw if limit is None else json.dumps(samples[:limit], ensure_ascii=True).encode("utf-8")
    return raw, effective, len(samples)


def main(args=None):
    """Evaluate using the current interpreter (CLI selects it beforehand)."""
    args = resolve_args(parse_args()) if args is None else args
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
            raise FileNotFoundError(f"Required project file missing: {name}")
    try:
        from models.VanillaModel import create_llm
    except ImportError as exc:
        raise RuntimeError("Cannot load the backend factory. Verify the evaluation environment.") from exc
    if not callable(create_llm):
        raise RuntimeError("Invalid inference backend factory.")

    raw, effective, count = prepare_input(dataset, args.limit)
    identity = {
        "model": profile.tag,
        "backend": profile.backend,
        "dataset": dataset,
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "config": profile.config,
        "config_sha256": hashlib.sha256((ROOT / profile.config).read_bytes()).hexdigest(),
        "mode": "full" if args.limit is None else "smoke_only",
        "sample_limit": args.limit,
        "source_sample_count": count,
        "expected_samples": count if args.limit is None else args.limit,
        "effective_input_sha256": hashlib.sha256(effective).hexdigest(),
        "environment": current_environment(),
        "source_sha256": source_hashes(),
    }
    # Keep the existing manifest fields readable by older analysis scripts.
    manifest = {**{key: value for key, value in identity.items()
                   if key not in {"environment", "source_sha256"}},
                "schema_version": SCHEMA_VERSION, "identity": identity,
                "python": identity["environment"]["python"]}
    if args.resume is not None:
        previous = load_json(args.resume / "run_manifest.json")
        if previous.get("identity") != identity:
            raise ValueError("Resume refused: source, data, configuration or environment differs.")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    prefix = profile.slug if args.limit is None else f"{profile.slug}-smoke{args.limit}"
    if args.resume is not None:
        prefix += "-resume"
    out_dir = ROOT / "output_ollama" / f"{prefix}-{timestamp}-{uuid4().hex[:8]}"
    out_dir.mkdir(parents=True, exist_ok=False)
    input_path = dataset
    if args.limit is not None:
        source = ROOT / dataset
        dest = out_dir / "smoke_input" / source.parent.name / source.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(effective)
        input_path = str(dest)
    replay_count = 0
    if args.resume is not None:
        replay_count = snapshot_prefix(args.resume, out_dir, manifest)
    write_json(out_dir / "run_manifest.json", manifest)

    env = os.environ.copy()
    env["ANTILEAKBENCH_BACKEND"] = profile.backend
    env["ANTILEAKBENCH_OLLAMA_RUN_DIR"] = str(out_dir)
    env.pop("ANTILEAKBENCH_OLLAMA_RESUME", None)
    if args.resume is not None:
        env["ANTILEAKBENCH_OLLAMA_RESUME"] = "1"
    print(f"Explicit backend: {profile.backend} / {profile.tag}\nOutput: {out_dir}", flush=True)
    if args.limit is not None:
        print(f"SMOKE TEST ONLY: first {args.limit} samples, not a full benchmark.", flush=True)
    if args.resume is not None:
        print(f"Resume: verify and replay {replay_count} completed samples; infer only the remainder.", flush=True)
    print(f"Python: {sys.executable}", flush=True)
    status_path = out_dir / "run_status.json"
    started = time.monotonic()
    write_json(status_path, {"status": "running"})
    try:
        result = subprocess.run(
            [sys.executable, "-u", str(ROOT / "main.py"),
             "--dataset_path", input_path, "--config_path", profile.config,
             "--out_dir", str(out_dir)],
            cwd=ROOT, env=env,
        )
    except KeyboardInterrupt:
        write_json(status_path, {"status": "interrupted", "attempt_seconds": time.monotonic() - started})
        print(f"Evaluation interrupted. Resume from: {out_dir}", file=sys.stderr)
        return 130
    except OSError:
        write_json(status_path, {"status": "failed_to_launch", "attempt_seconds": time.monotonic() - started})
        raise
    write_json(status_path, {"status": "process_succeeded" if result.returncode == 0 else "failed",
                             "returncode": result.returncode,
                             "attempt_seconds": time.monotonic() - started})
    if result.returncode:
        print(f"Evaluation failed. Existing journal is preserved: {out_dir}", file=sys.stderr)
    else:
        print("Evaluation process exited successfully. Check the JSON and log files.")
    return result.returncode


def cli():
    """Choose an environment explicitly; do not upgrade a validated environment."""
    args = resolve_args(parse_args())
    if args.list_models or args.list_datasets:
        return main(args)
    profile = get_profile(args.model)
    if args.setup_env:
        if args.python or args.limit is not None:
            raise ValueError("Use --setup-env with --model only (no evaluation or interpreter override).")
        print(f"Compatible environment: {setup_environment(ROOT, profile.backend)}")
        return 0
    python = select_python(ROOT, profile.backend, args.python)
    if os.path.normcase(str(python)) != os.path.normcase(str(Path(sys.executable).absolute())):
        print(f"Selecting compatible Python: {python}", flush=True)
        return subprocess.run([str(python), "-u", str(ROOT / "run_ollama.py"), *sys.argv[1:]]).returncode
    return main(args)


if __name__ == "__main__":
    try:
        raise SystemExit(cli())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"Evaluation stopped: {exc}") from exc
