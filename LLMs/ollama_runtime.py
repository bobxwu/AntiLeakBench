"""Select an existing compatible Python environment without upgrading it."""

from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

# These versions describe the already tested local evaluation environments.
COMMON = {
    "numpy": "1.26.4", "scipy": "1.13.1", "scikit-learn": "1.5.2",
    "pyyaml": "6.0.2", "pyyaml-include": "1.3.2", "tqdm": "4.66.5",
}
LLAMA = dict(COMMON, transformers="4.43.2", tokenizers="0.19.1", protobuf="3.20.0",
             sentencepiece="0.2.0")
CHAT = dict(COMMON, tokenizers="0.22.2", huggingface_hub="0.36.2")
ENV_NAMES = {"ollama": ".venv-antileak", "ollama-chat": ".venv-ollama-chat"}
OVERRIDES = {
    "ollama": "ANTILEAKBENCH_LLAMA_PYTHON",
    "ollama-chat": "ANTILEAKBENCH_CHAT_PYTHON",
}


def canonical(name):
    return name.lower().replace("_", "-").replace(".", "-")


def current_environment():
    """Capture dependency versions without storing local file or credential paths."""
    return {
        "python": platform.python_version(),
        "platform": {"system": sys.platform,
                     "release": os.uname().release if hasattr(os, "uname") else list(sys.getwindowsversion())},
        "packages": {canonical(d.metadata["Name"]): d.version for d in distributions()
                     if d.metadata.get("Name")},
    }


def environment_matches(info, backend):
    expected = LLAMA if backend == "ollama" else CHAT
    return info["python"].startswith("3.12.") and all(
        info["packages"].get(canonical(name)) == version
        for name, version in expected.items()
    )


def select_python(root, backend, explicit=None):
    """Prefer the current compatible interpreter or the selected local environment."""
    if backend not in ENV_NAMES:
        raise ValueError(f"Unsupported environment backend: {backend}")
    override = explicit or os.environ.get(OVERRIDES[backend])
    candidates = [Path(override)] if override else [
        Path(sys.executable),
        root / ENV_NAMES[backend] / ("Scripts/python.exe" if os.name == "nt" else "bin/python"),
    ]
    probe = (
        "import json; from LLMs.ollama_runtime import current_environment; "
        "print(json.dumps(current_environment()))"
    )
    for candidate in candidates:
        candidate = candidate.expanduser().absolute()
        if not candidate.is_file():
            continue
        try:
            if candidate == Path(sys.executable).absolute():
                info = current_environment()
            else:
                output = subprocess.check_output(
                    [str(candidate), "-c", probe], cwd=root, text=True, timeout=30
                )
                info = json.loads(output)
            if environment_matches(info, backend):
                return candidate
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            continue
    raise RuntimeError(
        f"No compatible Python 3.12 environment found for {backend}. "
        f"Use --python PATH or set {OVERRIDES[backend]}; see docs/ollama-resume.md. "
        "No packages were installed or upgraded."
    )


def setup_environment(root, backend):
    """Create a new local venv only on explicit request; never upgrade an existing one."""
    import struct
    import venv

    if backend not in ENV_NAMES:
        raise ValueError(f"Unsupported environment backend: {backend}")
    if sys.version_info[:2] != (3, 12) or struct.calcsize("P") != 8:
        raise RuntimeError("Environment setup requires 64-bit Python 3.12.")
    target = root / ENV_NAMES[backend]
    interpreter = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if target.exists():
        # Reuse only a compatible existing environment; never repair it in place.
        return select_python(root, backend, interpreter)
    requirements = root / ("requirements-ollama.txt" if backend == "ollama" else "requirements-ollama-chat.txt")
    if not requirements.is_file():
        raise FileNotFoundError(f"Missing requirements: {requirements.name}")
    venv.EnvBuilder(with_pip=True).create(target)
    subprocess.run([str(interpreter), "-m", "pip", "install", "-r", str(requirements)], cwd=root, check=True)
    subprocess.run([str(interpreter), "-m", "pip", "check"], cwd=root, check=True)
    return select_python(root, backend, interpreter)
