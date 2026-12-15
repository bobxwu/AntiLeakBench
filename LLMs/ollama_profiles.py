"""Explicit model profiles for the optional local evaluation backend."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelProfile:
    """Keep model-specific tokenization and execution choices together."""

    tag: str
    backend: str
    config: str
    slug: str
    architecture: str
    tokenizer_repo: str = ""
    tokenizer_revision: str = ""
    tokenizer_sha256: str = ""
    disable_draft_prediction: bool = False


LLAMA = ModelProfile(
    tag="llama2:7b-chat-q4_K_M",
    backend="ollama",
    config="configs/llama-2-7b-chat.yaml",
    slug="llama2-q4_K_M",
    architecture="llama",
)
QWEN3 = ModelProfile(
    tag="qwen3:8b",
    backend="ollama-chat",
    config="configs/ollama-qwen3-8b.yaml",
    slug="qwen3-8b",
    architecture="qwen3",
    tokenizer_repo="Qwen/Qwen3-8B",
    tokenizer_revision="47719a242beab8f9aecc40ce3928b034dd5dd559",
    tokenizer_sha256="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
)
QWEN38 = ModelProfile(
    tag="qwen3.8:27b",
    backend="ollama-chat",
    config="configs/ollama-qwen3.8-27b.yaml",
    slug="qwen3.8-27b",
    architecture="qwen35",
    tokenizer_repo="Qwen/Qwen3.8-27B",
    tokenizer_revision="366a23fd246985933964e9d21ac63eb3a93190ab",
    tokenizer_sha256="0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    disable_draft_prediction=True,
)
PROFILES = {profile.tag: profile for profile in (LLAMA, QWEN3, QWEN38)}


def get_profile(tag: str) -> ModelProfile:
    """Reject unknown tags instead of guessing their tokenizer or template."""
    if tag not in PROFILES:
        raise ValueError(f"Unsupported model: {tag}. Supported: {', '.join(PROFILES)}")
    return PROFILES[tag]


def released_datasets(root: Path) -> list[Path]:
    """Discover existing released JSON datasets without changing their files."""
    return sorted(path for path in (root / "releases").glob("*/*.json") if path.is_file())
