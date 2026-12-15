"""Native Ollama chat adapter for explicitly supported model profiles."""

import hashlib
import json
import os
from pathlib import Path

from LLMs.OllamaLLM import request_json
from LLMs.ollama_profiles import get_profile

PROMPT_LIMIT = 3500
CONTEXT_WINDOW = 4096
# Reserve space for the server-owned chat renderer, not additional user text.
RENDER_RESERVE = 256


def preflight(profile):
    """Verify the installed model and explicit non-thinking capability."""
    version = request_json("/api/version").get("version")
    models = request_json("/api/tags").get("models", [])
    model = next(
        (entry for entry in models if (entry.get("name") or entry.get("model")) == profile.tag),
        None,
    )
    if not model or not model.get("digest"):
        raise RuntimeError(f"Required installed model not found: {profile.tag}")
    details = model.get("details", {})
    if details.get("quantization_level", "").upper() != "Q4_K_M":
        raise RuntimeError("The installed model is not the supported Q4_K_M variant.")
    info = request_json("/api/show", {"model": profile.tag})
    model_info = info.get("model_info", {})
    architecture = model_info.get("general.architecture", details.get("family"))
    if architecture != profile.architecture:
        raise RuntimeError(f"Unexpected model architecture: {architecture!r}")
    values = (info.get("thinking") or {}).get("values", [])
    if not any(value is False for value in values):
        raise RuntimeError("Ollama did not confirm support for think=false. No fallback is allowed.")
    max_context = model_info.get(f"{architecture}.context_length", details.get("context_length"))
    if isinstance(max_context, int) and max_context < CONTEXT_WINDOW:
        raise RuntimeError("The installed model cannot support the evaluation context window.")
    return {
        "backend": "ollama-chat",
        "server_version": version,
        "model": profile.tag,
        "model_digest": model["digest"],
        "model_details": details,
        "architecture": architecture,
        "reported_context_length": max_context,
        "thinking": False,
        "thinking_capabilities": info.get("thinking"),
        "server_template": info.get("template"),
        "server_parameters": info.get("parameters"),
    }


def load_tokenizer(profile):
    """Read the pinned public tokenizer JSON without loading model weights."""
    from huggingface_hub import hf_hub_download
    import tokenizers
    from tokenizers import Tokenizer

    kwargs = {
        "repo_id": profile.tokenizer_repo,
        "filename": "tokenizer.json",
        "revision": profile.tokenizer_revision,
        "token": False,
    }
    try:
        path = Path(hf_hub_download(**kwargs, local_files_only=True))
    except Exception:
        path = Path(hf_hub_download(**kwargs))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != profile.tokenizer_sha256:
        raise RuntimeError("Tokenizer checksum mismatch; refusing unverified tokenizer data.")
    try:
        tokenizer = Tokenizer.from_file(str(path))
    except Exception as exc:
        raise RuntimeError(
            "The installed tokenizers package cannot load this model's tokenizer. "
            "Use a separate compatible evaluation environment; do not upgrade the Llama baseline."
        ) from exc
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer, {
        "tokenizer_source": profile.tokenizer_repo,
        "tokenizer_revision": profile.tokenizer_revision,
        "tokenizer_sha256": digest,
        "tokenizers_version": tokenizers.__version__,
        "tokenizer_mode": "pinned_public_tokenizer_json",
    }


def prepare_prompt(tokenizer, prompt, limit, max_new_tokens):
    """Apply upstream-style head/tail truncation using this model's token IDs."""
    ids = tokenizer.encode(prompt, add_special_tokens=True).ids
    original_count = len(ids)
    truncated = original_count > limit
    if truncated:
        half = limit // 2
        prompt = tokenizer.decode(ids[:half], skip_special_tokens=True) + tokenizer.decode(
            ids[-half:], skip_special_tokens=True
        )
    prepared_count = len(tokenizer.encode(prompt, add_special_tokens=True).ids)
    # The native renderer is applied on the server. Its exact token count is
    # unavailable locally, so retain a conservative allowance and check the reply.
    if prepared_count + max_new_tokens + RENDER_RESERVE > CONTEXT_WINDOW:
        raise RuntimeError("Prompt exceeds the local chat context budget.")
    return prompt, original_count, prepared_count, truncated


def generation_options(max_new_tokens, profile):
    """Use common greedy settings and disable drafting where applicable."""
    options = {
        "num_ctx": CONTEXT_WINDOW,
        "num_predict": max_new_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    }
    # The 27B profile advertises draft prediction; the 8B profile does not.
    if profile.disable_draft_prediction:
        options["draft_num_predict"] = 0
    return options


class OllamaChatLLM:
    """Implement the existing generate interface without a model-specific wrapper."""

    def __init__(self, args):
        params = args.llm_params
        self.profile = get_profile(params.model_name)
        if self.profile.backend != "ollama-chat":
            raise ValueError("The selected profile does not use native chat.")
        if params.do_sample is not False or params.num_beams != 1:
            raise ValueError("Only the original greedy evaluation settings are supported.")
        if int(params.max_length) != PROMPT_LIMIT or int(args.batch_size) != 1:
            raise ValueError("Expected max_length=3500 and batch_size=1.")
        run_dir = os.environ.get("ANTILEAKBENCH_OLLAMA_RUN_DIR")
        if not run_dir or not Path(run_dir).is_dir():
            raise RuntimeError("Use run_ollama.py to create an independent output directory.")
        self.run_dir = Path(run_dir)
        self.checkpoint_path = self.run_dir / "completed_samples.jsonl"
        if self.checkpoint_path.exists():
            raise RuntimeError("The output directory already contains a sample journal.")
        metadata = preflight(self.profile)
        self.tokenizer, provenance = load_tokenizer(self.profile)
        metadata.update(provenance)
        metadata.update({
            "adapter_revision": "1.2.1",
            "context_window": CONTEXT_WINDOW,
            "original_prompt_limit": PROMPT_LIMIT,
            "render_reserve": RENDER_RESERVE,
            "prompt_truncation": "model_specific_head_tail_before_native_chat",
            "comparison_status": "alternative_model_evaluation_not_paper_reproduction",
            "generation_options_qa": generation_options(128, self.profile),
            "generation_options_mc": generation_options(5, self.profile),
            "chat_rendering": "ollama_native",
            "tokenizer_note": "Public tokenizer bytes verified; exact parity with the GGUF runtime is unverified.",
        })
        (self.run_dir / "backend_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        self.completed = 0

    def generate(self, batched_prompts, max_new_tokens):
        """Submit independent user messages and retain only completed answers."""
        if type(max_new_tokens) is not int or not 0 < max_new_tokens <= 128:
            raise ValueError("Unsupported generation token budget.")
        responses = []
        for original in batched_prompts:
            prompt, original_count, count, truncated = prepare_prompt(
                self.tokenizer, original, PROMPT_LIMIT, max_new_tokens
            )
            payload = {
                "model": self.profile.tag,
                "messages": [{"role": "user", "content": prompt}],
                "think": False,
                "stream": False,
                "options": generation_options(max_new_tokens, self.profile),
                "keep_alive": "5m",
            }
            result = request_json("/api/chat", payload, timeout=600)
            message = result.get("message")
            if (
                result.get("done") is not True
                or result.get("model") != self.profile.tag
                or not isinstance(message, dict)
                or not isinstance(message.get("content"), str)
            ):
                raise RuntimeError("Incomplete or unexpected Ollama chat response.")
            if message.get("thinking") or message.get("tool_calls"):
                raise RuntimeError("Unexpected thinking or tool output in the non-thinking evaluation.")
            server_count = result.get("prompt_eval_count")
            if (
                result.get("truncated") is True
                or type(server_count) is not int
                or server_count < count
                or server_count + max_new_tokens > CONTEXT_WINDOW
            ):
                raise RuntimeError("Server prompt count is missing or inconsistent with the local budget.")
            # Equal counts do not prove token-ID parity. Save both for audit.
            response = message["content"].strip()
            record = {
                "sample_number": self.completed + 1,
                "prompt_sha256": hashlib.sha256(original.encode("utf-8")).hexdigest(),
                "original_prompt_tokens": original_count,
                "prepared_prompt_tokens": count,
                "head_tail_truncated": truncated,
                "ollama_prompt_eval_count": server_count,
                "ollama_prompt_eval_cached_count": result.get("prompt_eval_cached_count"),
                "ollama_eval_count": result.get("eval_count"),
                "done_reason": result.get("done_reason"),
                "response": response,
            }
            with self.checkpoint_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            self.completed += 1
            responses.append(response)
        return responses
