"""Optional local inference adapter for the original Llama 2 chat configuration."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

BASE_URL = "http://127.0.0.1:11434"
MODEL = "llama2:7b-chat-q4_K_M"
ORIGINAL_MODEL = "meta-llama/Llama-2-7b-chat-hf"
CONTEXT_WINDOW = 4096
LOGGER = logging.getLogger(__name__)

# Verify public tokenizer artifacts against the original model repository's
# published Git object identifiers. No model weights are downloaded.
TOKENIZER_REPO = "hf-internal-testing/llama-tokenizer"
ORIGINAL_JSON_GIT_BLOB = "a6e931b92caff4c79c5c56282f1e89569a0ae558"
ORIGINAL_VOCAB_SHA256 = "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347"


def git_blob_sha1(data):
    """Calculate the Git blob ID for a non-LFS file."""
    return hashlib.sha1(
        b"blob " + str(len(data)).encode("ascii") + b"\0" + data
    ).hexdigest()


def load_tokenizer():
    """Load a verified tokenizer without downloading model weights or using credentials."""
    try:
        import transformers
        import tokenizers
        from transformers import LlamaTokenizerFast
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Tokenizer dependencies are missing. Install transformers==4.43.2 "
            "and sentencepiece==0.2.0 in the existing evaluation environment."
        ) from exc

    def fetch(filename):
        # Cache-first, no login and no download of model weights.
        try:
            return Path(
                hf_hub_download(
                    TOKENIZER_REPO, filename, token=False, local_files_only=True
                )
            )
        except Exception:
            return Path(hf_hub_download(TOKENIZER_REPO, filename, token=False))

    # Prefer an exact byte match to the original serialized fast tokenizer.
    # A public artifact with a different Git blob is not accepted as identical.
    try:
        json_path = fetch("tokenizer.json")
        json_matches = git_blob_sha1(json_path.read_bytes()) == ORIGINAL_JSON_GIT_BLOB
    except Exception as exc:
        LOGGER.warning("Could not retrieve the public fast tokenizer JSON: %s", exc)
        json_matches = False

    kwargs = dict(
        add_bos_token=True,
        add_eos_token=False,
        legacy=True,
        clean_up_tokenization_spaces=False,
        model_max_length=CONTEXT_WINDOW,
    )
    if json_matches:
        tokenizer = LlamaTokenizerFast(tokenizer_file=str(json_path), **kwargs)
        provenance = {
            "tokenizer_mode": "verified_original_fast_json",
            "tokenizer_git_blob": ORIGINAL_JSON_GIT_BLOB,
            "tokenizer_sha256": hashlib.sha256(json_path.read_bytes()).hexdigest(),
        }
    else:
        # Reconstruct a fast tokenizer from the byte-identical SentencePiece
        # vocabulary if the public serialized JSON differs. This preserves
        # vocabulary and the upstream algorithm, not a claim of exact tokenizer
        # implementation equivalence for every possible string.
        try:
            vocab = fetch("tokenizer.model")
        except Exception as exc:
            raise RuntimeError(
                "Cannot obtain the verified Llama 2 tokenizer artifact. "
                "Check network access or the Hugging Face cache; "
                "no alternate inference model was selected."
            ) from exc
        if hashlib.sha256(vocab.read_bytes()).hexdigest() != ORIGINAL_VOCAB_SHA256:
            raise RuntimeError("Llama 2 vocabulary checksum mismatch; evaluation stopped.")
        tokenizer = LlamaTokenizerFast(vocab_file=str(vocab), from_slow=True, **kwargs)
        provenance = {
            "tokenizer_mode": "fast_reconstructed_from_verified_original_vocabulary",
            "tokenizer_sha256": ORIGINAL_VOCAB_SHA256,
        }
        LOGGER.warning(
            "Public tokenizer JSON is not verified as identical; using a fast tokenizer "
            "reconstructed from the checksum-verified original Llama vocabulary."
        )

    if (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.unk_token_id) != (1, 2, 0):
        raise RuntimeError("Unexpected Llama tokenizer special token IDs.")
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    provenance.update({
        "tokenizer_source": TOKENIZER_REPO,
        "transformers_version": transformers.__version__,
        "tokenizers_version": tokenizers.__version__,
    })
    return tokenizer, provenance


def prepare_prompt(tokenizer, prompt, limit, max_new_tokens):
    """Mirror upstream head/tail truncation BEFORE adding the instruction wrapper."""
    # Apply the original token limit before adding the instruction wrapper.
    ids = tokenizer.encode(prompt, add_special_tokens=True, truncation=False)
    original_count = len(ids)
    if original_count > limit:
        half = limit // 2
        # The upstream decodes the two halves independently and joins them
        # without inserting an extra separator. Preserve that behavior.
        prompt = (
            tokenizer.decode(ids[:half], skip_special_tokens=True)
            + tokenizer.decode(ids[-half:], skip_special_tokens=True)
        )
    wrapped = "[INST]" + prompt + "[/INST]"
    wrapped_count = len(tokenizer.encode(wrapped, add_special_tokens=True, truncation=False))
    # Budget the completion as well. Do not silently increase context or cut
    # the prompt further if the measured budget cannot fit the model window.
    if wrapped_count + max_new_tokens > CONTEXT_WINDOW:
        raise RuntimeError(
            "Prepared prompt plus generation budget exceeds the model context; "
            "evaluation stopped before inference."
        )
    return wrapped, original_count, wrapped_count, original_count > limit


def request_json(endpoint, payload=None, timeout=30):
    """Use the local API without system proxies, credentials or new dependencies."""
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        BASE_URL + endpoint, data=body, headers={"Content-Type": "application/json"}
    )
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=timeout) as reply:
            result = json.load(reply)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
    except (URLError, OSError) as exc:
        raise RuntimeError(
            "Cannot reach local Ollama. Start 'ollama serve' and check its logs."
        ) from exc
    if not isinstance(result, dict) or result.get("error"):
        raise RuntimeError(f"Invalid Ollama response: {result!r}")
    return result


def preflight():
    """Require the exact local model; never select or download an alternative."""
    version = request_json("/api/version")
    entries = request_json("/api/tags").get("models", [])
    entry = next(
        (m for m in entries if (m.get("name") or m.get("model")) == MODEL), None
    )
    if entry is None:
        raise RuntimeError(f"Required local model missing. Run: ollama pull {MODEL}")
    if str(entry.get("details", {}).get("quantization_level", "")).upper() != "Q4_K_M":
        raise RuntimeError("Installed model does not report the expected Q4_K_M quantization.")
    if not entry.get("digest"):
        raise RuntimeError("The local model digest could not be verified.")
    return {
        "backend": "ollama",
        "server_version": version.get("version"),
        "model": MODEL,
        "model_digest": entry["digest"],
        "model_details": entry.get("details", {}),
        "original_model": ORIGINAL_MODEL,
        "context_window": CONTEXT_WINDOW,
        "comparison_status": "alternative_quantized_run_not_exact_reproduction",
    }


class OllamaLLM:
    """Implement the existing LLM.generate contract without loading HF model weights."""

    def __init__(self, args):
        params = args.llm_params
        # Reject unsupported settings rather than silently changing the experiment.
        if params.model_name.lower() != ORIGINAL_MODEL.lower():
            raise ValueError(
                "This contribution supports the original Llama 2 7B Chat configuration only."
            )
        if params.do_sample is not False or params.num_beams != 1:
            raise ValueError(
                "This adapter supports the original greedy-decoding configuration only."
            )
        self.max_length = int(params.max_length)
        if self.max_length != 3500 or int(args.batch_size) != 1:
            raise ValueError(
                "Expected the original max_length=3500 and batch_size=1 configuration."
            )
        self.metadata = preflight()
        self.tokenizer, tokenizer_metadata = load_tokenizer()
        self.metadata.update(tokenizer_metadata)
        self.metadata.update({
            "original_prompt_limit": self.max_length,
            "original_temperature": params.temperature,
            "decoding": "greedy",
            "raw": True,
            "repeat_penalty": 1.0,
            "prompt_length_note": (
                "Upstream head/tail truncation is applied before wrapping; "
                "Ollama tokenization and stop behavior may differ."
            ),
            "adapter_revision": "1.1.1",
            "prompt_truncation": "upstream_head_tail_before_wrapper",
        })
        self.run_dir = os.environ.get("ANTILEAKBENCH_OLLAMA_RUN_DIR")
        if not self.run_dir:
            raise RuntimeError("Use run_ollama.py to keep backend results separate.")
        self.metadata_path = Path(self.run_dir) / "backend_metadata.json"
        self.metadata_path.write_text(
            json.dumps(self.metadata, indent=2) + "\n", encoding="utf-8"
        )
        self.checkpoint_path = Path(self.run_dir) / "completed_samples.jsonl"
        if self.checkpoint_path.exists():
            raise RuntimeError(
                "Run directory already contains a sample journal. Use run_ollama.py to start a fresh run."
            )
        self.completed = 0

    def generate(self, batched_prompts, max_new_tokens):
        """Return one generated answer for each prompt, in the original order."""
        if not isinstance(max_new_tokens, int) or not 0 < max_new_tokens <= 128:
            raise ValueError("Unsupported generation limit for this adapter.")
        responses = []
        for prompt in batched_prompts:
            # Prepare the prompt before inference and avoid double chat templating.
            wrapped, original_count, wrapped_count, was_truncated = prepare_prompt(
                self.tokenizer, prompt, self.max_length, max_new_tokens
            )
            if was_truncated:
                LOGGER.info(
                    "Sample %d: upstream head/tail truncation "
                    "(%d original tokens, %d wrapped tokens)",
                    self.completed + 1, original_count, wrapped_count,
                )
            options = {
                "num_ctx": CONTEXT_WINDOW,
                "num_predict": max_new_tokens,
                "temperature": 0.0,
                "top_k": 1,
                "top_p": 1.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
            }
            # Ollama tokenization and stop handling can still differ from
            # Transformers even after local prompt preparation.
            result = request_json(
                "/api/generate",
                {
                    "model": MODEL,
                    "prompt": wrapped,
                    "raw": True,
                    "stream": False,
                    "options": options,
                    "keep_alive": "5m",
                },
                timeout=600,
            )
            if result.get("done") is not True or not isinstance(result.get("response"), str):
                raise RuntimeError(
                    "Incomplete Ollama generation; evaluation stopped without substituting blank answers."
                )
            if result.get("model") != MODEL:
                raise RuntimeError("Unexpected model in the Ollama response.")
            # Retain server counts as diagnostics; a wrapped prompt may be
            # longer than the original pre-wrapper token limit.
            if result.get("truncated") is True:
                raise RuntimeError("Ollama reported a truncated prompt; evaluation stopped.")
            response = result["response"].strip()
            # Journal completed answers for interrupted-run diagnostics.
            # Never reuse a partial journal as a completed benchmark.
            record = {
                "sample_number": self.completed + 1,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "original_prompt_tokens": original_count,
                "prepared_prompt_tokens": wrapped_count,
                "head_tail_truncated": was_truncated,
                "ollama_prompt_eval_count": result.get("prompt_eval_count"),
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
