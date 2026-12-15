"""Offline tests of the new model profile, native chat and release selection."""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from LLMs import OllamaChatLLM as chat
from LLMs.ollama_profiles import LLAMA, QWEN3, QWEN38, PROFILES, get_profile
from models.VanillaModel import create_llm
import run_ollama


class FakeTokenizer:
    """One character per token for deterministic synthetic tests."""

    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=[ord(char) for char in text])

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


def args(profile=QWEN38):
    return SimpleNamespace(batch_size=1, llm_params=SimpleNamespace(
        model_name=profile.tag, do_sample=False, num_beams=1, max_length=3500,
    ))


def server_info():
    return {
        "model_info": {"general.architecture": "qwen35", "qwen35.context_length": 262144},
        "thinking": {"values": [False, "low", "medium", "xhigh"], "default": "medium"},
    }


def installed_model():
    return {"name": QWEN38.tag, "digest": "fixture", "details": {"quantization_level": "Q4_K_M"}}


class ProfileTests(unittest.TestCase):
    def test_exact_profiles(self):
        self.assertIs(get_profile(LLAMA.tag), LLAMA)
        self.assertIs(get_profile(QWEN38.tag), QWEN38)
        self.assertIs(get_profile(QWEN3.tag), QWEN3)
        self.assertEqual(set(PROFILES), {LLAMA.tag, QWEN3.tag, QWEN38.tag})
        with self.assertRaises(ValueError):
            get_profile("unsupported")

    def test_native_chat_factory(self):
        stub = Mock()
        with patch.dict(os.environ, {"ANTILEAKBENCH_BACKEND": "ollama-chat"}), patch.dict(
            sys.modules, {"LLMs.LLM": None, "LLMs.OllamaChatLLM": SimpleNamespace(OllamaChatLLM=stub)}
        ):
            self.assertIs(create_llm("args"), stub.return_value)

    def test_preflight_confirmed_thinking_capability(self):
        with patch.object(chat, "request_json", side_effect=[
            {"version": "test"}, {"models": [installed_model()]}, server_info()
        ]):
            self.assertEqual(chat.preflight(QWEN38)["model_digest"], "fixture")

    def test_qwen3_boolean_thinking_control(self):
        info = {
            "model_info": {
                "general.architecture": "qwen3",
                "qwen3.context_length": 40960,
            },
            "thinking": {"values": [False, True], "default": True},
        }
        entry = dict(installed_model(), name=QWEN3.tag)
        with patch.object(chat, "request_json", side_effect=[
            {"version": "0.40.22"}, {"models": [entry]}, info,
        ]):
            metadata = chat.preflight(QWEN3)
        self.assertEqual(metadata["architecture"], "qwen3")
        self.assertEqual(metadata["reported_context_length"], 40960)
        self.assertIs(metadata["thinking"], False)

    def test_preflight_refuses_unconfirmed_non_thinking(self):
        info = server_info()
        info["thinking"]["values"] = ["medium"]
        with patch.object(chat, "request_json", side_effect=[
            {"version": "test"}, {"models": [installed_model()]}, info
        ]), self.assertRaisesRegex(RuntimeError, "think=false"):
            chat.preflight(QWEN38)

    def test_wrong_architecture_rejected(self):
        info = server_info()
        info["model_info"]["general.architecture"] = "other"
        with patch.object(chat, "request_json", side_effect=[
            {"version": "test"}, {"models": [installed_model()]}, info
        ]), self.assertRaisesRegex(RuntimeError, "architecture"):
            chat.preflight(QWEN38)

    def test_pinned_tokenizer_checksum(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            path.write_bytes(b"fixture")
            tokenizer = Mock()
            download = Mock(return_value=str(path))
            loader = Mock(return_value=tokenizer)
            with patch.dict(sys.modules, {
                "huggingface_hub": SimpleNamespace(hf_hub_download=download),
                "tokenizers": SimpleNamespace(Tokenizer=SimpleNamespace(from_file=loader), __version__="fixture"),
            }):
                with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
                    chat.load_tokenizer(QWEN38)
                profile = replace(QWEN38, tokenizer_sha256=hashlib.sha256(b"fixture").hexdigest())
                actual, metadata = chat.load_tokenizer(profile)
                self.assertIs(actual, tokenizer)
                self.assertEqual(metadata["tokenizer_sha256"], profile.tokenizer_sha256)
                self.assertEqual(download.call_args.kwargs["revision"], QWEN38.tokenizer_revision)
                self.assertFalse(download.call_args.kwargs["token"])
                tokenizer.no_truncation.assert_called_once()
                tokenizer.no_padding.assert_called_once()


    def test_qwen3_uses_its_own_tokenizer_pin(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            path.write_bytes(b"qwen3 fixture")
            profile = replace(
                QWEN3, tokenizer_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
            )
            download = Mock(return_value=str(path))
            tokenizer = Mock()
            with patch.dict(sys.modules, {
                "huggingface_hub": SimpleNamespace(hf_hub_download=download),
                "tokenizers": SimpleNamespace(
                    Tokenizer=SimpleNamespace(from_file=Mock(return_value=tokenizer)),
                    __version__="fixture",
                ),
            }):
                actual, metadata = chat.load_tokenizer(profile)
            self.assertIs(actual, tokenizer)
            self.assertEqual(download.call_args.kwargs["repo_id"], "Qwen/Qwen3-8B")
            self.assertEqual(download.call_args.kwargs["revision"], QWEN3.tokenizer_revision)
            self.assertEqual(metadata["tokenizer_sha256"], profile.tokenizer_sha256)
            self.assertNotEqual(QWEN3.tokenizer_sha256, QWEN38.tokenizer_sha256)


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for ctx in (patch.dict(os.environ, {"ANTILEAKBENCH_OLLAMA_RUN_DIR": str(self.root)}),
                    patch.object(chat, "preflight", return_value={}),
                    patch.object(chat, "load_tokenizer", return_value=(FakeTokenizer(), {}))):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.model = chat.OllamaChatLLM(args())

    def test_head_tail_before_native_chat(self):
        prompt = "a" * 2000 + "b" * 2000 + "c" * 2000
        self.assertEqual(chat.prepare_prompt(FakeTokenizer(), prompt, 3500, 128),
                         ("a" * 1750 + "c" * 1750, 6000, 3500, True))
        self.assertEqual(chat.prepare_prompt(FakeTokenizer(), "x" * 3500, 3500, 128)[3], False)

    def test_chat_payload_and_record(self):
        reply = {"model": QWEN38.tag, "done": True, "message": {"content": " Answer "},
                 "prompt_eval_count": 20, "eval_count": 2, "done_reason": "stop"}
        with patch.object(chat, "request_json", return_value=reply) as request:
            self.assertEqual(self.model.generate(["Question"], 128), ["Answer"])
        endpoint, payload = request.call_args.args
        self.assertEqual(endpoint, "/api/chat")
        self.assertEqual(payload["messages"], [{"role": "user", "content": "Question"}])
        self.assertIs(payload["think"], False)
        self.assertEqual(payload["options"]["draft_num_predict"], 0)
        self.assertEqual(payload["options"]["num_predict"], 128)
        self.assertEqual(payload["options"]["num_ctx"], 4096)
        record = json.loads((self.root / "completed_samples.jsonl").read_text())
        self.assertEqual(record["response"], "Answer")

    def test_qwen3_native_chat_payload(self):
        # A separate output directory prevents reuse of another model's journal.
        directory = self.root / "qwen3"
        directory.mkdir()
        with patch.dict(os.environ, {"ANTILEAKBENCH_OLLAMA_RUN_DIR": str(directory)}):
            model = chat.OllamaChatLLM(args(QWEN3))
        reply = {
            "model": QWEN3.tag,
            "done": True,
            "message": {"content": " Answer ", "thinking": ""},
            "prompt_eval_count": 20,
            "eval_count": 2,
            "done_reason": "stop",
        }
        with patch.object(chat, "request_json", return_value=reply) as request:
            self.assertEqual(model.generate(["Question"], 128), ["Answer"])
        endpoint, payload = request.call_args.args
        self.assertEqual(endpoint, "/api/chat")
        self.assertEqual(payload["model"], QWEN3.tag)
        self.assertEqual(payload["messages"], [{"role": "user", "content": "Question"}])
        self.assertIs(payload["think"], False)
        self.assertNotIn("draft_num_predict", payload["options"])
        self.assertEqual(payload["options"]["temperature"], 0.0)
        self.assertEqual(payload["options"]["num_ctx"], 4096)
        metadata = json.loads((directory / "backend_metadata.json").read_text())
        self.assertEqual(metadata["adapter_revision"], "1.2.1")
        self.assertNotIn("draft_num_predict", metadata["generation_options_qa"])

    def test_generation_options_are_profile_specific(self):
        small = chat.generation_options(128, QWEN3)
        large = chat.generation_options(128, QWEN38)
        self.assertEqual(large.pop("draft_num_predict"), 0)
        self.assertEqual(small, large)
        self.assertEqual(small["num_predict"], 128)

    def test_thinking_output_is_not_scored(self):
        reply = {"model": QWEN38.tag, "done": True,
                 "message": {"content": "Answer", "thinking": "unexpected"}}
        with patch.object(chat, "request_json", return_value=reply):
            with self.assertRaisesRegex(RuntimeError, "thinking"):
                self.model.generate(["Question"], 128)
        self.assertFalse((self.root / "completed_samples.jsonl").exists())

    def test_suspected_truncation_is_rejected(self):
        reply = {"model": QWEN38.tag, "done": True, "message": {"content": "Answer"},
                 "prompt_eval_count": 1}
        with patch.object(chat, "request_json", return_value=reply):
            with self.assertRaisesRegex(RuntimeError, "Server prompt count"):
                self.model.generate(["Question"], 128)

    def test_completion_budget_is_preserved(self):
        with self.assertRaises(ValueError):
            self.model.generate(["Question"], 129)
        self.assertEqual(chat.generation_options(5, QWEN38)["num_predict"], 5)


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in (run_ollama.DATASET, QWEN3.config, QWEN38.config, LLAMA.config, "main.py",
                     "LLMs/OllamaLLM.py", "models/VanillaModel.py"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("[]", encoding="utf-8")
        self.data = self.root / run_ollama.DATASET
        self.data.write_text(json.dumps([{"id": 1}, {"id": 2}, {"id": 3}]), encoding="utf-8")
        ctx = patch.object(run_ollama, "ROOT", self.root)
        ctx.start()
        self.addCleanup(ctx.stop)

    def invoke(self, argv):
        with patch.object(sys, "argv", ["run_ollama.py", *argv]), patch.object(
            run_ollama.subprocess, "run", return_value=SimpleNamespace(returncode=0)
        ) as process:
            self.assertEqual(run_ollama.main(), 0)
        return process.call_args

    def test_default_preserves_llama_configuration(self):
        call = self.invoke([])
        command = call.args[0]
        self.assertEqual(command[3:7], ["--dataset_path", run_ollama.DATASET, "--config_path", LLAMA.config])
        self.assertEqual(call.kwargs["env"]["ANTILEAKBENCH_BACKEND"], "ollama")

    def test_qwen_smoke_does_not_modify_release(self):
        before = self.data.read_bytes()
        call = self.invoke(["--model", QWEN38.tag, "--limit", "2"])
        command = call.args[0]
        self.assertEqual(command[6], QWEN38.config)
        self.assertEqual(call.kwargs["env"]["ANTILEAKBENCH_BACKEND"], "ollama-chat")
        self.assertEqual(json.loads(Path(command[4]).read_text()), [{"id": 1}, {"id": 2}])
        self.assertEqual(before, self.data.read_bytes())
        manifest = json.loads((Path(command[-1]) / "run_manifest.json").read_text())
        self.assertEqual(manifest["mode"], "smoke_only")
        self.assertEqual(manifest["sample_limit"], 2)

    def test_qwen3_selects_its_own_config_and_output(self):
        call = self.invoke(["--model", QWEN3.tag, "--limit", "3"])
        command = call.args[0]
        self.assertEqual(command[6], QWEN3.config)
        self.assertTrue(Path(command[-1]).name.startswith("qwen3-8b-smoke3-"))
        manifest = json.loads((Path(command[-1]) / "run_manifest.json").read_text())
        self.assertEqual(manifest["model"], QWEN3.tag)
        self.assertEqual(manifest["mode"], "smoke_only")

    def test_unreleased_dataset_is_rejected(self):
        with self.assertRaises(ValueError):
            run_ollama.select_dataset("main.py")


if __name__ == "__main__":
    unittest.main()
