"""Offline regression tests for resume safety and environment selection."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from LLMs import ollama_resume as resume
from LLMs import ollama_runtime as runtime
import run_ollama


class FakeAdapter:
    """Simulate the existing journal-writing interface, without model inference."""

    def __init__(self, path):
        self.checkpoint_path = path / resume.JOURNAL
        self.completed = 0
        self.calls = []

    def generate(self, prompts, max_new_tokens):
        self.calls.extend(prompts)
        responses = []
        for prompt in prompts:
            self.completed += 1
            row = record(self.completed, prompt)
            with self.checkpoint_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            responses.append(row["response"])
        return responses


def record(number, prompt):
    return {"sample_number": number, "prompt_sha256": resume.sha256(prompt.encode()),
            "response": f"answer {number}"}


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


class ResumeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "previous"
        self.dest = self.root / "next"
        self.source.mkdir()
        self.dest.mkdir()
        self.manifest = {"schema_version": 2, "identity": {"expected_samples": 3, "model": "example"}}
        self.metadata = {"model_digest": "model-digest", "server_version": "test"}
        write(self.source / "run_manifest.json", self.manifest)
        write(self.source / resume.METADATA, self.metadata)
        write(self.dest / resume.METADATA, self.metadata)
        self.records = [record(1, "first"), record(2, "second")]
        (self.source / resume.JOURNAL).write_bytes(resume.serialize_prefix(self.records))

    def wrapper(self):
        resume.snapshot_prefix(self.source, self.dest, self.manifest)
        write(self.dest / "run_manifest.json", self.manifest)
        model = FakeAdapter(self.dest)
        return resume.ResumeLLM(model, self.dest), model

    def test_replay_only_missing_inference(self):
        wrapper, model = self.wrapper()
        self.assertEqual(wrapper.generate(["first"], 128), ["answer 1"])
        self.assertEqual(wrapper.generate(["second", "third"], 128), ["answer 2", "answer 3"])
        self.assertEqual(model.calls, ["third"])
        self.assertEqual(model.completed, 3)
        rows, tail = resume.read_prefix(self.dest / resume.JOURNAL, 3)
        self.assertEqual(rows, self.records + [record(3, "third")])
        self.assertEqual(tail, 0)
        self.assertEqual((self.source / resume.JOURNAL).read_bytes(), resume.serialize_prefix(self.records))

    def test_interrupted_final_write_is_not_replayed(self):
        path = self.source / resume.JOURNAL
        path.write_bytes(path.read_bytes() + b'{"partial":')
        self.assertEqual(resume.snapshot_prefix(self.source, self.dest, self.manifest), 2)
        self.assertGreater(self.manifest["resume"]["discarded_unterminated_bytes"], 0)
        self.assertTrue(path.read_bytes().endswith(b'{"partial":'))

    def test_corrupt_middle_record_rejected(self):
        path = self.source / resume.JOURNAL
        path.write_bytes(b"not-json\n" + resume.serialize_prefix(self.records))
        with self.assertRaisesRegex(ValueError, "Invalid journal record"):
            resume.snapshot_prefix(self.source, self.dest, self.manifest)

    def test_duplicate_sample_number_rejected(self):
        (self.source / resume.JOURNAL).write_bytes(resume.serialize_prefix([self.records[0]] * 2))
        with self.assertRaisesRegex(ValueError, "non-sequential"):
            resume.snapshot_prefix(self.source, self.dest, self.manifest)

    def test_journal_size_overflow_rejected(self):
        with self.assertRaisesRegex(ValueError, "dataset size"):
            resume.read_prefix(self.source / resume.JOURNAL, 1)

    def test_identity_change_rejected(self):
        self.manifest["identity"]["model"] = "different"
        with self.assertRaisesRegex(ValueError, "environment differs"):
            resume.snapshot_prefix(self.source, self.dest, self.manifest)

    def test_completed_run_rejected(self):
        write(self.source / "run_status.json", {"status": "process_succeeded"})
        with self.assertRaisesRegex(ValueError, "already completed"):
            resume.snapshot_prefix(self.source, self.dest, self.manifest)

    def test_model_metadata_change_rejected(self):
        write(self.dest / resume.METADATA, {"model_digest": "different"})
        with self.assertRaisesRegex(ValueError, "metadata differs"):
            self.wrapper()

    def test_prompt_change_rejected_without_inference(self):
        wrapper, model = self.wrapper()
        with self.assertRaisesRegex(ValueError, "sample 1"):
            wrapper.generate(["different prompt"], 128)
        self.assertFalse(model.checkpoint_path.exists())
        self.assertEqual(model.calls, [])

    def test_snapshot_checksum_rejected(self):
        resume.snapshot_prefix(self.source, self.dest, self.manifest)
        write(self.dest / "run_manifest.json", self.manifest)
        (self.dest / resume.PREFIX).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            resume.ResumeLLM(FakeAdapter(self.dest), self.dest)


class RuntimeTests(unittest.TestCase):
    def test_profile_versions_separate(self):
        llama = {"python": "3.12.4", "packages": {runtime.canonical(k): v for k, v in runtime.LLAMA.items()}}
        chat = {"python": "3.12.4", "packages": {runtime.canonical(k): v for k, v in runtime.CHAT.items()}}
        self.assertTrue(runtime.environment_matches(llama, "ollama"))
        self.assertFalse(runtime.environment_matches(llama, "ollama-chat"))
        self.assertTrue(runtime.environment_matches(chat, "ollama-chat"))
        self.assertFalse(runtime.environment_matches(chat, "ollama"))

    def test_compatible_current_python_reused(self):
        env = {"python": "3.12.4", "packages": {runtime.canonical(k): v for k, v in runtime.CHAT.items()}}
        with patch.object(runtime, "current_environment", return_value=env), patch.dict(os.environ, {}, clear=True):
            self.assertEqual(runtime.select_python(Path.cwd(), "ollama-chat"), Path(sys.executable).absolute())

    def test_incompatible_explicit_python_fails_without_installing(self):
        with patch.object(runtime, "current_environment", return_value={"python": "3.12.4", "packages": {}}), patch.object(runtime.subprocess, "run") as install:
            with self.assertRaisesRegex(RuntimeError, "No compatible"):
                runtime.select_python(Path.cwd(), "ollama-chat", sys.executable)
            install.assert_not_called()


class ResumeLauncherTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for name in (run_ollama.DATASET, run_ollama.CONFIG, "main.py", "LLMs/OllamaLLM.py", "models/VanillaModel.py"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("[]", encoding="utf-8")
        (self.root / run_ollama.DATASET).write_text('[{"question":"first"},{"question":"second"}]', encoding="utf-8")
        ctx = patch.object(run_ollama, "ROOT", self.root)
        ctx.start()
        self.addCleanup(ctx.stop)

    def invoke(self, argv, returncode=1):
        with patch.object(sys, "argv", ["run_ollama.py", *argv]), patch.object(run_ollama.subprocess, "run", return_value=SimpleNamespace(returncode=returncode)) as process:
            result = run_ollama.main()
        self.assertEqual(result, returncode)
        return process.call_args

    def test_resume_restores_selection_and_new_output_directory(self):
        first = self.invoke(["--limit", "2"])
        source = Path(first.args[0][-1])
        write(source / resume.METADATA, {"model_digest": "example"})
        (source / resume.JOURNAL).write_bytes(resume.serialize_prefix([record(1, "first")]))
        second = self.invoke(["--resume", str(source)])
        dest = Path(second.args[0][-1])
        self.assertNotEqual(source, dest)
        self.assertEqual(second.kwargs["env"]["ANTILEAKBENCH_OLLAMA_RESUME"], "1")
        manifest = resume.load_json(dest / "run_manifest.json")
        self.assertEqual(manifest["resume"]["replay_samples"], 1)
        self.assertEqual(manifest["mode"], "smoke_only")
        self.assertEqual(manifest["identity"], resume.load_json(source / "run_manifest.json")["identity"])
        self.assertEqual((source / resume.JOURNAL).read_bytes(), resume.serialize_prefix([record(1, "first")]))

    def test_resume_rejects_changed_dataset(self):
        call = self.invoke([])
        source = Path(call.args[0][-1])
        (self.root / run_ollama.DATASET).write_text('[{"question":"changed"}]', encoding="utf-8")
        with patch.object(sys, "argv", ["run_ollama.py", "--resume", str(source)]):
            with self.assertRaisesRegex(ValueError, "environment differs"):
                run_ollama.main()

    def test_resume_does_not_allow_model_override(self):
        with patch.object(sys, "argv", ["run_ollama.py", "--resume", "old", "--model", "qwen3:8b"]):
            with self.assertRaisesRegex(ValueError, "Use --resume alone"):
                run_ollama.main()


if __name__ == "__main__":
    unittest.main()
