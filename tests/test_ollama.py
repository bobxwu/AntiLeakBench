"""Offline regression tests for the local inference path (no model download)."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

from LLMs import OllamaLLM as adapter
from models.VanillaModel import create_llm
import run_ollama


class FakeTokenizer:
    """Use one token per character plus BOS to exercise boundary logic."""

    def encode(self, text, **kwargs):
        return [0] + [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return ''.join(chr(i) for i in ids if i != 0)


def args():
    return SimpleNamespace(
        llm_params=SimpleNamespace(
            model_name=adapter.ORIGINAL_MODEL,
            do_sample=False,
            num_beams=1,
            max_length=3500,
            temperature=1.0,
        ),
        batch_size=1,
    )


def completion(**overrides):
    return dict({
        'done': True, 'model': adapter.MODEL, 'response': ' answer ',
        'prompt_eval_count': 11, 'eval_count': 2, 'done_reason': 'stop',
    }, **overrides)


class PromptTests(unittest.TestCase):
    def test_short_prompt(self):
        self.assertEqual(adapter.prepare_prompt(FakeTokenizer(), 'abc', 3500, 128),
                         ('[INST]abc[/INST]', 4, 17, False))

    def test_exact_limit_is_not_truncated(self):
        result = adapter.prepare_prompt(FakeTokenizer(), 'a' * 3499, 3500, 128)
        self.assertEqual(result[1], 3500)
        self.assertFalse(result[3])

    def test_long_prompt_keeps_head_and_tail(self):
        prompt = 'a' * 2000 + 'b' * 2000 + 'c' * 2000
        wrapped, original, prepared, truncated = adapter.prepare_prompt(
            FakeTokenizer(), prompt, 3500, 128
        )
        self.assertEqual(wrapped, '[INST]' + 'a' * 1749 + 'c' * 1750 + '[/INST]')
        self.assertEqual(original, 6001)
        self.assertEqual(prepared, len(wrapped) + 1)
        self.assertTrue(truncated)

    def test_context_budget_rejects_overflow(self):
        with self.assertRaisesRegex(RuntimeError, 'exceeds the model context'):
            adapter.prepare_prompt(FakeTokenizer(), 'a' * 4000, 4096, 128)


class PreflightTests(unittest.TestCase):
    def test_exact_model_and_digest(self):
        entry = {'name': adapter.MODEL, 'digest': 'example',
                 'details': {'quantization_level': 'Q4_K_M'}}
        with patch.object(adapter, 'request_json', side_effect=[
            {'version': 'test'}, {'models': [entry]}
        ]):
            self.assertEqual(adapter.preflight()['model_digest'], 'example')

    def test_missing_model(self):
        with patch.object(adapter, 'request_json', side_effect=[
            {'version': 'test'}, {'models': []}
        ]), self.assertRaisesRegex(RuntimeError, 'Required local model missing'):
            adapter.preflight()

    def test_wrong_quantization(self):
        with patch.object(adapter, 'request_json', side_effect=[
            {'version': 'test'}, {'models': [{'name': adapter.MODEL,
                'digest': 'example', 'details': {'quantization_level': 'F16'}}]}
        ]), self.assertRaisesRegex(RuntimeError, 'quantization'):
            adapter.preflight()


class GenerationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.run_dir = Path(temporary.name)
        for p in [patch.dict(os.environ, {'ANTILEAKBENCH_OLLAMA_RUN_DIR': str(self.run_dir)}),
                  patch.object(adapter, 'preflight', return_value={'backend': 'ollama'}),
                  patch.object(adapter, 'load_tokenizer', return_value=(FakeTokenizer(), {}))]:
            p.start()
            self.addCleanup(p.stop)
        self.model = adapter.OllamaLLM(args())

    def test_payload_and_journal(self):
        with patch.object(adapter, 'request_json', return_value=completion()) as call:
            self.assertEqual(self.model.generate(['abc'], 128), ['answer'])
        endpoint, payload = call.call_args.args
        self.assertEqual(endpoint, '/api/generate')
        self.assertEqual(payload, {
            'model': adapter.MODEL, 'prompt': '[INST]abc[/INST]',
            'raw': True, 'stream': False, 'keep_alive': '5m',
            'options': {'num_ctx': 4096, 'num_predict': 128,
                        'temperature': 0.0, 'top_k': 1, 'top_p': 1.0,
                        'repeat_penalty': 1.0, 'presence_penalty': 0.0,
                        'frequency_penalty': 0.0},
        })
        self.assertEqual(call.call_args.kwargs['timeout'], 600)
        record = json.loads((self.run_dir / 'completed_samples.jsonl').read_text())
        self.assertEqual(record['sample_number'], 1)
        self.assertEqual(record['response'], 'answer')
        self.assertFalse(record['head_tail_truncated'])

    def test_interruption_preserves_previous_answer(self):
        with patch.object(adapter, 'request_json', side_effect=[
            completion(), RuntimeError('connection failed')
        ]), self.assertRaisesRegex(RuntimeError, 'connection failed'):
            self.model.generate(['a', 'b'], 128)
        self.assertEqual(len((self.run_dir / 'completed_samples.jsonl').read_text().splitlines()), 1)

    def test_wrong_response_model(self):
        with patch.object(adapter, 'request_json', return_value=completion(model='other')):
            with self.assertRaisesRegex(RuntimeError, 'Unexpected model'):
                self.model.generate(['a'], 128)
        self.assertFalse((self.run_dir / 'completed_samples.jsonl').exists())

    def test_server_truncation_is_rejected(self):
        with patch.object(adapter, 'request_json', return_value=completion(truncated=True)):
            with self.assertRaisesRegex(RuntimeError, 'truncated prompt'):
                self.model.generate(['a'], 128)

    def test_unsupported_generation_limit(self):
        with self.assertRaises(ValueError):
            self.model.generate(['a'], 129)


class BackendTests(unittest.TestCase):
    def test_default_backend_is_huggingface(self):
        stub = Mock()
        with patch.dict(os.environ, {}, clear=True), patch.dict(
            sys.modules, {'LLMs.LLM': SimpleNamespace(LLM=stub)}
        ):
            self.assertIs(create_llm('args'), stub.return_value)
        stub.assert_called_once_with('args')

    def test_ollama_import_does_not_load_huggingface_backend(self):
        stub = Mock()
        with patch.dict(os.environ, {'ANTILEAKBENCH_BACKEND': 'ollama'}), patch.dict(
            sys.modules, {'LLMs.LLM': None, 'LLMs.OllamaLLM': SimpleNamespace(OllamaLLM=stub)}
        ):
            self.assertIs(create_llm('args'), stub.return_value)
        stub.assert_called_once_with('args')

    def test_unknown_backend_is_rejected(self):
        with patch.dict(os.environ, {'ANTILEAKBENCH_BACKEND': 'unknown'}):
            with self.assertRaisesRegex(ValueError, 'Unsupported inference backend'):
                create_llm('args')

    def test_launcher_preserves_original_example_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('main.py', run_ollama.DATASET, run_ollama.CONFIG,
                         'LLMs/OllamaLLM.py', 'models/VanillaModel.py'):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            (root / run_ollama.DATASET).write_text("[{}]", encoding="utf-8")
            with patch.object(run_ollama, 'ROOT', root), patch.object(sys, 'argv', ['run_ollama.py']), patch.object(
                run_ollama.subprocess, 'run', return_value=SimpleNamespace(returncode=0)
            ) as call:
                self.assertEqual(run_ollama.main(), 0)
            command = call.call_args.args[0]
            self.assertEqual(command[3:7], ['--dataset_path', run_ollama.DATASET,
                                           '--config_path', run_ollama.CONFIG])
            self.assertEqual(call.call_args.kwargs['env']['ANTILEAKBENCH_BACKEND'], 'ollama')
            self.assertTrue(Path(command[-1]).is_dir())


if __name__ == '__main__':
    unittest.main()
