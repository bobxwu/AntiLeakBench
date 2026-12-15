# Multi-model local evaluation

The optional Ollama launcher provides explicit model profiles and released
benchmark selection. The original Hugging Face entry point and the validated
Llama 2 inference implementation remain unchanged.

## Model profiles

| Installed tag | Architecture | Inference path | Maximum model context |
|---|---|---|---:|
| `llama2:7b-chat-q4_K_M` | llama | Original raw-generation adapter | 4096 |
| `qwen3:8b` | qwen3 | Native chat, Go template | 40960 |
| `qwen3.8:27b` | qwen35 | Native chat, renderer/parser | 262144 |

The selected local variants use Q4_K_M quantization. Both Qwen profiles passed real-model smoke tests and complete 1,090-sample
Single-Hop Gold QA runs on Windows; see [validation results](experimental_results.md).
Unsupported installed
tags are listed but are not accepted for execution. A new model family requires
an explicit profile and validation of its tokenizer, rendering and capabilities.

## Usage

From the repository root, use 64-bit Python 3.12 and a running local Ollama
server with the desired model installed. If no compatible Qwen environment is
available, explicitly create it with:

```powershell
python run_ollama.py --model qwen3:8b --setup-env
```

The two Qwen profiles share the chat environment. The fresh setup command
itself has not been exercised end to end on Windows; its equivalent
requirements were installed and used for the recorded Qwen runs. See
[environment selection](ollama-resume.md) for interpreter overrides.

```powershell
python run_ollama.py --list-models
python run_ollama.py --list-datasets
python run_ollama.py
python run_ollama.py --model qwen3:8b --limit 3
python run_ollama.py --model qwen3.8:27b --limit 3
python run_ollama.py --model qwen3:8b
python run_ollama.py --model qwen3.8:27b --dataset releases/en_20220101_20230101/singlehop-gold.json
```

The no-argument invocation preserves the default Llama model, dataset,
configuration and original raw generation path. `--limit` creates a separate
subset in a labeled smoke-test output directory. It does not modify the source
release; smoke-test scores must not be reported as full benchmark results.

## Qwen configuration

The installed Qwen3 8B and Qwen3.8 27B variants advertise support for disabling
thinking. The shared chat adapter uses `/api/chat` with `think: false`, verifies
that the server advertises this control, and rejects unexpected thinking or tool
output. Ollama applies the native template or renderer; the Llama instruction
wrapper is not used for Qwen. The two Qwen profiles retain the original QA/MC
instructions, a nominal 3500-token pre-render budget and 128/5-token output budgets. A
runtime context of 4096 tokens is deliberately used instead of the maximum
advertised context. Greedy options are explicit. The 27B profile additionally
requests `draft_num_predict: 0`; this option is not sent by the 8B profile.
These are controlled experimental choices, not recommended default settings
for every Qwen task. Native model stop settings may differ by model.

Each Qwen profile retrieves only its official public `tokenizer.json` at a
pinned repository revision with SHA-256 verification. The Qwen3 8B file is about
11.4 MB, and the Qwen3.8 27B file is about 12.8 MB. No model weights are retrieved.
The adapter does not instantiate a Qwen Transformers model. The validated Qwen environment uses `tokenizers==0.22.2`, separately from the
Llama environment. Do not upgrade the validated Llama environment in place.

The native chat template is server-owned. A conservative 256-token renderer
allowance is reserved locally, and reported server counts are checked after
inference for budget consistency. These checks do not prove exact equivalence
between the public tokenizer and the local GGUF tokenizer. Re-encoding
decoded head/tail spans can exceed the nominal pre-render budget slightly:
one measured Qwen3 8B prompt used 3501 prepared tokens. The adapter checks
the total context budget and retains the measured length in the journal.
A count mismatch
may stop evaluation rather than silently accepting a truncated input. Qwen's
prepared token count excludes the native renderer; the baseline Llama journal
includes its explicit wrapper. Different model tokenizers can retain different
text under the same token budget. The Qwen evaluations are alternative-model
experiments, not exact reproductions of the published Llama experiment. Model
architecture, size, training data and decoding implementations can confound
score comparisons.

Each run has a distinct output directory. `run_manifest.json` records input and
configuration hashes, selected profile, Python version and smoke/full mode.
Backend metadata and per-sample journals remain separate. See
[environment selection and resume](ollama-resume.md) for controlled continuation.

## Validation

Run `python -m unittest discover -s tests -v`. Offline tests cover profile
selection, pinned-tokenizer loading with mocks, truncation, explicit non-thinking
requests, model-specific options, failure handling and isolated smoke subsets.
Actual tokenizer loading, three-sample smoke inference and complete
1,090-sample Single-Hop Gold QA inference succeeded for both Qwen profiles.
A 30-sample Qwen3 8B interruption/resume test also succeeded.
The installed model sizes reported by the target system are
5.2 GB (8B) and 17 GB (27B). Runtime memory requirements and device placement
are not established by file size alone. Evaluate the 8B model first, then the
27B model, sequentially. There is no need to download already installed weights.

References:
- https://docs.ollama.com/api/chat
- https://docs.ollama.com/capabilities/thinking
- https://huggingface.co/Qwen/Qwen3-8B/blob/47719a242beab8f9aecc40ce3928b034dd5dd559/tokenizer.json
- https://huggingface.co/Qwen/Qwen3.8-27B/blob/366a23fd246985933964e9d21ac63eb3a93190ab/tokenizer.json
