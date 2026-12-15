# Optional local evaluation with Ollama

The optional Ollama backend runs the existing Single-Hop Gold QA example using
Llama 2 7B Chat (Q4_K_M) on a local Ollama server. The original Hugging Face
entry point and its requirements are unchanged.

## Prerequisites

- Python 3.12 and the evaluation dependencies.
- A running local Ollama server at `http://127.0.0.1:11434`.
- The installed model `llama2:7b-chat-q4_K_M`.
- Internet access or a populated tokenizer cache on the first run. The adapter
  verifies the public Llama vocabulary before use. It does not retrieve the
  original model weights or require Hugging Face authentication.

Use 64-bit Python 3.12. To create a new project-local Python environment,
explicitly run the setup command below; skip setup if you already have a
compatible environment. The requirements are a proposed compatible set,
not a cross-platform lockfile. The recorded Llama runs used an existing Windows
environment; fresh standalone Llama setup has not been validated end to end.

```powershell
python run_ollama.py --setup-env
ollama pull llama2:7b-chat-q4_K_M
python run_ollama.py
```

For an existing environment outside the checkout, see
[environment selection and resume](ollama-resume.md). Run commands from the
repository root. Model installation and starting Ollama are separate steps.

Start Ollama separately if needed. No arguments or changes to configuration
files are required for the documented example. The launcher passes the
original dataset and model configuration explicitly and selects Ollama only
for its child process. There is no automatic model substitution.

## Reproducibility and output

- Dataset: `releases/en_20220101_20230101/singlehop-gold.json`.
- Configuration: `configs/llama-2-7b-chat.yaml`.
- Original prompt limit: 3,500 tokens, with upstream-style head/tail truncation
  before the Llama instruction wrapper. The context window is 4,096 tokens.
- The original prompt templates and evaluation metrics are used unchanged.
- Each run has an independent directory under `output_ollama/`, including the
  upstream results, backend metadata and a diagnostic sample journal.
- A partial journal is not a completed benchmark. Resume is explicit; see
  [environment selection and resume](ollama-resume.md).

The Q4_K_M weights, tokenizer reconstruction, generation engine and stop
behavior can differ from the original Hugging Face/BF16 setup. Treat results
as an alternative backend evaluation, not exact numerical reproduction.
For the separate native-chat Qwen profiles, model discovery, and released
dataset selection, see [multi-model evaluation](ollama-multimodel.md).
Both Qwen profiles have also completed the same released QA split. See
[validation results](experimental_results.md). Other task formats and the
original Hugging Face runtime require separate validation and setup.

## Tests

```powershell
python -m unittest discover -s tests -v
```

These offline tests mock the tokenizer and local server responses. They do not
replace a full inference run or a Hugging Face end-to-end regression test.
