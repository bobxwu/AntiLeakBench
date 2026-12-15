# Local Ollama environment selection and resume

Version 1.3 introduces a launcher-level continuation mechanism. It retains the
original evaluation entry point, published releases, prompt templates, scoring
functions, and both inference adapter implementations. Existing model inference
settings are unchanged; Qwen still uses native non-thinking chat and Llama uses
its validated raw-generation adapter.

## Python environments

Use 64-bit Python 3.12. The launcher prefers the current compatible interpreter,
then the profile's standard local virtual environment. For the existing validated
Llama path use `requirements-ollama.txt`; Qwen uses
`requirements-ollama-chat.txt` with tokenizers 0.22.2 and huggingface_hub 0.36.2.
The older Llama environment uses tokenizers 0.19.1 and Transformers 4.43.2. Do not
upgrade either environment in place just to satisfy the other profile.

```powershell
python run_ollama.py --model qwen3:8b --setup-env
python run_ollama.py --model qwen3:8b --limit 3
```

`--setup-env` is explicit and creates a project-local environment only if the
standard directory does not already exist. It never installs model weights or
changes an existing environment. It returns after setup; evaluation is a separate
command. New installations from this helper have not been exercised end to end
on Windows. The equivalent Qwen requirements were installed manually and tested
on the contributor's Windows machine. Standalone Llama installation without the
legacy environment remains to be verified.

For an existing environment outside the checkout, use `--python PATH` or set the
profile-specific environment variable `ANTILEAKBENCH_LLAMA_PYTHON` or
`ANTILEAKBENCH_CHAT_PYTHON`. The CLI checks Python and key dependency versions and
relaunches itself using a compatible interpreter if necessary. Normal evaluation
does not install or upgrade packages. Explicit overrides are validated, not
silently ignored. Listing models and datasets does not require either evaluation
virtual environment.

## Resume a stopped run

Start a new run using the desired model and dataset. If interrupted, stop the
previous process completely before resuming; do not run the models concurrently.
The parent writes `run_status.json` with the process status and attempt time.
Each adapter continues to append completed responses to its existing JSONL
journal.

```powershell
python run_ollama.py --model qwen3:8b --limit 10
# Interrupt a smoke run after some samples, then use its exact output folder.
python run_ollama.py --resume .\output_ollama\YOUR_STOPPED_RUN_DIRECTORY
```

The `--resume` argument restores the original model, released dataset and smoke
limit from the earlier manifest. Do not supply new `--model`, `--dataset` or
`--limit` values with it. You may specify the compatible `--python` interpreter.
Only runs created by the schema-2 launcher (1.3 or later) are eligible. Earlier
successful results and archives are never modified or silently reused.

Resume creates a new, distinct output directory. It compares all recorded source
hashes, effective dataset bytes, original configuration and installed dependency
versions, then snapshots the completed, contiguous journal prefix. The newly
initialized backend metadata (including the model digest, tokenizer provenance
and Ollama server version) must match the previous run. Every replayed record is
checked against the actual reconstructed prompt hash before use. The original
main evaluation loop sees all answers in their original order, but the selected
backend is called only for the remaining prompts. A repeated interruption can be
resumed from the newest attempt. A partial unterminated final JSONL line is not
replayed; a malformed complete line or out-of-order record causes a refusal.

The former run remains unchanged. This design does not claim bit-for-bit model
reproducibility across different machines or sessions. The hashes describe the
files and environments observed at run startup; they are not a security or
attestation mechanism. Do not change files, models or dependencies during an
active run. Do not resume a run whose generation process is still active.
A completed process-success status is not a scientific validation certificate.
Resumed attempt time excludes the earlier inference time and must not be used
as a full-run performance measurement.

## Validation

```powershell
python -m unittest discover -s tests -v
```

The added tests cover a mock adapter, checkpoint ordering, corrupt and partial
records, model/provenance mismatch, prompt mismatch, launcher restoration of
selection, and environment compatibility. All 51 offline tests passed in both
of the contributor's existing Windows evaluation environments.

A real Windows Qwen3 8B smoke run was interrupted after 12 of 30 samples.
The resumed run preserved all 12 previous journal records without changes,
completed the remaining 18 records, and exited with code 0. Both Qwen profiles
also completed full 1,090-sample Single-Hop Gold QA evaluations.
See [validation results](experimental_results.md). Fresh environment setup,
recovery during a full-size benchmark, other platforms, and the original
Hugging Face end-to-end path remain unvalidated by this evidence.
No model or dataset substitution is performed automatically.
