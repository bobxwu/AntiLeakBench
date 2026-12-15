# Recorded local Ollama validation results

These are contributor-observed alternative quantized evaluations of the
released English Single-Hop Gold QA split
(`releases/en_20220101_20230101/singlehop-gold.json`, 1,090 samples).
They do not reproduce the original Hugging Face/BF16 experiment exactly and
do not establish the presence or absence of training-data contamination.

## Recorded conditions

- Windows, NVIDIA RTX 3070 Laptop GPU (8 GiB VRAM), Ollama 0.40.22.
- Installed Q4_K_M models, batch size 1, greedy generation, nominal
  3,500-token pre-render truncation target, 4,096-token context.
- Llama uses the original-style raw instruction wrapper. The Qwen profiles
  use native chat with thinking disabled and a 128-token QA output budget.
- The Llama runs used Transformers 4.43.2 / Tokenizers 0.19.1; the Qwen runs
  used Python 3.12.4 / Tokenizers 0.22.2 in a separate environment.

## Full Single-Hop Gold QA runs

| Model | Adapter revision | Samples | EM (%) | QA F1 (%) | Reported inference-loop time |
| --- | --- | ---: | ---: | ---: | ---: |
| `llama2:7b-chat-q4_K_M` (historical run 1) | 1.1.0 | 1090 | 41.376 | 63.885 | 58m 48s |
| `llama2:7b-chat-q4_K_M` (run 2) | 1.1.1 | 1090 | 40.642 | 63.470 | 55m 02s |
| `llama2:7b-chat-q4_K_M` (run 3) | 1.1.1 | 1090 | 40.642 | 63.470 | 54m 38s |
| `qwen3:8b` | 1.2.1 / launcher 1.3 | 1090 | 68.807 | 84.376 | 40m 09s |
| `qwen3.8:27b` | 1.2.1 / launcher 1.3 | 1090 | 80.275 | 89.694 | 219m 44s |

The original scorer's normalization, maximum-over-reference aggregation,
and token-overlap F1 were independently applied to the saved answers and
references. All five runs have complete 1,090-record journals and final
outputs, and the recalculated scores agree with the recorded results.
The two clean Llama runs (2 and 3) have identical predictions, journal and
backend metadata bytes. Their logs differ, as expected for separate
executions. The first run used an earlier adapter; the source of the
differences from runs 2 and 3 has not been established.

For the two full Qwen runs, all 1,090 ordered input records and reconstructed
raw prompt hashes match across models; every journal response matches its
final saved prediction, and every stored per-sample metric matches the
recalculation. The Qwen runs record the same dataset SHA-256
(`188b1ea5f2fa5f20da8e444d168c432c4ab94fa26f7879d4a41edbcaeadfd9ca`),
environment, and 21-source-file checksum map. The exported commit
`63dd0cb` matches these source files after accounting for LF/CRLF checkout
differences. The evidence archive does not contain the original full
dataset bytes; the dataset hash is manifest-reported.

| Qwen-specific integrity check | 8B | 27B |
| --- | ---: | ---: |
| Exact matches (out of 1090) | 750 | 875 |
| Empty responses | 0 | 0 |
| Head/tail-truncated prompts | 161 | 159 |
| Maximum prepared prompt tokens | 3501 | 3500 |
| Maximum server-reported prompt tokens | 3517 | 3512 |
| Finish reason `stop` | 1090 | 1090 |
| Process exit code | 0 | 0 |

One Qwen3 8B prompt reached 3501 tokens after decode/re-encode, one token
above the nominal 3500-token preparation target. The runtime budget
remained within the 4096-token context window. No results were changed
to remove this deviation. Different tokenizers can retain different text
under the same nominal budget.

## Resume and tests

All 51 offline unit tests passed in each of the contributor's existing
Llama and Qwen Windows environments. These tests use mock model responses
and do not constitute a real Hugging Face inference test.

A Qwen3 8B 30-sample smoke run was interrupted after 12 completed records.
The resumed run retained the original directory, preserved all 12 journal
records, added 18 records, and exited successfully. The saved prefix checksum,
input checksum and backend metadata were verified. Its 30 final predictions
also match the first 30 predictions of the independent full Qwen3 8B run.
The launcher reported that the completed prefix was replayed rather than
re-inferred; independent server request logs were not provided. The smoke
scores (90.000% EM, 96.667% F1) are not full-benchmark results.

## Reproducibility limits

The recorded scores and times describe these local runs, not a controlled
comparison of model accuracy, hardware performance or contamination.
Model architecture, training data and cutoff, quantization, tokenizer
implementation, rendering, stop behavior and device placement may differ.
The exact public-tokenizer/GGUF token-ID parity has not been established.
No claim of full-run Qwen repeatability, full-size interruption recovery,
fresh standalone setup, other dataset splits, multiple-choice results,
cross-platform compatibility or Hugging Face end-to-end regression is made.

Raw response archives, virtual environments and generated outputs are
not included in the proposed source contribution.

Reference: Wu et al. (2025), AntiLeakBench, ACL 2025,
https://aclanthology.org/2025.acl-long.901/.
