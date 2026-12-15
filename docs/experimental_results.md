# Preliminary local evaluation

A complete run of the earlier adapter revision (1.1.0) on the released
Single-Hop Gold dataset completed on 14 December 2026. This is historical
evidence; it is not a completed run of the cleaned candidate (1.1.1).

| Setting | Recorded value |
|---|---|
| OS | Windows |
| GPU (reported) | NVIDIA RTX 3070 Laptop, 8 GB |
| Ollama server | 0.40.22 |
| Model | llama2:7b-chat-q4_K_M |
| Model digest | `fe3834f64df5672bc01a3f7c47299cdb942b7664d1767b3b0455d6ec99e9cb0a` |
| Transformers / Tokenizers | 4.43.2 / 0.19.1 |
| Samples | 1,090 |
| Exact Match | 41.376% |
| QA F1 | 63.885% |
| Elapsed time | 58m 48s |
| Head/tail-truncated prompts | 179 |

An independent audit of the supplied JSON and JSONL outputs recalculated the
original evaluation metrics, confirmed all 1,090 predictions matched the
sample journal, and reconstructed all 1,090 prompt hashes from the recorded
question/context fields using the supplied prompt template.

The corresponding published Table 4 scores are 40.6% EM and 63.5% F1.
The differences of +0.776 and +0.385 percentage points are descriptive only.
This is not evidence that the quantized backend improves accuracy, nor a claim
of exact reproduction. Input dataset identity must be checked against a pinned
upstream commit, and the cleaned candidate must be run independently.

Reference: Wu et al. (2025), AntiLeakBench, ACL 2025,
https://aclanthology.org/2025.acl-long.901/.
