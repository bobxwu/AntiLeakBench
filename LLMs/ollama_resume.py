"""Validate and replay a completed prefix without changing the model adapters."""

import hashlib
import json
from pathlib import Path
import re

JOURNAL = "completed_samples.jsonl"
METADATA = "backend_metadata.json"
PREFIX = "resume_prefix.jsonl"
PREFIX_METADATA = "resume_backend_metadata.json"
SHA256 = re.compile(r"[0-9a-f]{64}")


def load_json(path):
    """Read an explicitly UTF-8 run artifact."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_prefix(path, expected_samples):
    """Read only newline-terminated, sequential journal records.

    An interrupted final write is not a completed record. Reject corruption
    anywhere inside the committed prefix instead of silently skipping a row.
    """
    raw = Path(path).read_bytes()
    lines = raw.split(b"\n")
    tail = lines.pop()
    records = []
    for number, line in enumerate(lines, 1):
        try:
            record = json.loads(line.decode("utf-8"))
        except (UnicodeError, ValueError) as exc:
            raise ValueError(f"Invalid journal record {number}.") from exc
        if (
            not isinstance(record, dict)
            or type(record.get("sample_number")) is not int
            or record["sample_number"] != number
            or not isinstance(record.get("response"), str)
            or not isinstance(record.get("prompt_sha256"), str)
            or not SHA256.fullmatch(record["prompt_sha256"])
        ):
            raise ValueError(f"Invalid or non-sequential journal record {number}.")
        records.append(record)
    if len(records) > expected_samples:
        raise ValueError("Journal exceeds the selected dataset size.")
    return records, len(tail)


def serialize_prefix(records):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode("utf-8")


def snapshot_prefix(source, destination, manifest):
    """Snapshot a previous run; never append to or modify its artifacts."""
    previous = load_json(source / "run_manifest.json")
    if previous.get("identity") != manifest["identity"]:
        raise ValueError(
            "Resume refused: source, data, configuration or environment differs. "
            "Start a new run instead."
        )
    status_path = source / "run_status.json"
    if status_path.is_file() and load_json(status_path).get("status") == "process_succeeded":
        raise ValueError("The previous evaluation already completed successfully.")
    records, discarded_bytes = read_prefix(
        source / JOURNAL, manifest["identity"]["expected_samples"]
    )
    if not records:
        raise ValueError("No completed journal records to resume; start a new run.")
    metadata = load_json(source / METADATA)
    if not isinstance(metadata, dict) or not metadata.get("model_digest"):
        raise ValueError("Previous run has no valid model provenance.")
    prefix = serialize_prefix(records)
    (destination / PREFIX).write_bytes(prefix)
    (destination / PREFIX_METADATA).write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    manifest["resume"] = {
        "source_run": source.name,
        "replay_samples": len(records),
        "prefix_sha256": sha256(prefix),
        "discarded_unterminated_bytes": discarded_bytes,
    }
    return len(records)


class ResumeLLM:
    """Replay verified prompts, then delegate remaining inference unchanged."""

    def __init__(self, adapter, run_dir):
        self.adapter = adapter
        self.run_dir = Path(run_dir)
        manifest = load_json(self.run_dir / "run_manifest.json")
        resume = manifest["resume"]
        prefix = self.run_dir / PREFIX
        if sha256(prefix.read_bytes()) != resume["prefix_sha256"]:
            raise ValueError("Resume snapshot checksum mismatch.")
        self.records, tail = read_prefix(prefix, manifest["identity"]["expected_samples"])
        if tail or len(self.records) != resume["replay_samples"]:
            raise ValueError("Resume snapshot is incomplete.")
        if load_json(self.run_dir / PREFIX_METADATA) != load_json(self.run_dir / METADATA):
            raise ValueError("Resume refused: backend/model/tokenizer metadata differs.")
        if adapter.completed != 0 or Path(adapter.checkpoint_path).exists():
            raise RuntimeError("Resume requires a newly initialized adapter.")
        self.replayed = 0

    def generate(self, batched_prompts, max_new_tokens):
        """Maintain the upstream response order and the journal's sample numbers."""
        responses = []
        prompts = list(batched_prompts)
        while prompts and self.replayed < len(self.records):
            prompt = prompts.pop(0)
            record = self.records[self.replayed]
            if sha256(prompt.encode("utf-8")) != record["prompt_sha256"]:
                raise ValueError(f"Resume prompt mismatch at sample {record['sample_number']}.")
            # Write only a record whose actual prompt has been verified.
            with Path(self.adapter.checkpoint_path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            self.adapter.completed += 1
            self.replayed += 1
            responses.append(record["response"])
        if prompts:
            responses.extend(self.adapter.generate(prompts, max_new_tokens))
        return responses
