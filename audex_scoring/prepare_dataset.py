"""Convert a QA bundle into Audex audio-supervised fine-tuning records."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)\d(?:[ .-]?\d){8,9}(?!\d)")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _walk_dicts(value: Any):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_dicts(child)


def load_criteria(criteria_path: Path) -> list[dict[str, Any]]:
    """Extract scoring leaves from the versioned criteria configuration."""
    config = _read_json(criteria_path)
    criteria: list[dict[str, Any]] = []
    seen_codes: set[str] = set()
    for node in _walk_dicts(config):
        if node.get("node_kind") != "criterion" or not node.get("code"):
            continue
        code = str(node["code"])
        if code in seen_codes:
            continue
        guide = node.get("scoring_guide") or {}
        levels = []
        for level, value in sorted(guide.items(), key=lambda item: str(item[0])):
            if not isinstance(value, dict) or "score" not in value:
                continue
            level_record = {"level": str(level), "score": value["score"]}
            if value.get("label"):
                level_record["label"] = value["label"]
            if value.get("description"):
                level_record["description"] = value["description"]
            levels.append(level_record)
        criteria.append(
            {
                "code": code,
                "name": str(node.get("name") or code),
                "prompt": str(node.get("criteria_prompt") or node.get("description") or ""),
                "levels": levels,
            }
        )
        seen_codes.add(code)
    if not criteria:
        raise ValueError(f"No criterion leaves found in {criteria_path}")
    return criteria


def redact_pii(text: str) -> str:
    """Remove common direct identifiers before the transcript reaches training data."""
    return EMAIL_RE.sub("[EMAIL]", PHONE_RE.sub("[PHONE]", text))


def load_transcript(bundle_path: Path, record_id: str, redact: bool) -> str:
    transcript_path = bundle_path / "transcript_cache" / record_id / "asr_transcript.json"
    if not transcript_path.is_file():
        return ""
    data = _read_json(transcript_path)
    frames = data.get("frames", []) if isinstance(data, dict) else []
    lines = []
    for frame in frames:
        if not isinstance(frame, dict) or not frame.get("text"):
            continue
        text = str(frame["text"]).strip()
        if redact:
            text = redact_pii(text)
        role = str(frame.get("role") or "unknown")
        start = float(frame.get("timestamp_start") or 0.0)
        end = float(frame.get("timestamp_end") or start)
        lines.append(f"[{role} {start:.2f}-{end:.2f}] {text}")
    return "\n".join(lines)


def render_rubric(criteria: list[dict[str, Any]]) -> str:
    rows = []
    for item in criteria:
        levels = ", ".join(
            f"level {level['level']} = score {level['score']}" for level in item["levels"]
        )
        detail = f" {item['prompt']}" if item["prompt"] else ""
        rows.append(f"- {item['code']} ({item['name']}):{detail} {levels}".strip())
    return "\n".join(rows)


def scoring_prompt(criteria: list[dict[str, Any]], transcript: str) -> str:
    prompt = """Bạn là chuyên viên QA cuộc gọi CSKH tiếng Việt. Hãy nghe audio và chấm tất cả tiêu chí theo rubric.
Chỉ trả về một JSON hợp lệ, không Markdown và không diễn giải ngoài JSON.
Schema bắt buộc: {"criteria":[{"code":str,"score":number,"level":str,"issue":bool}],"total_score":number,"classification":str}.
\nRUBRIC:\n""" + render_rubric(criteria)
    if transcript:
        prompt += "\n\nTRANSCRIPT THAM KHẢO (audio vẫn là nguồn chính):\n" + transcript
    return prompt


def make_target(entry: dict[str, Any]) -> dict[str, Any] | None:
    details = entry.get("ground_truth_details")
    total = entry.get("ground_truth_total_score")
    if not isinstance(details, list) or total is None:
        return None
    criteria = []
    for detail in details:
        if not isinstance(detail, dict) or not detail.get("criteria_code"):
            continue
        criteria.append(
            {
                "code": str(detail["criteria_code"]),
                "score": detail.get("selected_score"),
                "level": str(detail.get("selected_level") or ""),
                "issue": bool(detail.get("is_issue")),
            }
        )
    if not criteria:
        return None
    return {
        "criteria": sorted(criteria, key=lambda item: item["code"]),
        "total_score": total,
        "classification": str(entry.get("ground_truth_classification") or ""),
    }


def build_examples(
    bundle_path: Path,
    criteria_path: Path,
    *,
    include_transcript: bool = False,
    redact: bool = True,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Create Audex-compatible records without loading or decoding audio."""
    manifest = _read_json(bundle_path / "manifest.json")
    entries = manifest.get("entries", [])
    if not isinstance(entries, list):
        raise ValueError("manifest.entries must be a list")
    criteria = load_criteria(criteria_path)
    stats = {"accepted": 0, "skipped_missing_audio": 0, "skipped_missing_label": 0}
    examples: list[dict[str, Any]] = []
    for entry in entries:
        if limit is not None and len(examples) >= limit:
            break
        if not isinstance(entry, dict):
            continue
        audio_path = Path(str(entry.get("bundle_audio_path") or ""))
        if not audio_path.is_file():
            stats["skipped_missing_audio"] += 1
            continue
        target = make_target(entry)
        if target is None:
            stats["skipped_missing_label"] += 1
            continue
        record_id = str(entry.get("record_id") or audio_path.stem)
        transcript = load_transcript(bundle_path, record_id, redact) if include_transcript else ""
        examples.append(
            {
                "id": record_id,
                "sound": str(audio_path),
                "conversations": [
                    {"from": "human", "value": "<sound>\n" + scoring_prompt(criteria, transcript)},
                    {"from": "gpt", "value": json.dumps(target, ensure_ascii=False, separators=(",", ":"))},
                ],
                "metadata": {"criteria_count": len(target["criteria"])},
            }
        )
        stats["accepted"] += 1
    return examples, stats


def _is_validation(record_id: str, validation_ratio: float) -> bool:
    bucket = int(hashlib.sha256(record_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return bucket < validation_ratio


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--criteria", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="Use a small number of calls for the POC.")
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--include-transcript", action="store_true")
    parser.add_argument("--keep-pii", action="store_true", help="Unsafe: disable phone/email redaction.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < args.validation_ratio < 1.0:
        raise ValueError("--validation-ratio must be between 0 and 1")
    examples, stats = build_examples(
        args.bundle,
        args.criteria,
        include_transcript=args.include_transcript,
        redact=not args.keep_pii,
        limit=args.limit,
    )
    train = [item for item in examples if not _is_validation(item["id"], args.validation_ratio)]
    validation = [item for item in examples if _is_validation(item["id"], args.validation_ratio)]
    write_jsonl(args.output_dir / "train.jsonl", train)
    write_jsonl(args.output_dir / "validation.jsonl", validation)
    write_jsonl(args.output_dir / "all.jsonl", examples)
    (args.output_dir / "stats.json").write_text(
        json.dumps({**stats, "train": len(train), "validation": len(validation)}, indent=2), encoding="utf-8"
    )
    print(json.dumps({**stats, "train": len(train), "validation": len(validation)}))


if __name__ == "__main__":
    main()
