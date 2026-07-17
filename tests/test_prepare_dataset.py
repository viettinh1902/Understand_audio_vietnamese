import json
import tempfile
import unittest
from pathlib import Path

from audex_scoring.prepare_dataset import build_examples, load_criteria


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


class PrepareDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_load_criteria_finds_nested_leaf_criteria(self) -> None:
        criteria_path = self.tmp_path / "criteria.json"
        write_json(
            criteria_path,
            {
                "snapshot": {
                    "prompt_score": {
                        "groups": [
                            {
                                "children": [
                                    {
                                        "children": [
                                            {
                                                "node_kind": "criterion",
                                                "code": "OPENING",
                                                "name": "Chao hoi",
                                                "criteria_prompt": "Nhan vien chao hoi ro rang.",
                                                "scoring_guide": {"1": {"score": 0}, "2": {"score": 1}},
                                            }
                                        ]
                                    }
                                ]
                            }
                        ]
                    }
                }
            },
        )

        self.assertEqual(
            load_criteria(criteria_path),
            [
                {
                    "code": "OPENING",
                    "name": "Chao hoi",
                    "prompt": "Nhan vien chao hoi ro rang.",
                    "levels": [{"level": "1", "score": 0}, {"level": "2", "score": 1}],
                }
            ],
        )

    def test_build_examples_creates_audex_chatml_records_and_skips_missing_audio(self) -> None:
        bundle = self.tmp_path / "bundle"
        audio = self.tmp_path / "call.wav"
        audio.write_bytes(b"placeholder")
        write_json(
            bundle / "manifest.json",
            {
                "entries": [
                    {
                        "record_id": "call-1",
                        "bundle_audio_path": str(audio),
                        "ground_truth_total_score": 8,
                        "ground_truth_classification": "pass",
                        "ground_truth_details": [
                            {
                                "criteria_code": "OPENING",
                                "selected_score": 1,
                                "selected_level": "2",
                                "is_issue": False,
                            }
                        ],
                    },
                    {"record_id": "missing", "bundle_audio_path": str(self.tmp_path / "missing.wav")},
                ]
            },
        )
        write_json(
            bundle / "transcript_cache" / "call-1" / "asr_transcript.json",
            {
                "frames": [
                    {"role": "agent", "text": "Xin chao quy khach", "timestamp_start": 0, "timestamp_end": 2}
                ]
            },
        )
        criteria_path = self.tmp_path / "criteria.json"
        write_json(
            criteria_path,
            {
                "snapshot": {
                    "prompt_score": {
                        "groups": [
                            {
                                "children": [
                                    {
                                        "children": [
                                            {
                                                "node_kind": "criterion",
                                                "code": "OPENING",
                                                "name": "Chao hoi",
                                                "criteria_prompt": "Chao hoi dung quy dinh.",
                                                "scoring_guide": {"2": {"score": 1}},
                                            }
                                        ]
                                    }
                                ]
                            }
                        ]
                    }
                }
            },
        )

        examples, stats = build_examples(bundle, criteria_path, include_transcript=True)

        self.assertEqual(stats, {"accepted": 1, "skipped_missing_audio": 1, "skipped_missing_label": 0})
        self.assertEqual(examples[0]["id"], "call-1")
        self.assertEqual(examples[0]["sound"], str(audio))
        self.assertEqual(examples[0]["conversations"][0]["from"], "human")
        self.assertTrue(examples[0]["conversations"][0]["value"].startswith("<sound>\n"))
        self.assertIn("[agent 0.00-2.00] Xin chao quy khach", examples[0]["conversations"][0]["value"])
        target = json.loads(examples[0]["conversations"][1]["value"])
        self.assertEqual(target["total_score"], 8)
        self.assertEqual(target["criteria"], [{"code": "OPENING", "issue": False, "level": "2", "score": 1}])
