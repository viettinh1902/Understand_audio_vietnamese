import json
import unittest

from audex_scoring.training import make_assistant_prefix, make_full_chatml


class TrainingFormatTests(unittest.TestCase):
    def test_full_chatml_keeps_the_supervision_after_the_assistant_prefix(self) -> None:
        record = {
            "conversations": [
                {"from": "human", "value": "<sound>\nCham diem cuoc goi."},
                {"from": "gpt", "value": json.dumps({"total_score": 8})},
            ]
        }

        prefix = make_assistant_prefix(record)
        full = make_full_chatml(record)

        self.assertEqual(
            prefix,
            "<|im_start|>user\n<sound>\nCham diem cuoc goi.<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>",
        )
        self.assertEqual(full, prefix + '{"total_score": 8}<|im_end|>')
