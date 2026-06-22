import json
import os
import sys
import tempfile
import unittest
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from batch import Batch  # noqa: E402


class BatchOutputNormalizationTests(unittest.TestCase):
    def setUp(self):
        self.batch = Batch.__new__(Batch)

    def test_openai_like_passthrough(self):
        obj = {
            "custom_id": "EA_1",
            "response": {
                "status_code": 200,
                "body": {
                    "choices": [{"message": {"content": "{\"answer\": \"A\"}"}}]
                },
            },
            "error": None,
        }
        out = self.batch.normalize_batch_output(obj)
        self.assertEqual(out, obj)

    def test_gemini_translation(self):
        obj = {
            "key": "EU_1",
            "response": {
                "candidates": [
                    {"content": {"parts": [{"text": "{\"answer_q1\":\"A\",\"answer_q2\":\"B\"}"}]}}
                ]
            },
        }
        out = self.batch.normalize_batch_output(obj)
        self.assertEqual(out["custom_id"], "EU_1")
        self.assertEqual(
            out["response"]["body"]["choices"][0]["message"]["content"],
            "{\"answer_q1\":\"A\",\"answer_q2\":\"B\"}",
        )

    def test_anthropic_translation(self):
        obj = {
            "custom_id": "EA_2",
            "result": {
                "type": "succeeded",
                "content": [{"type": "text", "text": "{\"answer\": \"D\"}"}],
            },
        }
        out = self.batch.normalize_batch_output(obj)
        self.assertEqual(out["custom_id"], "EA_2")
        self.assertEqual(out["response"]["status_code"], 200)
        self.assertEqual(out["error"], None)
        self.assertEqual(out["response"]["body"]["choices"][0]["message"]["content"], "{\"answer\": \"D\"}")

    def test_anthropic_empty_text_fallback(self):
        obj = {
            "custom_id": "EU_3",
            "result": {
                "type": "succeeded",
                "content": [{"type": "text"}],
            },
        }
        out = self.batch.normalize_batch_output(obj)
        self.assertEqual(out["response"]["body"]["choices"][0]["message"]["content"], "{}")

    def test_parse_keeps_custom_id_fallback(self):
        line_obj = {
            "key": "EA_7",
            "response": {
                "status_code": 200,
                "body": {
                    "choices": [{"message": {"content": "{\"answer\":\"B\"}"}}]
                },
            },
            "error": None,
        }
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tmp:
            tmp.write(json.dumps(line_obj) + "\n")
            tmp_path = tmp.name
        try:
            df = self.batch.parse_batch_jsonl_to_df(tmp_path)
        finally:
            os.unlink(tmp_path)

        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["custom_id"], "EA_7")
        self.assertEqual(df.iloc[0]["answer"], "B")


if __name__ == "__main__":
    unittest.main()
