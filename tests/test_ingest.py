from __future__ import annotations

import tempfile
from pathlib import Path
import unittest
from unittest import mock

from local_ai.ingest import clean_text, discover_documents, ensure_runtime_support, ingest_documents, text_quality_score


class IngestTests(unittest.TestCase):
    def test_clean_text_preserves_paragraphs(self) -> None:
        raw = "Invoice   123 \r\n\r\n  Total   Amount   $10.00 \r\n"
        self.assertEqual(clean_text(raw), "Invoice 123\n\nTotal Amount $10.00")

    def test_quality_score_is_low_for_noise(self) -> None:
        self.assertLess(text_quality_score("$$$"), 0.2)

    def test_discover_and_ingest_text_documents(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "a.txt").write_text("Hello world", encoding="utf-8")
            (root / "ignore.csv").write_text("x", encoding="utf-8")

            discovered = discover_documents(root)
            self.assertEqual([path.name for path in discovered], ["a.txt"])

            records = ingest_documents(root)
            self.assertEqual(records[0].file_name, "a.txt")
            self.assertEqual(records[0].clean_text, "Hello world")

    def test_pdf_runtime_support_fails_cleanly_when_backends_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            pdf_path = root / "sample.pdf"
            pdf_path.write_text("placeholder", encoding="utf-8")

            with mock.patch("local_ai.ingest.has_pdf_backend", return_value=False):
                with self.assertRaises(RuntimeError):
                    ensure_runtime_support([pdf_path])


if __name__ == "__main__":
    unittest.main()


if __name__ == "__main__":
    unittest.main()
