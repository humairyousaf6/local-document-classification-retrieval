from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from local_ai import cli


class FakeEmbedder:
    def encode(self, texts):
        vectors = []
        for text in texts:
            lower = text.lower()
            vectors.append(
                [
                    1.0 if "invoice" in lower or "amount due" in lower or "payment" in lower or "january" in lower else 0.0,
                    1.0 if "resume" in lower or "experience" in lower else 0.0,
                    1.0 if "kwh" in lower or "utility" in lower else 0.0,
                ]
            )
        return vectors


class CliIntegrationTests(unittest.TestCase):
    def test_run_command_writes_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "dataset"
            dataset.mkdir()
            (dataset / "invoice_1.txt").write_text(
                "ACME Ltd.\nInvoice Number: INV-1001\nDate: 2025-01-10\nTotal Amount: $19.99",
                encoding="utf-8",
            )
            output = root / "output.json"

            with mock.patch("local_ai.cli.maybe_create_embedder", return_value=(FakeEmbedder(), False)):
                exit_code = cli.main(["run", "--input-dir", str(dataset), "--output", str(output), "--skip-index"])

            self.assertEqual(exit_code, 0)
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(payload["invoice_1.txt"]["class"], "Invoice")

    def test_search_command_returns_ranked_results(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "dataset"
            index_dir = root / "index"
            dataset.mkdir()

            (dataset / "invoice_1.txt").write_text(
                "ACME Ltd.\nInvoice Number: INV-1001\nPayment due in January.\nTotal Amount: $19.99",
                encoding="utf-8",
            )
            (dataset / "resume_1.txt").write_text(
                "Jane Doe\njane@example.com\nExperience\nEducation\nSkills",
                encoding="utf-8",
            )

            fake_embedder = FakeEmbedder()

            with mock.patch("local_ai.cli.LocalSentenceTransformerEmbedder", return_value=fake_embedder):
                buffer = io.StringIO()
                with mock.patch("sys.stdout", buffer):
                    exit_code = cli.main(
                        [
                            "search",
                            "--query",
                            "payments due in January",
                            "--input-dir",
                            str(dataset),
                            "--index-dir",
                            str(index_dir),
                            "--top-k",
                            "1",
                        ]
                    )

            self.assertEqual(exit_code, 0)
            self.assertIn("invoice_1.txt", buffer.getvalue())

    def test_search_command_missing_model_uses_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "dataset"
            dataset.mkdir()
            (dataset / "doc.txt").write_text("Payment due in January for utility charges.", encoding="utf-8")

            stderr = io.StringIO()
            stdout = io.StringIO()
            with mock.patch("sys.stderr", stderr), mock.patch("sys.stdout", stdout):
                exit_code = cli.main(
                    [
                        "search",
                        "--query",
                        "payments due in January",
                        "--input-dir",
                        str(dataset),
                        "--index-dir",
                        str(root / "index"),
                        "--model-path",
                        str(root / "missing-model"),
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertIn("deterministic hashing fallback", stderr.getvalue())
            self.assertIn("doc.txt", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
