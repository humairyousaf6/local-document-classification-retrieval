from __future__ import annotations

import unittest

from local_ai.classify import classify_document


class FakeEmbedder:
    def encode(self, texts):
        vectors = []
        for text in texts:
            lower = text.lower()
            vectors.append(
                [
                    1.0 if "invoice" in lower else 0.0,
                    1.0 if "resume" in lower or "experience" in lower else 0.0,
                    1.0 if "kwh" in lower or "utility" in lower else 0.0,
                ]
            )
        return vectors


class ClassifyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.embedder = FakeEmbedder()

    def test_invoice_classification(self) -> None:
        text = "Invoice Number: INV-1001\nDate: 2025-01-10\nTotal Amount: $199.99"
        result = classify_document(text, embedder=self.embedder)
        self.assertEqual(result.label, "Invoice")

    def test_resume_classification(self) -> None:
        text = "John Doe\njohn@example.com\nExperience\nEducation\nSkills"
        result = classify_document(text, embedder=self.embedder)
        self.assertEqual(result.label, "Resume")

    def test_utility_bill_classification(self) -> None:
        text = "Utility Statement\nAccount Number: 12345\nUsage: 350 kWh\nAmount Due: $82.15"
        result = classify_document(text, embedder=self.embedder)
        self.assertEqual(result.label, "Utility Bill")

    def test_other_classification(self) -> None:
        text = "Meeting agenda for the project kickoff and stakeholder introductions."
        result = classify_document(text, embedder=self.embedder)
        self.assertEqual(result.label, "Other")

    def test_unclassifiable_classification(self) -> None:
        result = classify_document("x")
        self.assertEqual(result.label, "Unclassifiable")


if __name__ == "__main__":
    unittest.main()
