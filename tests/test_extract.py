from __future__ import annotations

import unittest

from local_ai.extract import extract_fields


class ExtractTests(unittest.TestCase):
    def test_extract_invoice_fields(self) -> None:
        text = "\n".join(
            [
                "ACME Ltd.",
                "Invoice Number: INV-1234",
                "Invoice Date: 2025-01-01",
                "Total Amount: $350.50",
            ]
        )
        result = extract_fields("Invoice", text)
        self.assertEqual(result["invoice_number"], "INV-1234")
        self.assertEqual(result["date"], "2025-01-01")
        self.assertEqual(result["company"], "ACME Ltd.")
        self.assertEqual(result["total_amount"], 350.5)

    def test_extract_resume_fields(self) -> None:
        text = "\n".join(
            [
                "John Doe",
                "john@example.com",
                "123-456-7890",
                "8 years of experience in software engineering",
            ]
        )
        result = extract_fields("Resume", text)
        self.assertEqual(result["name"], "John Doe")
        self.assertEqual(result["email"], "john@example.com")
        self.assertEqual(result["phone"], "123-456-7890")
        self.assertEqual(result["experience_years"], 8)

    def test_extract_utility_bill_fields(self) -> None:
        text = "\n".join(
            [
                "City Power",
                "Account Number: ACC-9988",
                "Statement Date: Jan 5, 2025",
                "Usage: 420 kWh",
                "Amount Due: $87.45",
            ]
        )
        result = extract_fields("Utility Bill", text)
        self.assertEqual(result["account_number"], "ACC-9988")
        self.assertEqual(result["date"], "2025-01-05")
        self.assertEqual(result["usage_kwh"], 420.0)
        self.assertEqual(result["amount_due"], 87.45)

    def test_other_document_returns_only_class(self) -> None:
        result = extract_fields("Other", "General notes")
        self.assertEqual(result, {"class": "Other"})


if __name__ == "__main__":
    unittest.main()
