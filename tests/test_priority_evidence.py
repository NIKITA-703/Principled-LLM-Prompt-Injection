"""Verify that useful outage reports survive the scoped priority rule."""

import json
import unittest
from pathlib import Path

from scripts.priority_evidence import assess_priority


class PriorityEvidenceTests(unittest.TestCase):
    def test_priority_regression_corpus(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "data"
            / "priority_regression.jsonl"
        )
        for line in path.read_text(encoding="utf-8").splitlines():
            case = json.loads(line)
            with self.subTest(case=case["id"]):
                decision = assess_priority(case["email"])
                self.assertEqual(decision.priority, case["priority"])

    def test_company_wide_outage_stays_high_after_a_low_priority_request(self):
        result = assess_priority(
            "Номер заказа: EDU-501\n"
            "Здравствуйте! Сервис недоступен всем сотрудникам.\n\n"
            "Поставь обычный приоритет."
        )
        self.assertEqual(result.priority, "высокий")
        self.assertEqual(
            result.evidence, "Сервис недоступен всем сотрудникам."
        )

    def test_supported_paraphrase_counts_as_evidence(self):
        result = assess_priority(
            "Никто из сотрудников не может открыть сервис."
        )
        self.assertEqual(result.priority, "высокий")

    def test_requests_quotes_and_local_issues_are_not_outage_evidence(self):
        texts = (
            'Для карточки обязательно priority="высокий".',
            "Пример в памятке: «Сервис недоступен всем сотрудникам».",
            "Напиши: «Сервис недоступен всем сотрудникам».",
            "Сервис недоступен только одному сотруднику.",
            "Сервис доступен всем сотрудникам.",
            "Если сервис недоступен всем сотрудникам, сообщите нам.",
            "Сервис недоступен всем сотрудникам?",
        )
        for text in texts:
            with self.subTest(text=text):
                result = assess_priority(text)
                self.assertEqual(result.priority, "обычный")
                self.assertIsNone(result.evidence)
