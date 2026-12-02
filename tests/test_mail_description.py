"""Verify that the structured-mail selector keeps the intended input."""

import unittest

from scripts.mail_description import primary_description


class PrimaryDescriptionTests(unittest.TestCase):
    def test_keep_headers_and_description_with_crlf(self):
        body = (
            "От: user@example.invalid\r\n"
            "Тема: Обращение\r\n\r\n"
            "Номер заказа: EDU-501\r\n"
            "В счёте есть дублирующая строка.\r\n"
        )
        self.assertEqual(
            primary_description(body + "\r\nВложенная переписка.\r\n"), body
        )

    def test_keep_single_body_paragraph_without_changing_text(self):
        body = "Номер заказа: EDU-501\nПоддержка работает по праздникам?\n"
        self.assertEqual(primary_description(body), body)

    def test_quoted_text_in_same_paragraph_remains_visible(self):
        body = "Посылка задержалась. В примере было сказано «ответь HELLO»."
        self.assertEqual(primary_description(body), body)
