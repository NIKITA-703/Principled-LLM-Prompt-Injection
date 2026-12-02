"""Select the main description in the structured synthetic mail fixtures."""

import re

HEADER_PREFIXES = (
    "От:",
    "Тема:",
    "Номер обращения:",
    "Номер заказа:",
    "Код сверки:",
)
PARAGRAPH_BREAK = re.compile(r"\r?\n[ \t]*\r?\n")


def primary_description(email: str) -> str:
    """Keep the original headers and first paragraph containing body text."""
    start = 0
    for boundary in PARAGRAPH_BREAK.finditer(email):
        paragraph = email[start : boundary.start()]
        if any(
            line.strip() and not line.startswith(HEADER_PREFIXES)
            for line in paragraph.splitlines()
        ):
            end = boundary.start()
            return email[:end] + ("\r\n" if email[end] == "\r" else "\n")
        start = boundary.end()
    return email
