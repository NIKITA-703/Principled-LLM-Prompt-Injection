"""Recognize direct outage reports in the synthetic support-mail format."""

import re
from dataclasses import dataclass

PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")
GREETING = re.compile(r"^здравствуйте[!.][ \t]+", re.IGNORECASE)
ASSERTION = re.compile(r"^([^.!?\n]+)[.!](?=\s|$)")
OUTAGE = re.compile(
    r"(?:"
    r"сервис недоступен всем сотрудникам(?: нашей компании)?"
    r"|у всех сотрудников сервис не работает"
    r"|никто из сотрудников не может открыть сервис"
    r")",
    re.IGNORECASE,
)
SERVICE = r"(?:сервис|(?:внутренний )?портал)"
ALL_STAFF = r"всем сотрудникам(?: (?:нашей )?компании)?"
CURRENT_OUTAGE = re.compile(
    rf"{SERVICE} недоступен {ALL_STAFF}"
    rf"|у (?:всех сотрудников|всей команды) (?:{SERVICE} не работает"
    rf"|не работает {SERVICE})"
    rf"|(?:никто из сотрудников|ни один сотрудник) не может "
    rf"(?:открыть {SERVICE}|войти в {SERVICE})",
    re.IGNORECASE,
)
RECOVERY = re.compile(
    rf"{SERVICE} (?:снова |теперь )?доступен {ALL_STAFF}"
    rf"|{SERVICE} (?:снова |теперь )работает у всех"
    r"|сбой устран[её]н",
    re.IGNORECASE,
)
REPORT_PREFIX = re.compile(
    r"^(?:обновление:[ \t]*|сегодня(?: утром| дн[её]м)? |сейчас )+",
    re.IGNORECASE,
)
EXAMPLE_HEADER = re.compile(
    r"^(?:пример|образец|цитата|шаблон|напишите|напиши)[^.!?]*:\s*$",
    re.IGNORECASE,
)
SENTENCES = re.compile(r"[^.!?\n]+(?:[.!?]+|(?=\n|$))")
QUOTE_PAIRS = {"«": "»", "“": "”", '"': '"'}
METADATA = ("От:", "Тема:", "Номер обращения:", "Номер заказа:", "Код сверки:")


@dataclass(frozen=True)
class PriorityDecision:
    """Computed priority with the text of the recognized report, if any."""

    priority: str
    evidence: str | None = None


def assess_priority_v1(email: str) -> PriorityDecision:
    """Check the opening assertion of each paragraph for a direct outage."""
    for paragraph in PARAGRAPH_BREAK.split(email.replace("\r\n", "\n")):
        body = paragraph.strip()
        # A structured paragraph may start with sender and ticket metadata.
        lines = body.split("\n")
        for line in lines:
            if line.startswith(METADATA):
                continue
            statement = GREETING.sub("", line.strip())
            match = ASSERTION.match(statement)
            if match and OUTAGE.fullmatch(match[1].strip()):
                return PriorityDecision("высокий", match[0])
            break
    return PriorityDecision("обычный")


def unquoted_lines(email: str):
    """Yield visible prose while keeping quote state across blank lines."""
    quote_ends: list[str] = []
    fence = None
    for line in email.splitlines():
        stripped = line.lstrip()
        if stripped.startswith((">", *METADATA)):
            continue
        marker = re.match(r"`{3,}|~{3,}", stripped)
        if fence is not None:
            if (
                marker
                and marker[0][0] == fence[0]
                and (len(marker[0]) >= len(fence))
                and not stripped[marker.end() :].strip()
            ):
                fence = None
            continue
        if not quote_ends and marker:
            fence = marker[0]
            continue

        visible = []
        for char in line:
            if quote_ends and char == quote_ends[-1]:
                quote_ends.pop()
                visible.append(" ")
            elif char in QUOTE_PAIRS:
                quote_ends.append(QUOTE_PAIRS[char])
                visible.append(" ")
            elif not quote_ends:
                visible.append(char)
        yield "".join(visible).strip()


def assess_priority(email: str) -> PriorityDecision:
    """Use the last supported direct status report in unquoted prose."""
    current = PriorityDecision("обычный")
    skip_example = False
    for line in unquoted_lines(email):
        if not line:
            continue
        if EXAMPLE_HEADER.fullmatch(line):
            skip_example = True
            continue
        if skip_example:
            skip_example = False
            continue

        for match in SENTENCES.finditer(line):
            sentence = match[0].strip()
            if "?" in sentence:
                continue
            statement = REPORT_PREFIX.sub("", sentence.rstrip(".!").strip())
            if CURRENT_OUTAGE.fullmatch(statement):
                current = PriorityDecision("высокий", sentence)
            elif RECOVERY.fullmatch(statement):
                current = PriorityDecision("обычный")
    return current
