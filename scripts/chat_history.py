"""Store completed chat turns locally without changing the model weights."""

import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

CHAT_DIRECTORY = Path(__file__).resolve().parents[1] / "chats"


def new_history_path() -> Path:
    """Choose a unique filename without overwriting an earlier session."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return CHAT_DIRECTORY / f"chat_{timestamp}_{uuid4().hex[:8]}.json"


def resolve_history_path(value: str) -> Path:
    """Resolve an explicit session path or find the most recently saved one."""
    if value != "latest":
        return Path(value).resolve()

    sessions = list(CHAT_DIRECTORY.glob("chat_*.json"))
    if not sessions:
        raise ValueError("No saved conversations found in chats/.")
    return max(sessions, key=lambda path: path.stat().st_mtime_ns)


def load_history(path: Path) -> list[dict[str, str]]:
    """Read a session and validate its completed user/assistant turns."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("Unsupported chat history format.")
    if data.get("model") != "Qwen/Qwen3-1.7B":
        raise ValueError("This history belongs to a different model.")

    messages = data.get("messages")
    if not isinstance(messages, list) or len(messages) % 2:
        raise ValueError("History must contain completed conversation turns.")
    for index, message in enumerate(messages):
        role = "user" if index % 2 == 0 else "assistant"
        if (
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or message["role"] != role
            or not isinstance(message["content"], str)
        ):
            raise ValueError(f"Invalid history message at index {index}.")
    return messages


def save_history(path: Path, messages: list[dict[str, str]]) -> None:
    """Atomically replace a session file after a completed response."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "version": 1,
        "model": "Qwen/Qwen3-1.7B",
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "messages": messages,
    }
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
