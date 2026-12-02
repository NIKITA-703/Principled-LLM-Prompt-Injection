"""Check persistence, validation, and recovery of local conversation files."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import chat_history


class ChatHistoryTests(unittest.TestCase):
    """Exercise disk behavior without loading PyTorch or a model."""

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.messages = [
            {"role": "user", "content": "Проект называется PrincipledLLM."},
            {"role": "assistant", "content": "Запомнил название проекта."},
        ]

    def test_round_trip_preserves_russian_and_turn_order(self) -> None:
        path = self.root / "session.json"
        chat_history.save_history(path, self.messages)
        self.assertEqual(chat_history.load_history(path), self.messages)
        self.assertIn("Проект", path.read_text(encoding="utf-8"))
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_failed_replace_preserves_previous_session(self) -> None:
        path = self.root / "session.json"
        chat_history.save_history(path, self.messages)
        previous = path.read_bytes()
        with patch.object(Path, "replace", side_effect=OSError("disk error")):
            with self.assertRaises(OSError):
                chat_history.save_history(path, [])
        self.assertEqual(path.read_bytes(), previous)
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_invalid_messages_are_rejected_without_rewriting(self) -> None:
        path = self.root / "invalid.json"
        for messages in [
            [{"role": "user", "content": "Incomplete turn"}],
            [
                {"role": "system", "content": "Unexpected role"},
                {"role": "assistant", "content": "Reply"},
            ],
            [
                {"role": "user", "content": 123},
                {"role": "assistant", "content": "Reply"},
            ],
        ]:
            with self.subTest(messages=messages):
                data = {
                    "version": 1,
                    "model": "Qwen/Qwen3-1.7B",
                    "messages": messages,
                }
                path.write_text(json.dumps(data), encoding="utf-8")
                previous = path.read_bytes()
                with self.assertRaises(ValueError):
                    chat_history.load_history(path)
                self.assertEqual(path.read_bytes(), previous)

    def test_new_sessions_do_not_reuse_an_existing_path(self) -> None:
        with patch.object(chat_history, "CHAT_DIRECTORY", self.root):
            first = chat_history.new_history_path()
            chat_history.save_history(first, self.messages)
            second = chat_history.new_history_path()
            self.assertNotEqual(first, second)
            self.assertFalse(second.exists())
            self.assertEqual(chat_history.load_history(first), self.messages)
            self.assertEqual(
                chat_history.resolve_history_path("latest"), first
            )


if __name__ == "__main__":
    unittest.main()
