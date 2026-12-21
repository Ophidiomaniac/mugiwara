import unittest

from mugiwara.agents import ConversationHistory


class ConversationHistoryTests(unittest.TestCase):
    def setUp(self):
        self.history = ConversationHistory()

    def test_new_history_is_empty(self):
        self.assertEqual(self.history.get_messages(), [])

    def test_messages_preserve_roles_content_and_order(self):
        self.history.add_user("Explain decorators.")
        self.history.add_assistant("A decorator wraps a callable.")
        self.history.add_user("Show an example.")

        self.assertEqual(
            self.history.get_messages(),
            [
                {"role": "user", "content": "Explain decorators."},
                {"role": "assistant", "content": "A decorator wraps a callable."},
                {"role": "user", "content": "Show an example."},
            ],
        )

    def test_returned_messages_are_independent_copies(self):
        self.history.add_user("Original")
        messages = self.history.get_messages()
        messages[0]["content"] = "Changed"
        messages.append({"role": "assistant", "content": "Extra"})

        self.assertEqual(self.history.get_messages(), [{"role": "user", "content": "Original"}])

    def test_histories_are_independent(self):
        other = ConversationHistory()
        self.history.add_user("Franky's task")
        other.add_user("Zoro's task")
        self.history.clear()

        self.assertEqual(self.history.get_messages(), [])
        self.assertEqual(other.get_messages(), [{"role": "user", "content": "Zoro's task"}])

    def test_clear_allows_reuse(self):
        self.history.add_user("First")
        self.history.add_assistant("Reply")
        self.history.clear()
        self.history.clear()
        self.assertEqual(self.history.get_messages(), [])

        self.history.add_user("Next")
        self.assertEqual(self.history.get_messages(), [{"role": "user", "content": "Next"}])

    def test_rejects_non_string_content_without_changing_history(self):
        self.history.add_user("Keep this")
        for method in (self.history.add_user, self.history.add_assistant):
            for content in (None, 42, {"text": "invalid"}):
                with self.subTest(method=method.__name__, content=content):
                    with self.assertRaises(TypeError):
                        method(content)

        self.assertEqual(self.history.get_messages(), [{"role": "user", "content": "Keep this"}])

    def test_accepts_empty_string_content(self):
        self.history.add_user("")
        self.history.add_assistant("")
        self.assertEqual(
            self.history.get_messages(),
            [{"role": "user", "content": ""}, {"role": "assistant", "content": ""}],
        )


if __name__ == "__main__":
    unittest.main()
