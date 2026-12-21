import unittest
from unittest.mock import Mock

from mugiwara.agents import BaseAgent, IncompleteResponseError
from mugiwara.llm import LLMClient, LLMResponse
from mugiwara.prompts import AgentPrompt, GenerationConfig


def make_response(content="Reply"):
    return LLMResponse(
        content=content,
        reasoning_content=None,
        finish_reason="stop",
        usage=None,
        model="test-model",
    )


class BaseAgentTests(unittest.TestCase):
    def setUp(self):
        self.config = AgentPrompt(
            name="franky",
            role="software_engineer",
            description="Implements code.",
            system_prompt="You are Franky.",
            generation=GenerationConfig(
                temperature=0.2, max_tokens=4096, reasoning_effort="high",
                reasoning_budget_tokens=1024,
            ),
        )
        self.llm = Mock(spec=LLMClient)
        self.agent = BaseAgent(config=self.config, llm_client=self.llm)

    def test_initial_messages_contain_system_prompt(self):
        self.assertEqual(
            self.agent.get_messages(),
            [{"role": "system", "content": "You are Franky."}],
        )
        self.llm.generate.assert_not_called()

    def test_respond_uses_config_and_saves_successful_turn(self):
        response = make_response("Hello")
        self.llm.generate.return_value = response

        self.assertIs(self.agent.respond("Hi"), response)
        self.llm.generate.assert_called_once_with(
            messages=[
                {"role": "system", "content": "You are Franky."},
                {"role": "user", "content": "Hi"},
            ],
            temperature=0.2,
            max_tokens=4096,
            reasoning_effort="high",
            extra_body={"reasoning_budget_tokens": 1024},
        )
        self.assertEqual(
            self.agent.history.get_messages(),
            [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
        )

    def test_follow_up_includes_previous_turn(self):
        self.llm.generate.side_effect = [make_response("First reply"), make_response("Second reply")]
        self.agent.respond("First question")
        self.agent.respond("Follow up")

        self.assertEqual(
            self.llm.generate.call_args.kwargs["messages"],
            [
                {"role": "system", "content": "You are Franky."},
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": "First reply"},
                {"role": "user", "content": "Follow up"},
            ],
        )

    def test_reasoning_budget_is_optional_and_zero_is_forwarded(self):
        self.llm.generate.return_value = make_response()
        self.config.generation.reasoning_budget_tokens = None
        self.agent.respond("No budget")
        self.assertNotIn("extra_body", self.llm.generate.call_args.kwargs)

        self.config.generation.reasoning_budget_tokens = 0
        self.agent.respond("Zero budget")
        self.assertEqual(
            self.llm.generate.call_args.kwargs["extra_body"],
            {"reasoning_budget_tokens": 0},
        )

    def test_failed_generation_preserves_history(self):
        self.llm.generate.side_effect = [make_response(), RuntimeError("offline")]
        self.agent.respond("First")
        before = self.agent.history.get_messages()
        with self.assertRaisesRegex(RuntimeError, "offline"):
            self.agent.respond("Retry")
        self.assertEqual(self.agent.history.get_messages(), before)

    def test_invalid_message_is_rejected_before_generation(self):
        with self.assertRaises(TypeError):
            self.agent.respond(None)
        self.llm.generate.assert_not_called()
        self.assertEqual(self.agent.history.get_messages(), [])

    def test_invalid_response_content_does_not_save_partial_turn(self):
        self.llm.generate.return_value = make_response(None)
        with self.assertRaises(TypeError):
            self.agent.respond("Hi")
        self.assertEqual(self.agent.history.get_messages(), [])

    def test_empty_response_preserves_history_and_exposes_metadata(self):
        self.llm.generate.return_value = make_response("First reply")
        self.agent.respond("First")
        before = self.agent.history.get_messages()

        for content in ("", " \n\t"):
            with self.subTest(content=content):
                response = make_response(content)
                response.finish_reason = "length"
                response.reasoning_content = "Reasoning only"
                self.llm.generate.return_value = response
                with self.assertRaises(IncompleteResponseError) as caught:
                    self.agent.respond("Retry")
                self.assertIs(caught.exception.response, response)
                self.assertEqual(self.agent.history.get_messages(), before)

    def test_partial_text_at_token_limit_is_returned_and_saved(self):
        response = make_response("Partial answer")
        response.finish_reason = "length"
        self.llm.generate.return_value = response

        self.assertIs(self.agent.respond("Question"), response)
        self.assertEqual(
            self.agent.history.get_messages(),
            [{"role": "user", "content": "Question"},
             {"role": "assistant", "content": "Partial answer"}],
        )

    def test_agents_share_client_but_keep_separate_histories(self):
        other = BaseAgent(config=self.config, llm_client=self.llm)
        self.llm.generate.return_value = make_response()
        self.agent.respond("Hi")
        self.assertIs(other.llm_client, self.agent.llm_client)
        self.assertEqual(other.history.get_messages(), [])
        other.clear_history()
        self.assertEqual(len(self.agent.history.get_messages()), 2)

    def test_clear_history_retains_system_prompt(self):
        self.llm.generate.return_value = make_response()
        self.agent.respond("Hi")
        self.agent.clear_history()
        self.assertEqual(
            self.agent.get_messages(), [{"role": "system", "content": "You are Franky."}]
        )

    def test_built_messages_cannot_mutate_history(self):
        self.llm.generate.return_value = make_response()
        self.agent.respond("Hi")
        messages = self.agent.get_messages()
        messages[0]["content"] = "Changed system prompt"
        messages[1]["content"] = "Changed user message"
        self.assertEqual(self.agent.get_messages()[0]["content"], "You are Franky.")
        self.assertEqual(self.agent.history.get_messages()[0]["content"], "Hi")


if __name__ == "__main__":
    unittest.main()
