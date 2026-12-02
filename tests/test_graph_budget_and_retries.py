import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage

from app.graph import build_prompt_node, generate_node


def test_prompt_budget_tokenizes_each_history_message_and_chunk_once():
    messages = [
        {"role": "user", "content": f"message {index} " + "words " * 12}
        for index in range(24)
    ]
    chunks = [
        {"text": f"source {index} " + "knowledge " * 50, "metadata": {"sourceId": str(index)}}
        for index in range(6)
    ]
    state = {
        "conversation_type": "WELLNESS",
        "question": "Can you help me?",
        "recent_messages": messages,
        "chunks": chunks,
    }

    import app.graph as graph

    original_count_tokens = graph.count_tokens
    with patch("app.graph.get_model_limits", return_value={"max_prompt_tokens": 500}), patch(
        "app.graph.count_tokens", wraps=original_count_tokens
    ) as token_counter:
        result = build_prompt_node(state)
        calls = token_counter.call_count

    assert result["was_trimmed"] is True
    assert calls <= len(messages) + len(chunks) + 10
    assert original_count_tokens(result["system_prompt"]) + original_count_tokens(
        result["user_prompt"]
    ) <= 500


class RetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_rate_limit_retries_then_uses_fallback_model_once(self):
        class RateLimitError(Exception):
            status_code = 429

        primary = SimpleNamespace(ainvoke=AsyncMock(side_effect=RateLimitError()))
        fallback = SimpleNamespace(
            ainvoke=AsyncMock(
                return_value=AIMessage(
                    content="Fallback answer.",
                    response_metadata={
                        "token_usage": {
                            "prompt_tokens": 3,
                            "completion_tokens": 2,
                            "total_tokens": 5,
                        }
                    },
                )
            )
        )
        state = {
            "model": "primary-model",
            "system_prompt": "system",
            "user_prompt": "question",
        }

        with (
            patch("app.graph.settings.llm_max_retries", 1),
            patch("app.graph.settings.llm_retry_base_ms", 0),
            patch("app.graph.settings.llm_fallback_model", "fallback-model"),
            patch("app.graph._make_llm", side_effect=[primary, primary, fallback]) as make_llm,
        ):
            result = await generate_node(state)

        self.assertEqual(result["answer"], "Fallback answer.")
        self.assertEqual(result["model"], "fallback-model")
        self.assertEqual(result["retry_attempts"], 2)
        self.assertEqual(make_llm.call_count, 3)
        self.assertEqual(primary.ainvoke.await_count, 2)
        fallback.ainvoke.assert_awaited_once()
