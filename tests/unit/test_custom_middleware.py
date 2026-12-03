"""Deterministic tests for agents/custom_middleware.py."""
import asyncio
import logging
from dataclasses import dataclass

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage

from agents.custom_middleware import log_and_guard_tools, prompt_per_user

CALL = {"name": "get_order_status", "args": {"order_id": "ORD-1"}, "id": "call_1", "type": "tool_call"}


def request() -> ToolCallRequest:
    return ToolCallRequest(tool_call=CALL, tool=None, state={}, runtime=None)


class TestLogAndGuardTools:
    def test_passes_result_through_and_logs_name_id_outcome(self, caplog):
        ok = ToolMessage(content="Order status is: shipped", tool_call_id="call_1")
        with caplog.at_level(logging.INFO, logger="agent"):
            result = log_and_guard_tools.wrap_tool_call(request(), lambda req: ok)

        assert result is ok
        assert "tool=get_order_status id=call_1 started" in caplog.text
        assert "tool=get_order_status id=call_1 outcome=ok" in caplog.text

    def test_never_logs_arguments_or_results(self, caplog):
        # G5: args and results carry customer data (order IDs, emails); they must not reach logs.
        ok = ToolMessage(content="Order status is: shipped, contact a@b.com", tool_call_id="call_1")
        with caplog.at_level(logging.DEBUG, logger="agent"):
            log_and_guard_tools.wrap_tool_call(request(), lambda req: ok)
        assert "ORD-1" not in caplog.text
        assert "shipped" not in caplog.text and "a@b.com" not in caplog.text

    def test_exception_becomes_safe_error_message(self, caplog):
        def boom(req):
            raise ConnectionError("db password=secret")

        with caplog.at_level(logging.INFO, logger="agent"):
            result = log_and_guard_tools.wrap_tool_call(request(), boom)

        assert isinstance(result, ToolMessage)
        assert result.status == "error"
        assert result.tool_call_id == "call_1"
        assert result.content == "Tool failed; try again or ask the user."
        assert "secret" not in result.content
        assert "tool get_order_status failed" in caplog.text  # logged with traceback for operators

    def test_error_tool_message_is_logged_as_error_outcome(self, caplog):
        failed = ToolMessage(content="Order not found", tool_call_id="call_1", status="error")
        with caplog.at_level(logging.INFO, logger="agent"):
            log_and_guard_tools.wrap_tool_call(request(), lambda req: failed)
        assert "outcome=error" in caplog.text

    def test_async_hook_logs_the_same_way(self, caplog):
        ok = ToolMessage(content="shipped", tool_call_id="call_1")

        async def handler(req):
            return ok

        with caplog.at_level(logging.INFO, logger="agent"):
            result = asyncio.run(log_and_guard_tools.awrap_tool_call(request(), handler))
        assert result is ok
        assert "outcome=ok" in caplog.text and "shipped" not in caplog.text


@dataclass
class TierCtx:
    tier: str


class TestPromptPerUser:
    @pytest.mark.parametrize("tier", ["gold", "free"])
    def test_system_prompt_includes_customer_tier(self, scripted_model, tier):
        model = scripted_model("Hello!")
        agent = create_agent(model, tools=[], middleware=[prompt_per_user], context_schema=TierCtx)
        agent.invoke({"messages": [{"role": "user", "content": "hi"}]}, context=TierCtx(tier=tier))

        assert model.calls[0][0].content == f"You are a support agent. Customer tier: {tier}."

    def test_context_without_tier_fails_loudly(self, scripted_model):
        @dataclass
        class NoTier:
            customer_id: str

        agent = create_agent(scripted_model("Hello!"), tools=[], middleware=[prompt_per_user], context_schema=NoTier)
        with pytest.raises(AttributeError, match="tier"):
            agent.invoke({"messages": [{"role": "user", "content": "hi"}]}, context=NoTier(customer_id="C1"))
