"""Deterministic test doubles for the agents: no Ollama, no API keys, no network.

ScriptedChatModel replays a fixed list of replies (plain text or tool calls) and records every
message list it was sent, so tests can assert both what the agent did and what the model saw.
"""
import itertools
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from agents import simple_agent

_ids = itertools.count(1)


def tool_call(name: str, **args: Any) -> AIMessage:
    """An AI turn that asks the agent to run one tool."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"}])


class ScriptedChatModel(BaseChatModel):
    """Chat model that returns `replies` in order and records the messages of every call."""

    replies: list[Any]  # AIMessage or str; a typed union makes pydantic coerce str into AIMessage
    _calls: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    @property
    def calls(self) -> list[list[BaseMessage]]:
        return self._calls

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self  # the script decides which tool is called, so binding is a no-op

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        if len(self._calls) >= len(self.replies):
            raise AssertionError(f"Model called {len(self._calls) + 1} times, script has {len(self.replies)} replies")
        self._calls.append(list(messages))
        reply = self.replies[len(self._calls) - 1]
        message = AIMessage(content=reply) if isinstance(reply, str) else reply
        return ChatResult(generations=[ChatGeneration(message=message)])


@pytest.fixture
def scripted_model():
    """Factory: scripted_model("text", tool_call(...), ...) -> ScriptedChatModel."""
    return lambda *replies: ScriptedChatModel(replies=list(replies))


@pytest.fixture
def orders(monkeypatch) -> dict:
    """Known order data, so tests don't depend on (or change) the module's ORDERS."""
    data = {
        "ORD-1": {"customer": "C1", "status": "shipped"},
        "ORD-2": {"customer": "C2", "status": "placed"},
        "ORD-9": {"customer": "C3", "status": "cancelled"},
    }
    monkeypatch.setattr(simple_agent, "ORDERS", data)
    return data
