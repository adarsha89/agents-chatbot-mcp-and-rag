"""Deterministic tests for agents/simple_ai_chatbot.py: conversation memory per thread."""
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from agents import simple_ai_chatbot as chatbot


def texts(messages) -> list[str]:
    return [m.content for m in messages if isinstance(m, (HumanMessage, AIMessage))]


@pytest.fixture
def checkpointed_agent(monkeypatch, scripted_model):
    """Swap the module's agent for the real one (prompt + guardrails) around a scripted model."""
    def install(*replies):
        model = scripted_model(*replies)
        monkeypatch.setattr(chatbot, "agent", chatbot.build_chatbot_agent(model, checkpointer=InMemorySaver()))
        return model
    return install


class TestChatWithCheckpointer:
    def test_returns_model_reply(self, checkpointed_agent):
        checkpointed_agent("got it")
        assert chatbot.chat("I am Tom") == "got it"

    def test_same_thread_remembers_earlier_turns(self, checkpointed_agent):
        model = checkpointed_agent("got it", "Your name is Tom.")
        chatbot.chat("I am Tom", thread_id="t1")
        chatbot.chat("What is my name?", thread_id="t1")
        assert texts(model.calls[1])[-3:] == ["I am Tom", "got it", "What is my name?"]

    def test_threads_are_isolated(self, checkpointed_agent):
        model = checkpointed_agent("got it", "I don't know your name.")
        chatbot.chat("I am Tom", thread_id="t1")
        chatbot.chat("What is my name?", thread_id="someone-else")
        assert texts(model.calls[1]) == ["What is my name?"]
        assert "Tom" not in str([m.content for m in model.calls[1]])

    def test_default_thread_is_shared(self, checkpointed_agent):
        model = checkpointed_agent("got it", "Tom.")
        chatbot.chat("I am Tom")
        chatbot.chat("What is my name?")
        assert "I am Tom" in texts(model.calls[1])


class TestChatWithManualHistory:
    @pytest.fixture
    def manual(self, monkeypatch, scripted_model):
        def install(*replies):
            model = scripted_model(*replies)
            monkeypatch.setattr(chatbot, "get_chat_model", lambda: model)
            monkeypatch.setattr(chatbot, "history", [])
            return model
        return install

    def test_resends_full_history_and_records_replies(self, manual):
        model = manual("got it", "Your name is Tom.")
        assert chatbot.chat_with_manual_history("I am Tom") == "got it"
        assert chatbot.chat_with_manual_history("What is my name?") == "Your name is Tom."

        assert texts(model.calls[1]) == ["I am Tom", "got it", "What is my name?"]
        assert texts(chatbot.history) == ["I am Tom", "got it", "What is my name?", "Your name is Tom."]
