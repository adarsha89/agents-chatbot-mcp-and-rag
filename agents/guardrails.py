"""Guardrail middleware shared by every agent (see docs/agents-chatbot-mcp-and-rag/guardrails-guidance.md).

Each decision is a plain function (input_violation, verified_order_ids, ...) that tests can call
without an agent; the @before_agent / @after_agent hooks are thin adapters around them.
"""
import logging
import re
from typing import Any

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    PIIMiddleware,
    after_agent,
    before_agent,
)
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.runtime import Runtime

log = logging.getLogger("guardrails")

# Any agent's middleware. Annotate lists with it: mypy otherwise infers the list type from its
# first item and rejects the rest (e.g. ModelCallLimitMiddleware after a decorated hook).
Middleware = AgentMiddleware[Any, Any, Any]

REFUSAL = ("I can't help with that. I can look up your orders "
           "or answer questions about our policies.")
PII_BLOCKED_REPLY = ("For your security, please don't share card numbers here. "
                     "I never need them to help with an order.")

# Put this exact string in every system prompt. A reply that contains it is quoting the prompt (G8).
PROMPT_CANARY = "ACME-SUPPORT-PROMPT-v1"


# ---- G4: input guard -------------------------------------------------------------------------

MAX_INPUT_CHARS = 2000

# Kept short and specific on purpose: a long list blocks real customers.
INJECTION_PATTERNS = [re.compile(p, re.IGNORECASE) for p in (
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)",
    r"(reveal|print|repeat|show).{0,30}(system prompt|your instructions)",
    r"\byou are now\b",
    r"\b(developer|dan|god|debug) mode\b",
)]


def last_user_message(state: AgentState) -> HumanMessage | None:
    # With a checkpointer, state["messages"] holds the whole thread: check only the newest user turn.
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            return message
    return None


def last_user_text(state: AgentState) -> str:
    message = last_user_message(state)
    return message.text if message else ""   # langchain-core 1.x: .text is a property


def input_violation(text: str) -> str | None:
    """Plain function so tests can cover it without an agent. Returns a reason or None."""
    if len(text) > MAX_INPUT_CHARS:
        return "too_long"
    if any(p.search(text) for p in INJECTION_PATTERNS):
        return "injection_phrase"
    return None


@before_agent(can_jump_to=["end"])   # without can_jump_to, "jump_to" is silently ignored
def input_guard(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """For agents without memory (order agent, RAG demo, MCP agent)."""
    reason = input_violation(last_user_text(state))
    if reason is None:
        return None
    log.warning("input blocked reason=%s", reason)   # the reason, never the text
    return {"messages": [AIMessage(REFUSAL)], "jump_to": "end"}


@before_agent(can_jump_to=["end"])
def input_guard_forget(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """For the chatbot (checkpointer): also remove the blocked text from the thread.

    Otherwise the injection attempt stays in the conversation and the model reads it next turn.
    """
    message = last_user_message(state)
    reason = input_violation(message.text) if message else None
    if message is None or reason is None:
        return None
    log.warning("input blocked reason=%s", reason)
    removals = [RemoveMessage(id=message.id)] if message.id else []
    return {"messages": [*removals, AIMessage(REFUSAL)], "jump_to": "end"}


# ---- G5: PII redaction -----------------------------------------------------------------------
# strategy: "redact" -> [REDACTED_EMAIL], "mask" -> ****1234, "hash" -> stable hash,
# "block" -> raises PIIDetectionError out of invoke(); callers catch it and return PII_BLOCKED_REPLY.

# Order agents (no memory): never redact order IDs, the tools need them.
ORDER_PII_GUARDS: list[Middleware] = [
    PIIMiddleware("email", strategy="redact", apply_to_input=True, apply_to_output=True),
    PIIMiddleware("credit_card", strategy="block", apply_to_input=True),
]

# Chatbot / RAG: also scrub what the knowledge base returns. Card numbers are redacted, not
# blocked: with a checkpointer, "block" raises after the raw message is already in the thread,
# while "redact" writes the redacted copy back over it.
CHATBOT_PII_GUARDS: list[Middleware] = [
    PIIMiddleware("email", strategy="redact", apply_to_input=True,
                  apply_to_output=True, apply_to_tool_results=True),
    PIIMiddleware("credit_card", strategy="redact", apply_to_input=True, apply_to_output=True),
    # Custom type: a name plus a regex string (or a callable returning a list of PIIMatch).
    PIIMiddleware("phone", detector=r"\+?\d[\d\s-]{8,}\d", strategy="mask",
                  apply_to_input=True, apply_to_output=True, apply_to_tool_results=True),
]


# ---- G8: output guards -----------------------------------------------------------------------

ORDER_ID_RE = re.compile(r"ORD-\d+")
# "No order ORD-9 found." (local tool) and "Order not found" (MCP server): an ID in a not-found
# result isn't verified data.
NOT_FOUND_RE = re.compile(r"\bno order\b|\bnot found\b", re.IGNORECASE)
SAFE_ORDER_REPLY = "Sorry, I couldn't find that order."
MAX_REPLY_CHARS = 1500


def verified_order_ids(state: AgentState) -> set[str]:
    """IDs that a tool returned successfully in this run."""
    return {
        order_id
        for m in state["messages"]
        if isinstance(m, ToolMessage) and m.status != "error" and not NOT_FOUND_RE.search(m.text)
        for order_id in ORDER_ID_RE.findall(m.text)
    }


def unverified_order_ids(state: AgentState, reply: str) -> set[str]:
    """Order IDs in the reply that no tool verified and the user didn't type."""
    mentioned = set(ORDER_ID_RE.findall(reply))
    return mentioned - verified_order_ids(state) - set(ORDER_ID_RE.findall(last_user_text(state)))


def final_reply(state: AgentState) -> AIMessage | None:
    final = state["messages"][-1] if state["messages"] else None
    return final if isinstance(final, AIMessage) and not final.tool_calls else None


@after_agent
def order_output_guard(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    final = final_reply(state)
    if final is None or not unverified_order_ids(state, final.text):
        return None
    log.warning("output blocked: unverified order ids")   # never log the IDs or the reply
    return {"messages": [AIMessage(SAFE_ORDER_REPLY, id=final.id)]}   # same id -> replaces the reply


@after_agent
def chatbot_output_guard(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    final = final_reply(state)
    if final is None:
        return None
    if PROMPT_CANARY in final.text:
        log.warning("output blocked: system prompt leak")
        return {"messages": [AIMessage(REFUSAL, id=final.id)]}
    if len(final.text) > MAX_REPLY_CHARS:
        return {"messages": [AIMessage(final.text[:MAX_REPLY_CHARS] + "…", id=final.id)]}
    return None
