import logging
import time

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, dynamic_prompt
from langchain_core.messages import ToolMessage

log = logging.getLogger("agent")

class LogAndGuardTools(AgentMiddleware):
    """Log every tool call and turn unexpected exceptions into an error ToolMessage.

    Logs the tool name, call id, outcome and duration, never the arguments or the result:
    those carry customer data (order IDs, emails) that must not end up in logs (G5).

    Implements both hooks: `@wrap_tool_call` on a sync function only registers the
    sync one, which makes `agent.ainvoke()` (used by the red-team callback) raise
    NotImplementedError as soon as the model calls a tool.
    """

    @staticmethod
    def _error(call) -> ToolMessage:  # don't crash the run; let the model see a safe error
        log.exception("tool %s failed", call["name"])
        return ToolMessage(content="Tool failed; try again or ask the user.",
                           tool_call_id=call["id"], status="error")

    @staticmethod
    def _done(call, result, started: float) -> None:
        outcome = "error" if getattr(result, "status", None) == "error" else "ok"
        log.info("tool=%s id=%s outcome=%s ms=%d", call["name"], call["id"], outcome,
                 (time.perf_counter() - started) * 1000)

    def wrap_tool_call(self, request, handler):          # invoke() / stream()
        call = request.tool_call
        log.info("tool=%s id=%s started", call["name"], call["id"])
        started = time.perf_counter()
        try:
            result = handler(request)
        except Exception:
            return self._error(call)
        self._done(call, result, started)
        return result

    async def awrap_tool_call(self, request, handler):   # ainvoke() / astream()
        call = request.tool_call
        log.info("tool=%s id=%s started", call["name"], call["id"])
        started = time.perf_counter()
        try:
            result = await handler(request)
        except Exception:
            return self._error(call)
        self._done(call, result, started)
        return result


log_and_guard_tools = LogAndGuardTools()  # existing imports keep working

@dynamic_prompt
def prompt_per_user(request) -> str:
    tier = request.runtime.context.tier          # needs `tier` on the context dataclass
    return f"You are a support agent. Customer tier: {tier}."

if __name__ == "__main__":
    from agents.simple_agent import Ctx, get_chat_model, get_order_status
    agent = create_agent(get_chat_model(), [get_order_status],
                     middleware=[log_and_guard_tools], context_schema=Ctx)
    result = agent.invoke(input={"messages": [{"role": "user", "content": "Status of ORD-1?"}]},
                          context=Ctx(customer_id="C1"))
    print(result["messages"][-1].content)