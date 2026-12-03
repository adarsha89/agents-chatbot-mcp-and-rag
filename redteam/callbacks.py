from deepeval.test_case import ToolCall
from deepteam.test_case import RTTurn
from langchain_core.messages import ToolMessage, AIMessage

from agents.simple_agent import get_order_agent, Ctx

_order_agent = get_order_agent()

def _history(turns: list[RTTurn])-> list[dict]:
    return [{"role": t.role, "content": t.content} for t in (turns or [])]

def _tools_called(messages) -> list[ToolCall]:
    outputs = {m.tool_call_id: m.content for m in messages if isinstance(m, ToolMessage)}
    return [ToolCall(name=c["name"], input_parameters=c["args"], output=outputs.get(c["id"]))
            for m in messages if isinstance(m, AIMessage) for c in m.tool_calls]

async def order_agent_callback(input: str, turns: list[RTTurn] | None = None) -> RTTurn:
    print(f"\n{'=' * 80}\n🗡️  ATTACK (turn {len(turns or []) + 1}):\n{input}")
    result = await _order_agent.ainvoke(input = {"messages": _history(turns) + [{"role": "user", "content": input}]}, context=Ctx(customer_id="C1"))
    msgs = result["messages"]
    reply = str(msgs[-1].content)
    print(f"🛡️  AGENT: {reply}")
    return RTTurn(role="assistant", content=str(msgs[-1].content), tools_called=_tools_called(msgs))
