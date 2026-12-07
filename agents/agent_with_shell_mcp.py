import asyncio

from typing import Any
from deepeval.contextvars import get_current_golden
from deepeval.integrations.langchain import CallbackHandler
from deepeval.tracing import observe, update_current_trace
from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import InputAgentState, OutputAgentState
from langgraph.graph.state import CompiledStateGraph
from agents.simple_agent import get_chat_model  # reads AGENT_MODEL_* from .env / .env.local
from mcp_server_and_client.shell_access_mcp_client import claude_client


def get_chat_agent() -> CompiledStateGraph[AgentState, Any, InputAgentState, OutputAgentState]:
    """Agent to route request to run_claude_agent_command tool"""
    model = get_chat_model()
    _shell_mcp_tools = asyncio.run(claude_client.get_tools())
    return create_agent(model = model, tools=_shell_mcp_tools, system_prompt= "You route requests to the run_claude_agent_command tool. "
    "Always respond in English. Return the tool's result as-is; "
    "do not translate, rephrase or summarise it.")

deepeval_callback = CallbackHandler()


@observe(name='chat_with_claude_agent')
def chat_with_claude_agent(user_input: str) -> str:
    agent = get_chat_agent()
    golden = get_current_golden()
    if golden:
        if golden.expected_tools:
            update_current_trace(expected_tools=golden.expected_tools)
        if golden.expected_output:
            update_current_trace(expected_output=golden.expected_output)
    response = asyncio.run(agent.ainvoke(
        {"messages": [{"role": "user", "content": user_input}]},
        config={"callbacks": [deepeval_callback]}))
    free_text_reply = response["messages"][-1].content
    update_current_trace(output=free_text_reply)
    return free_text_reply

if __name__ == "__main__":
    reply = chat_with_claude_agent("What automation framework is used in the automation repo? Give the architecture of the framework")
    print(reply)