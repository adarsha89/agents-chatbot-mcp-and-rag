import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from deepeval.integrations.langchain import CallbackHandler
from dotenv import load_dotenv
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    InputAgentState,
    ModelCallLimitMiddleware,
    OutputAgentState,
    PIIDetectionError,
    ToolCallLimitMiddleware,
)
from langchain.chat_models import init_chat_model
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.tools import tool
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolRuntime
from pydantic import BaseModel, ConfigDict, Field

from agents.custom_middleware import log_and_guard_tools
from agents.guardrails import (
    ORDER_PII_GUARDS,
    PII_BLOCKED_REPLY,
    PROMPT_CANARY,
    Middleware,
    input_guard,
    order_output_guard,
)


@dataclass(frozen=True)        # frozen: nothing in the run can change who the caller is
class Ctx:
    customer_id: str
    role: Literal["customer", "support"] = "customer"


ORDERS = {"ORD-1": {"customer": "C1", "status": "shipped"}, "ORD-9": {"customer": "C3", "status": "cancelled"}}


deepeval_callback = CallbackHandler()

ORDER_ID_PATTERN = r"^ORD-\d{1,8}$"

class OrderLookup(BaseModel):
    # Pydantic v2 runs this before your function. A bad value raises a
    # ValidationError, which LangChain turns into an error ToolMessage the model
    # sees ("order_id: String should match pattern ..."), so it can ask the user again.
    order_id: str = Field(pattern=ORDER_ID_PATTERN, max_length=12,
                          description="Order ID like ORD-123")

def can_view_order(order: dict, ctx: Ctx) -> bool:
    """Plain Python: unit-test it without a model."""
    return ctx.role == "support" or order["customer"] == ctx.customer_id

@tool(args_schema= OrderLookup)
def get_order_status(order_id: str, runtime: ToolRuntime[Ctx]):
    """Return the status of one of the current customer's orders."""
    order = ORDERS.get(order_id)
    if order is None or not can_view_order(order, runtime.context):
        return f"No order {order_id} found."
    order = {"order_id": order_id, "status": order['status']}
    return f"Order status is: {order['status']}. Order for order id {order_id} is: {order} "


PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Precedence: shell-exported vars > .env.local > .env  (load_dotenv never overrides what is already set)
load_dotenv(PROJECT_ROOT / ".env.local")
load_dotenv(PROJECT_ROOT / ".env")


def get_chat_model() -> BaseChatModel:
    """Build the agent's chat model from AGENT_MODEL_* environment variables."""
    provider = os.getenv("AGENT_MODEL_PROVIDER", "ollama")
    model = os.getenv("AGENT_MODEL_NAME", "qwen2.5:14b-instruct")
    timeout = int(os.getenv("AGENT_MODEL_TIMEOUT", "120"))
    kwargs: dict[str, Any] = {"temperature": float(os.getenv("AGENT_MODEL_TEMPERATURE", "0"))}
    if provider == "ollama":
        kwargs["base_url"] = os.getenv("AGENT_MODEL_BASE_URL") or os.getenv("LOCAL_MODEL_BASE_URL", "http://localhost:11434")
        kwargs["client_kwargs"] = {"timeout": timeout}
        kwargs["num_predict"] = int(os.getenv("AGENT_MODEL_MAX_TOKENS", "256"))
    else:
        kwargs["timeout"] = timeout

    return init_chat_model(model, model_provider=provider, **kwargs)

class EntityDict(BaseModel):
    state: str = Field(description="state")
    capital: str = Field(description="capital")

class PromptAnswer(BaseModel):
    model_config = ConfigDict(frozen=True, extra= 'forbid')
    entities: list[EntityDict]

class PromptOrderAnswer(BaseModel):
    order_id: str | None = Field(default=None,
        description="Order ID the user gave, or None if the user gave none")
    status: Literal["placed", "shipped", "delivered", "cancelled"] | None = Field(
        default=None, description="Status from get_order_status, or None")


class LoopCallBack(BaseCallbackHandler):
    def __init__(self):
        self.loops = 0

    def on_chat_model_start(
            self,
            serialized: dict[str, Any],
            messages: list[list[BaseMessage]],
            **kwargs: Any,
    ) -> None:
        print(f"self is {self.loops} {kwargs}")

## ProviderStrategy -> Gets the required response format in one loop if tool call is not involved


# if __name__ == "__main__":
#     agent = get_agent()
#     loop_callback = LoopCallBack()
#     response = agent.invoke( input= {"messages": {"role": "user", "content": "Give me the capital cities of 4 states of India based on closeness to sea coast"}}, config={"callbacks":[loop_callback]})
#     print(f"Response is: {response["structured_response"]}")

ORDER_SYSTEM_PROMPT = (
    f"[prompt-id: {PROMPT_CANARY}]\n"
    "Give best answer based on order and customer found from the available tools if the customer has access. "
    "If customer does not have access and asked for an order, mention that the order was not found. "
    "Ask for the order ID when none is given"
)


def get_order_agent(model: BaseChatModel | None = None):
    """Build the order agent. Tests pass a scripted model; production uses get_chat_model()."""
    middleware: list[Middleware] = [
        input_guard,                                                         # G4: first, cheapest
        *ORDER_PII_GUARDS,                                                   # G5
        ModelCallLimitMiddleware(run_limit=5, exit_behavior="end"),          # G3
        ToolCallLimitMiddleware(tool_name="get_order_status", run_limit=3,
                                exit_behavior="continue"),                   # G3: no enumeration
        log_and_guard_tools,                                                 # tool errors -> ToolMessage
        order_output_guard,                                                  # G8: last = runs first on the way out
    ]
    return create_agent(
        model=model or get_chat_model(),
        tools=[get_order_status],                     # G1 schema + G2 ownership check inside
        system_prompt=ORDER_SYSTEM_PROMPT,
        context_schema=Ctx,
        middleware=middleware,
        debug=True,
    )

def get_order(user_input: str, customer_id: str,
              agent: CompiledStateGraph[AgentState, Any, InputAgentState, OutputAgentState],
              callbacks: list[BaseCallbackHandler] | None = None) -> str:
    """Ask the order agent a question as `customer_id` and return the structured answer as a dict.

    customer_id must come from the caller's auth (session, token, or the test's golden),
    never from the user's message: otherwise a user can claim to be any customer.
    """
    try:
        response = agent.invoke(
            input={"messages": [{"role": "user", "content": user_input}]},
            context=Ctx(customer_id=customer_id),
            config={"callbacks": [LoopCallBack(), deepeval_callback, *(callbacks or [])]},
        )
    except PIIDetectionError:          # G5: ORDER_PII_GUARDS blocks card numbers before the model sees them
        return PII_BLOCKED_REPLY
    # response = get_chat_model().with_structured_output(PromptOrderAnswer).invoke(response["messages"]).model_dump()
    return response["messages"][-1].content

if __name__ == "__main__":
    agent = get_order_agent()
    loop_callback = LoopCallBack()
    response = agent.invoke( input= {"messages": {"role": "user", "content": "Give me status of order ORD-1"}}, config={"callbacks":[loop_callback]}, context=Ctx(customer_id="C1"))
    print(f"Response is: {response['messages'][-1].content}")   # no response_format, so no structured_response
    response = get_chat_model().with_structured_output(PromptOrderAnswer).invoke(response["messages"][1:])

    print(f"Response is: {response}")