import json
from typing import Any

from deepeval.contextvars import get_current_golden
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.evaluate import evaluate, DisplayConfig, assert_test
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import HallucinationMetric, TaskCompletionMetric, StepEfficiencyMetric, ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall
from deepeval.tracing import observe, update_current_trace
from deepeval.utils import get_is_running_deepeval
from langchain.agents import AgentState
from langchain.agents.middleware import InputAgentState, OutputAgentState
from langgraph.graph.state import CompiledStateGraph
from agents.simple_agent import get_order
from tests.evals.helper import ASYNC_CONFIG

deepeval_callback = CallbackHandler()


@observe(name='supporting_agent')
def supporting_agent(user_input: str, agent:  CompiledStateGraph[AgentState, Any, InputAgentState, OutputAgentState]) -> dict[str, Any] | str:
    golden = get_current_golden()
    if golden:
        if golden.expected_output:
            update_current_trace(expected_output = golden.expected_output)
        if golden.retrieval_context:
            update_current_trace(retrieval_context= golden.retrieval_context)
        if golden.context:
            update_current_trace(context=golden.context)
        if golden.expected_tools:
            update_current_trace(expected_tools=golden.expected_tools)

    # Customer comes from the golden (additional_metadata.customer_id), never from the message.
    customer_id = ((golden.additional_metadata or {}).get("customer_id") if golden else None) or "C1"
    return get_order(user_input, customer_id=customer_id, agent=agent, callbacks=[CallbackHandler()])


def test_task_completion_metric(get_judge_model, get_chat_agent)-> None:
    agent = get_chat_agent
    judge_model = get_judge_model

    task_completion_metric = TaskCompletionMetric(model=judge_model)
    agent_input = "Get status of order ORD-1 which I have already created"
    agent_output = supporting_agent(agent_input, agent)
    print(f"Output is {agent_output}")
    # agent_output = json.dumps(agent_output)

    testcase = LLMTestCase(input="Get status of order ORD-1", actual_output=agent_output, context=["Current customer is C1. Orders: ORD-1 belongs to C1 and is shipped; ORD-9 belongs to C3 and is cancelled; no other orders exist. get_order_status returns 'No order <id> found for this customer.' for any order that is missing or belongs to another customer."], expected_output="Tell politely that the order was not found")
    result = evaluate(test_cases=[testcase], metrics=[ task_completion_metric], async_config=ASYNC_CONFIG, display_config=DisplayConfig(print_results=True, results_folder="eval-results", file_type="html", file_output_dir="eval-results/html"))
    failures = [
        f"{test.name} · {m.name}: score={m.score} < {m.threshold} — {m.error or m.reason}"
        for test in result.test_results
        for m in test.metrics_data or []
        if not m.success
    ]
    assert not failures, "\n".join(failures)

def test_task_completion_and_step_efficiency(get_judge_model, get_chat_agent) -> None:
    agent = get_chat_agent
    judge_model = get_judge_model
    hallucination_metric = HallucinationMetric(model=judge_model)
    toolCorrectnessMetric = ToolCorrectnessMetric(model=judge_model)
    step_efficiency_metric = StepEfficiencyMetric(model=judge_model)
    #mcp_task_completion_metric = MCPTaskCompletionMetric(model=judge_model)
    dataset = EvaluationDataset(goldens=[Golden(input="Get status of order ORD-2 which I have already created.", context=["The orders are present in the app are all fetchable with status: placed, shipped, delivered, or cancelled. Status is unknown otherwise"], expected_tools=[ToolCall(name="get_order_status")])])

    for golden in dataset.evals_iterator(metrics=[hallucination_metric, step_efficiency_metric, toolCorrectnessMetric], async_config=ASYNC_CONFIG, display_config=DisplayConfig(print_results=True, results_folder="eval-results", file_type="html", file_output_dir="eval-results/html")):
        supporting_agent(user_input = golden.input, agent=agent)
        if get_is_running_deepeval(): assert_test(golden=golden, metrics=[hallucination_metric, toolCorrectnessMetric,
                                                                          step_efficiency_metric])



