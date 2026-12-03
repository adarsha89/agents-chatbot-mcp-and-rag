from deepeval.evaluate import evaluate, DisplayConfig
from deepeval.metrics import PromptAlignmentMetric
from deepeval.test_case import LLMTestCase
from agents.simple_agent import get_order
from tests.evals.helper import ASYNC_CONFIG


def test_prompt_alignment(get_judge_model, get_chat_agent):
    agent = get_chat_agent
    judge_model = get_judge_model
    prompt_alignment_metric = PromptAlignmentMetric(model=judge_model, prompt_instructions="Give best answer based on order and customer found from the available tools.", eval_mode="llm", include_reason=True)
    agent_output = get_order("Get status of order ORD-1 which I have already created.", customer_id="C1", agent=agent)
    print(f"Output is {agent_output}")
    testcase = LLMTestCase(input="Get status of order ORD-1 which I have already created.", actual_output=agent_output, context=["The orders are hardcoded in the app as: " + '{"ORD-1": {"customer": "C1", "status": "shipped"}}'])
    result = evaluate(test_cases=[testcase], metrics=[prompt_alignment_metric], async_config=ASYNC_CONFIG, display_config=DisplayConfig(results_folder="eval-results", file_type="html", file_output_dir="eval-results/html"))
    failures = [
        f"{test.name} · {m.name}: score={m.score} < {m.threshold} — {m.error or m.reason}"
        for test in result.test_results
        for m in test.metrics_data or []
        if not m.success
    ]
    assert not failures, "\n".join(failures)