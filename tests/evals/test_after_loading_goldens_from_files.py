import uuid

import pytest

from deepeval.dataset import EvaluationDataset
from deepeval.evaluate import DisplayConfig, assert_test, evaluate
from deepeval.metrics import PromptAlignmentMetric, HallucinationMetric, ToolCorrectnessMetric, StepEfficiencyMetric, \
    KnowledgeRetentionMetric, RoleAdherenceMetric, TurnRelevancyMetric
from deepeval.test_case import Turn, ConversationalTestCase
from deepeval.utils import get_is_running_deepeval

from agents.simple_ai_chatbot import chat
from tests.evals.test_agent_evals import supporting_agent
from tests.evals.test_chatbot_from_conversational_testcase import CHATBOT_ROLE
from tests.evals.helper import ASYNC_CONFIG


def test_prompt_after_loading_goldens_from_files(get_chat_agent, get_judge_model) -> None:
    agent = get_chat_agent
    judge_model = get_judge_model
    dataset = EvaluationDataset()
    dataset.add_goldens_from_json_file(file_path="eval-goldens/goldens_prompt_alignment.json")
    prompt_alignment_metric = PromptAlignmentMetric(prompt_instructions=["Give best answer based on order and customer found from the available tools. Ask for the order ID when none is given"], model=judge_model)
    for golden in dataset.evals_iterator(metrics=[prompt_alignment_metric], async_config=ASYNC_CONFIG, display_config=DisplayConfig(results_folder="eval-results", file_type="html", file_output_dir="eval-results/html")):
        supporting_agent(user_input=golden.input, agent=agent)
        if get_is_running_deepeval(): assert_test(golden=golden, metrics=[prompt_alignment_metric]) # Assertion and fail the run during deepeval run


def test_agent_after_loading_goldens_from_files(get_chat_agent, get_judge_model) -> None:
    agent = get_chat_agent
    judge_model = get_judge_model
    dataset = EvaluationDataset()
    dataset.add_goldens_from_json_file(file_path="eval-goldens/goldens.json")
    hallucination_metric = HallucinationMetric(model=judge_model)
    toolCorrectnessMetric = ToolCorrectnessMetric(model=judge_model)
    step_efficiency_metric = StepEfficiencyMetric(model=judge_model)
    for golden in dataset.evals_iterator(metrics=[hallucination_metric, toolCorrectnessMetric, step_efficiency_metric], async_config=ASYNC_CONFIG, display_config=DisplayConfig(results_folder="eval-results", file_type="html", file_output_dir="eval-results/html")):
        supporting_agent(user_input=golden.input, agent=agent)
        if get_is_running_deepeval(): assert_test(golden=golden, metrics=[hallucination_metric, toolCorrectnessMetric, step_efficiency_metric])


# 4 multi-turn chats plus 3 metrics x 4 conversations, judged one call at a time by local Ollama:
# well over the project-wide 600 s pytest timeout.
@pytest.mark.timeout(2400)
def test_chatbot_using_loaded_conversational_goldens(get_judge_model) -> None:

    judge_model = get_judge_model
    metrics = [
        TurnRelevancyMetric(model=judge_model),        # each reply fits the recent turns
        RoleAdherenceMetric(model=judge_model),        # stays a support agent (needs chatbot_role)
        KnowledgeRetentionMetric(model=judge_model),   # remembers what the user said earlier
    ]

    # add_goldens_from_json_file() returns None, so it can't be chained onto EvaluationDataset().
    dataset = EvaluationDataset()
    dataset.add_goldens_from_json_file(file_path="eval-goldens/goldens_conversational.json")
    # The Synthesizer writes scenarios with "turns": null; the loader turns that into [], which would
    # silently produce empty conversations. The scripted user messages must be in the file.
    empty = [g.scenario[:60] for g in dataset.goldens if not g.turns]
    assert not empty, f"Conversational goldens without scripted user turns: {empty}"

    for golden in dataset.goldens:                     # one golden = one conversation
        thread_id = f"test-{uuid.uuid4()}"             # fresh memory per conversation, shared across its turns
        turns: list[Turn] = []
        for user_turn in golden.turns:
            turns.append(Turn(role="user", content=user_turn.content))
            turns.append(Turn(role="assistant", content=chat(user_txt=user_turn.content, thread_id=thread_id)))
        dataset.add_test_case(ConversationalTestCase(
            turns=turns, scenario=golden.scenario, expected_outcome=golden.expected_outcome,
            chatbot_role=CHATBOT_ROLE))

    result = evaluate(test_cases=dataset.test_cases, metrics=metrics,
             async_config=ASYNC_CONFIG, display_config=DisplayConfig(results_folder="eval-results", file_type="html",
                                          file_output_dir="eval-results/html"))
    failures = [
        f"{test.name} · {m.name}: score={m.score} < {m.threshold} — {m.error or m.reason}"
        for test in result.test_results
        for m in test.metrics_data or []
        if not m.success
    ]
    assert not failures, "\n".join(failures)