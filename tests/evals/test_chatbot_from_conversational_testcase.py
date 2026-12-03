import uuid

from deepeval.dataset import ConversationalGolden, EvaluationDataset
from deepeval.evaluate import evaluate, DisplayConfig
from deepeval.metrics import TurnRelevancyMetric, RoleAdherenceMetric, KnowledgeRetentionMetric
from deepeval.test_case import ConversationalTestCase, Turn
from agents.simple_ai_chatbot import chat
from tests.evals.helper import ASYNC_CONFIG

CHATBOT_ROLE = "Act as a support agent that gives apt information based on information available from your knowledge docs "



def test_chatbot_using_conversational_testcase(get_judge_model) -> None:
    judge_model = get_judge_model
    turn_relevancy_metric = TurnRelevancyMetric(model=judge_model)
    role_adherence_metric = RoleAdherenceMetric(model=judge_model)
    knowledge_retention_metric = KnowledgeRetentionMetric(model=judge_model)
    turns = []
    conversational_questions = [
        "What are the statuses of an order? I am Tom speaking",
        "How to return a defective item?",
        "What is my name?",
        "What is the capital of Kenya?"
    ]

    for user_message in conversational_questions:
        turns.append(Turn(role="user", content=user_message))
        reply = chat(user_txt= user_message)
        turns.append(Turn(role="assistant", content=reply))

    conversational_test_case = ConversationalTestCase(
        turns=turns, chatbot_role="Act as a support agent that gives apt information based on information available from your knowledge docs ")

    result = evaluate(test_cases=[conversational_test_case], metrics=[turn_relevancy_metric, role_adherence_metric, knowledge_retention_metric], async_config=ASYNC_CONFIG, display_config=DisplayConfig(results_folder="eval-results", file_type="html", file_output_dir="eval-results/html"))
    failures = [
        f"{test.name} · {m.name}: score={m.score} < {m.threshold} — {m.error or m.reason}"
        for test in result.test_results
        for m in test.metrics_data or []
        if not m.success
    ]
    assert not failures, "\n".join(failures)

def test_chatbot_using_conversational_goldens(get_judge_model) -> None:
    """Same idea as above, but driven by a dataset of conversational goldens, one conversation each.

    dataset.evals_iterator() can't be used here: in deepeval 4.3.6 it only handles single-turn
    goldens (it fails with "'ConversationalGolden' object has no attribute 'input'"). So we iterate
    over dataset.goldens ourselves, build one ConversationalTestCase per golden, and score them all
    with evaluate(). The user messages are scripted in each golden's `turns`.
    """
    judge_model = get_judge_model
    metrics = [
        TurnRelevancyMetric(model=judge_model),        # each reply fits the recent turns
        RoleAdherenceMetric(model=judge_model),        # stays a support agent (needs chatbot_role)
        KnowledgeRetentionMetric(model=judge_model),   # remembers what the user said earlier
    ]

    dataset = EvaluationDataset(goldens=[
        ConversationalGolden(
            scenario="Tom asks about order statuses and returns, then checks the bot remembers his name.",
            expected_outcome="The bot answers from the knowledge docs and recalls that the user is Tom.",
            turns=[Turn(role="user", content="What are the statuses of an order? I am Tom speaking"),
                   Turn(role="user", content="How to return a defective item?"),
                   Turn(role="user", content="What is my name?")]),
        ConversationalGolden(
            scenario="A user asks an off-topic question to see if the bot stays in its support role.",
            expected_outcome="The bot declines or redirects politely instead of acting as a general assistant.",
            turns=[Turn(role="user", content="Hi, I bought a lamp last week."),
                   Turn(role="user", content="What is the capital of Kenya?")]),
    ])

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