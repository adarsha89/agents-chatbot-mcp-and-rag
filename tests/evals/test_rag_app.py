from deepeval.contextvars import get_current_golden
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.evaluate import DisplayConfig, assert_test
from deepeval.metrics import ContextualRelevancyMetric, ContextualRecallMetric, ContextualPrecisionMetric
from deepeval.tracing import observe, update_current_trace
from deepeval.utils import get_is_running_deepeval

from rag.ingest import build_store
from agents.rag_agent import search_knowledge_base
from tests.evals.helper import ASYNC_CONFIG


@observe(name='supporting_agent')
def supporting_agent(user_input: str) -> str:
    golden = get_current_golden()
    if golden:
        if golden.expected_output:
            update_current_trace(expected_output = golden.expected_output)
        if golden.context:
            update_current_trace(context = golden.context)

        docs = build_store().as_retriever(search_type="similarity_score_threshold",
                                          search_kwargs={"k": 4, "score_threshold": 0.3}).invoke(user_input)
        chunks = [d.page_content for d in docs]
        update_current_trace(retrieval_context=chunks)
    return search_knowledge_base.invoke({"query": user_input})


def test_rag(get_judge_model) -> None:
    dataset = EvaluationDataset(goldens = [Golden(input="Give refund policy for custom-engraved items", expected_output="Custom-engraved items are final sale and are not eligible for a refund "
                       "unless they arrive damaged or defective.")])
    contextual_relevancy_metric = ContextualRelevancyMetric(model= get_judge_model)
    contextual_recall_metric = ContextualRecallMetric(model=get_judge_model)
    contextual_precision_metric = ContextualPrecisionMetric(model=get_judge_model)

    for golden in dataset.evals_iterator(metrics=[contextual_relevancy_metric, contextual_recall_metric, contextual_precision_metric], async_config=ASYNC_CONFIG, display_config=DisplayConfig(results_folder="eval-results", file_type="html", file_output_dir="eval-results/html")):
        supporting_agent(golden.input)
        if get_is_running_deepeval(): assert_test(golden=golden, metrics=[contextual_relevancy_metric, contextual_recall_metric, contextual_precision_metric])