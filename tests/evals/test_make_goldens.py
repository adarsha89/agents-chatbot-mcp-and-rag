import pytest
from deepeval.dataset import EvaluationDataset
from deepeval.synthesizer.config import ContextConstructionConfig
from deepeval.synthesizer.synthesizer import Synthesizer

@pytest.mark.skip
def test_make_goldens(get_judge_model, get_critic_model, get_embedder)-> None:
    model_provider = get_judge_model.__class__.__name__
    print(f"Model name is: {model_provider}")
    synthesizer = Synthesizer(model= get_judge_model)
    context_construction_config = ContextConstructionConfig(embedder=get_embedder, critic_model=get_critic_model)
    goldens_from_contexts = synthesizer.generate_goldens_from_contexts(contexts = [["The existing orders in the system are: " + '{"ORD-1": {"customer": "C1", "status": "shipped"}, "ORD-9": {"customer": "C3", "status": "cancelled"}}']], include_expected_output=True, max_goldens_per_context=4)
    goldens = synthesizer.generate_goldens_from_docs(document_paths=["kb/orders.md", "kb/policy.md", "kb/returns.md", "kb/warranty-and-support.md"], include_expected_output=True, max_goldens_per_context=1, context_construction_config=context_construction_config )
    goldens_conversational = synthesizer.generate_conversational_goldens_from_docs(document_paths=["kb/orders.md", "kb/policy.md", "kb/returns.md", "kb/warranty-and-support.md"], include_expected_outcome=True, max_goldens_per_context=1, context_construction_config=context_construction_config )


    for golden in goldens:
        print(f"Golden is : {golden.__repr__()}")

    for golden_conversational in goldens_conversational:
        print(f"Golden is : {golden_conversational.__repr__()}")

    for golden_from_contexts in goldens_from_contexts:
        print(f"Golden is : {golden_from_contexts.__repr__()}")

    EvaluationDataset(goldens = goldens).save_as(file_type="json", directory="eval-goldens", file_name="goldens")
    EvaluationDataset(goldens=goldens_conversational).save_as(file_type="json", directory="eval-goldens", file_name="goldens_conversational")
    EvaluationDataset(goldens=goldens_from_contexts).save_as(file_type="json", directory="eval-goldens",
                                                              file_name="goldens_from_contexts")