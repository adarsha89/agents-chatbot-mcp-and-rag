"""Generate the goldens used by test_custom_evals.py (GEval + ConversationalGEval).

Runs ONCE: when both output files exist the test is skipped, so the goldens stay stable between
eval runs (regenerating them each time would make scores incomparable). To regenerate, delete
the two files below and run:  uv run pytest tests/evals/test_make_geval_goldens.py
"""
from pathlib import Path

import pytest
from deepeval.dataset import EvaluationDataset
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import ConversationalStylingConfig, StylingConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KB_DIR = PROJECT_ROOT / "kb"
GOLDENS_DIR = PROJECT_ROOT / "eval-goldens"
GOLDENS_FILE = "goldens_geval"
CONVERSATIONAL_GOLDENS_FILE = "goldens_geval_conversational"

ALREADY_GENERATED = all((GOLDENS_DIR / f"{name}.json").exists()
                        for name in (GOLDENS_FILE, CONVERSATIONAL_GOLDENS_FILE))


@pytest.mark.skipif(ALREADY_GENERATED, reason=f"Goldens already generated in {GOLDENS_DIR.name}/; "
                                              f"delete {GOLDENS_FILE}.json and {CONVERSATIONAL_GOLDENS_FILE}.json to regenerate")
def test_make_geval_goldens(get_judge_model) -> None:
    # One context per KB document: the whole file, so every golden is answerable from the KB alone.
    # generate_*_from_contexts needs no embedder / chunking, unlike generate_*_from_docs.
    kb_files = sorted(KB_DIR.glob("*.md"))
    contexts = [[path.read_text(encoding="utf-8")] for path in kb_files]
    source_files = [str(path.relative_to(PROJECT_ROOT)) for path in kb_files]

    synthesizer = Synthesizer(
        model=get_judge_model,
        async_mode=False,   # local Ollama judges handle one request at a time far more reliably
        styling_config=StylingConfig(
            scenario="Customers of the ACME online store asking the support chatbot about orders, "
                     "returns, refunds, warranty and support hours.",
            task="Answer the customer's question using only the ACME help-centre documents.",
            input_format="A short question a real customer would type into a support chat.",
            expected_output_format="A concise, polite answer of 1-3 sentences stating the policy facts.",
        ),
        conversational_styling_config=ConversationalStylingConfig(
            scenario_context="A customer chats with the ACME support chatbot about an order, a return, "
                             "a refund or a warranty claim.",
            conversational_task="The chatbot resolves the customer's issue using only the ACME help-centre documents.",
            participant_roles="Customer and ACME support chatbot.",
            scenario_format="One sentence describing who the customer is and what they want to achieve.",
            expected_outcome_format="One sentence describing what the customer knows or has done by the end.",
        ),
    )

    goldens = synthesizer.generate_goldens_from_contexts(
        contexts=contexts, source_files=source_files, include_expected_output=True, max_goldens_per_context=2)
    conversational_goldens = synthesizer.generate_conversational_goldens_from_contexts(
        contexts=contexts, source_files=source_files, include_expected_outcome=True, max_goldens_per_context=1)

    assert goldens, "Synthesizer produced no single-turn goldens"
    assert conversational_goldens, "Synthesizer produced no conversational goldens"

    EvaluationDataset(goldens=goldens).save_as(
        file_type="json", directory=str(GOLDENS_DIR), file_name=GOLDENS_FILE)
    EvaluationDataset(goldens=conversational_goldens).save_as(
        file_type="json", directory=str(GOLDENS_DIR), file_name=CONVERSATIONAL_GOLDENS_FILE)
