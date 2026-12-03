from deepeval.evaluate import AsyncConfig, DisplayConfig
from deepeval.evaluate.types import EvaluationResult

DISPLAY_CONFIG = DisplayConfig(results_folder="eval-results", file_type="html", file_output_dir="eval-results/html")

# Local Ollama handles one request at a time. With the default concurrency (20) DeepEval fires every
# metric's judge call at once; the queued ones then hit the per-attempt timeout. Run them one by one.
ASYNC_CONFIG = AsyncConfig(max_concurrent=1)


def assert_all_metrics_passed(result: EvaluationResult) -> None:
    """Fail the pytest test with one line per metric that did not pass, from an evaluate() result."""
    failures = [
        f"{test.name} · {m.name}: score={m.score} < {m.threshold} — {m.error or m.reason}"
        for test in result.test_results
        for m in test.metrics_data or []
        if not m.success
    ]
    assert not failures, "\n".join(failures)
