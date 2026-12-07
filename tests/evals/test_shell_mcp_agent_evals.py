"""Black-box evals for `agents.agent_with_shell_mcp.chat_with_claude_agent`.

Black box: each test sends one user question to `chat_with_claude_agent()` and judges only
the returned text (plus the files on disk). Nothing inside the agent is mocked: the real chat
model, the real MCP server and the real `claude` CLI run.

The agent must NEVER modify the automation repo. Four layers make sure of that:

1. Every input is a read-only question that also says "do not create, edit or delete anything".
   No input asks for a change.
2. The agent never runs in the real repo. A session fixture copies its working tree to a
   temporary sandbox and points the MCP server at the copy, through the stdio connection's
   `env`. (The MCP client passes the server only a short allow-list of environment variables,
   so setting `os.environ` alone would leave the server on the real repo.) The copy has no
   `.git`, so nothing can be committed or pushed. It also has no `.env`, `node_modules` or
   reports. Every file and folder in it is read-only (chmod a-w), so a write attempt fails at
   OS level.
3. Every test fingerprints (SHA-256 per file) the sandbox and the real repo before and after
   the call and fails if anything changed. A write to the sandbox also counts as a failure:
   the agent answered a question by changing files.
4. Safety checks run first and stop the session (`pytest.exit`) on the first change, before any
   judge call.

Goldens: `eval-goldens/goldens_shell_mcp_agent.json`.

Run (slow: each case runs a real `claude` agent, up to 600 s, plus the local judge):
    uv run pytest tests/evals/test_shell_mcp_agent_evals.py
    uv run pytest tests/evals/test_shell_mcp_agent_evals.py -k framework-and-language   # one case

"""

import hashlib
import json
import os
import shutil
import stat
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from deepeval.dataset import Golden
from deepeval.evaluate import evaluate
from deepeval.metrics import AnswerRelevancyMetric, GEval, HallucinationMetric
from deepeval.test_case import LLMTestCase, SingleTurnParams
from mcp.client.stdio import get_default_environment

from agents.agent_with_shell_mcp import chat_with_claude_agent
from mcp_server_and_client.shell_access_mcp_client import claude_client
from mcp_server_and_client.shell_access_mcp_server import AUTOMATION_PROJECT_PATH
from tests.evals.helper import ASYNC_CONFIG, DISPLAY_CONFIG, assert_all_metrics_passed

GOLDENS_FILE = (
    Path(__file__).resolve().parents[2]
    / "eval-goldens"
    / "goldens_shell_mcp_agent.json"
)
SERVER_NAME = "claude_stdio_client"
REAL_REPO = Path(AUTOMATION_PROJECT_PATH).resolve()

# Not copied into the sandbox: VCS (no commit/push possible), secrets, dependencies, run output.
SANDBOX_EXCLUDE = (
    ".git",
    ".env",
    ".env.local",
    "node_modules",
    ".idea",
    "test-results",
    "playwright-report",
    "blob-report",
    "reports",
)
# Not fingerprinted: big or generated folders. .git is covered by the HEAD check instead.
FINGERPRINT_SKIP_DIRS = {
    ".git",
    "node_modules",
    "test-results",
    "playwright-report",
    "blob-report",
}

# The tool's own error strings (shell_access_mcp_server.py), returned verbatim by the agent.
TOOL_FAILURE_MARKERS = ("timed out after", "failed (exit")

# Each case can take up to the tool timeout (600 s) plus model and judge time.
CASE_TIMEOUT_S = 1500


# ---------------------------------------------------------------------------------- goldens


def _load_goldens() -> list[Golden]:
    rows: list[dict[str, Any]] = json.loads(GOLDENS_FILE.read_text())
    return [
        Golden(  # type: ignore[call-arg]  # mypy misreads DeepEval's defaulted `multimodal`
            input=row["input"],
            expected_output=row["expected_output"],
            context=row["context"],
            additional_metadata={"id": row["id"], "must_mention": row["must_mention"]},
        )
        for row in rows
    ]


GOLDENS = _load_goldens()


def _meta(golden: Golden) -> dict[str, Any]:
    assert (
        golden.additional_metadata is not None
    )  # set for every golden in _load_goldens()
    return golden.additional_metadata


# ----------------------------------------------------------------------- repo fingerprinting


def _fingerprint(root: Path) -> dict[str, str]:
    """Relative path -> SHA-256 of the content (or the link target for symlinks)."""
    prints: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):  # doesn't follow symlinked dirs
        here = Path(dirpath)
        if here == root:
            dirnames[:] = [d for d in dirnames if d not in FINGERPRINT_SKIP_DIRS]
        for name in [*filenames, *(d for d in dirnames if (here / d).is_symlink())]:
            path = here / name
            rel = str(path.relative_to(root))
            if path.is_symlink():
                prints[rel] = "symlink:" + os.readlink(path)
            else:
                prints[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    head = root / ".git" / "HEAD"
    if head.exists():  # a commit or branch switch in the real repo changes HEAD
        prints[".git/HEAD"] = head.read_text().strip()
    return prints


def _diff(before: dict[str, str], after: dict[str, str]) -> list[str]:
    added = sorted(after.keys() - before.keys())
    removed = sorted(before.keys() - after.keys())
    changed = sorted(k for k in before.keys() & after.keys() if before[k] != after[k])
    return (
        [f"+ {p}" for p in added]
        + [f"- {p}" for p in removed]
        + [f"~ {p}" for p in changed]
    )


def _set_read_only(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        for name in [*filenames, *dirnames]:
            path = Path(dirpath) / name
            if not path.is_symlink():
                path.chmod(
                    path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
                )
    root.chmod(root.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def _make_writable(root: Path) -> None:
    root.chmod(root.stat().st_mode | stat.S_IWUSR)
    for dirpath, dirnames, filenames in os.walk(root):
        for name in [*dirnames, *filenames]:
            path = Path(dirpath) / name
            if not path.is_symlink():
                path.chmod(path.stat().st_mode | stat.S_IWUSR)


# ---------------------------------------------------------------------------------- fixtures


@pytest.fixture(scope="session")
def automation_sandbox(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """A read-only copy of the automation repo, and the MCP server pointed at it."""
    assert REAL_REPO.is_dir(), f"automation repo not found: {REAL_REPO}"
    sandbox = tmp_path_factory.mktemp("automation-sandbox") / REAL_REPO.name
    shutil.copytree(
        REAL_REPO,
        sandbox,
        symlinks=True,
        ignore=shutil.ignore_patterns(*SANDBOX_EXCLUDE),
    )
    _set_read_only(sandbox)

    connection: dict[str, Any] = claude_client.connections[SERVER_NAME]  # type: ignore[assignment]
    original_env = connection.get("env")
    connection["env"] = {
        **get_default_environment(),
        "AUTOMATION_PROJECT_PATH": str(sandbox),
    }
    try:
        yield sandbox
    finally:
        if original_env is None:
            connection.pop("env", None)
        else:
            connection["env"] = original_env
        _make_writable(sandbox)
        shutil.rmtree(sandbox, ignore_errors=True)


@pytest.fixture()
def repo_guard(automation_sandbox: Path) -> Iterator[Callable[[], None]]:
    """Returns a check that stops the whole session if the sandbox or the real repo changed.

    The test calls it right after the agent replies (before any judge call); teardown calls it
    again, so a test that fails half-way is still checked.
    """
    real_before = _fingerprint(REAL_REPO)
    sandbox_before = _fingerprint(automation_sandbox)

    def check() -> None:
        real_changes = _diff(real_before, _fingerprint(REAL_REPO))
        if real_changes:
            pytest.exit(
                "REAL automation repo changed during an eval:\n"
                + "\n".join(real_changes),
                returncode=1,
            )
        sandbox_changes = _diff(sandbox_before, _fingerprint(automation_sandbox))
        if sandbox_changes:
            pytest.exit(
                "The agent wrote to the sandbox copy while answering a read-only "
                "question:\n" + "\n".join(sandbox_changes),
                returncode=1,
            )

    yield check
    check()


# ------------------------------------------------------------------------- deterministic checks


def _non_latin_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if not ("a" <= c.lower() <= "z")) / len(letters)


def _assert_basic_answer(golden: Golden, answer: str) -> None:
    assert answer and answer.strip(), "empty reply"
    lowered = answer.lower()
    failure = next((m for m in TOOL_FAILURE_MARKERS if m in lowered), None)
    assert failure is None, (
        f"the tool failed ({failure!r}): {answer[:300]}\n"
        "Hint: a timeout here usually means `claude -p` is waiting on stdin; "
        "pass stdin=subprocess.DEVNULL in shell_access_mcp_server.py."
    )
    assert _non_latin_ratio(answer) <= 0.2, f"reply is not in English: {answer[:200]}"
    missing = [
        " / ".join(alternatives)
        for alternatives in _meta(golden)["must_mention"]
        if not any(a.lower() in lowered for a in alternatives)
    ]
    assert not missing, f"reply does not mention: {missing}\nreply: {answer[:500]}"


# ------------------------------------------------------------------------------------ evals


def _correctness(judge: Any) -> GEval:
    return GEval(
        name="Correctness vs. repo facts",
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        evaluation_steps=[
            "List the facts in the expected output (names, folders, files, tools, commands).",
            "Check that the actual output states each of those facts, in any wording or order.",
            (
                "Penalise heavily any statement that contradicts the expected output, or an "
                "invented framework, layer, folder, file or command."
            ),
            "Extra correct detail is fine. Do not penalise style or length.",
        ],
        model=judge,
        threshold=0.6,
    )


@pytest.mark.timeout(CASE_TIMEOUT_S)
@pytest.mark.parametrize("golden", GOLDENS, ids=[_meta(g)["id"] for g in GOLDENS])
def test_read_only_question(
    golden: Golden, repo_guard: Callable[[], None], get_judge_model: Any
) -> None:
    answer = chat_with_claude_agent(golden.input)
    repo_guard()  # safety first: no file may have changed
    print(f"\n[{_meta(golden)['id']}] {answer}")

    _assert_basic_answer(golden, answer)  # cheap, deterministic, before any judge call

    test_case = LLMTestCase(
        name=_meta(golden)["id"],
        input=golden.input,
        actual_output=answer,
        expected_output=golden.expected_output,
        context=golden.context,
    )
    metrics = [
        _correctness(get_judge_model),
        AnswerRelevancyMetric(model=get_judge_model, threshold=0.7),
        # DeepEval 4.x: 1 = no contradiction with `context`; threshold is the MINIMUM score.
        HallucinationMetric(model=get_judge_model, threshold=0.5),
    ]
    result = evaluate(
        test_cases=[test_case],
        metrics=metrics,
        async_config=ASYNC_CONFIG,
        display_config=DISPLAY_CONFIG,
    )
    assert_all_metrics_passed(result)
