"""
shell_access_mcp_server.py
====================
A mcp that delegates work to one of the Claude Code agents defined in a
Automation repo (a separate project), by shelling out to the
`claude` CLI with that repo as the working directory.
"""

import json
import os
import subprocess
from dataclasses import dataclass, field
from typing import Any

from mcp.server import FastMCP

mcp = FastMCP(name='MCP for shell access to claude agents', log_level="DEBUG")

AUTOMATION_PROJECT_PATH = os.getenv("AUTOMATION_PROJECT_PATH", "/Users/adarshashetty/GitHub/playwright-test-automation")
DEFAULT_AGENT = 'automation-orchestrator-agent'
MAX_TURNS = 10
TIMEOUT_S = 600


@dataclass
class ClaudeRun:
    """What one `claude -p --output-format stream-json` run did, parsed from its stdout."""

    final_text: str = ""
    # One entry per tool_use block: {"id", "name", "input", "parent_tool_use_id"}.
    # parent_tool_use_id is None for the main agent and set for calls made inside a subagent.
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    subtype: str | None = None  # "success", "error_max_turns", ... (None if no result event)
    is_error: bool = False  # can be True even when subtype == "success"
    num_turns: int | None = None
    total_cost_usd: float | None = None
    returncode: int | None = None
    stderr: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and self.subtype == "success" and not self.is_error


def parse_stream_json(stdout: str) -> ClaudeRun:
    """Parse the NDJSON event stream of `claude -p --output-format stream-json --verbose`."""
    run = ClaudeRun()
    last_assistant_text = ""
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue  # ignore any non-JSON noise
        kind = event.get("type")
        if kind == "assistant":
            texts = []
            for block in event.get("message", {}).get("content", []):
                if block.get("type") == "tool_use":
                    run.tool_calls.append({
                        "id": block.get("id"),
                        "name": block.get("name"),
                        "input": block.get("input") or {},
                        "parent_tool_use_id": event.get("parent_tool_use_id"),
                    })
                elif block.get("type") == "text" and event.get("parent_tool_use_id") is None:
                    texts.append(block.get("text", ""))
            if texts:
                last_assistant_text = "\n".join(texts)
        elif kind == "result":
            run.final_text = event.get("result") or ""
            run.subtype = event.get("subtype")
            run.is_error = bool(event.get("is_error"))
            run.num_turns = event.get("num_turns")
            run.total_cost_usd = event.get("total_cost_usd")
    if not run.final_text:  # e.g. error_max_turns has no `result` text
        run.final_text = last_assistant_text
    return run


def run_claude_agent(prompt: str, agent: str = DEFAULT_AGENT) -> ClaudeRun:
    """Run a Claude Code agent in the automation repo and return the parsed run.

    Raises subprocess.TimeoutExpired after TIMEOUT_S seconds.
    """
    result = subprocess.run(
        args=[
            "claude", "--agent", agent, "-p", prompt,
            "--output-format", "stream-json", "--verbose",  # stream-json needs --verbose with -p
            f"--max-turns={MAX_TURNS}",
        ],
        cwd=AUTOMATION_PROJECT_PATH,
        stdin=subprocess.DEVNULL,  # otherwise `claude -p` can wait on stdin
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
        check=False,  # a non-zero exit is reported through ClaudeRun.ok, not an exception
    )
    run = parse_stream_json(result.stdout)
    run.returncode = result.returncode
    run.stderr = result.stderr.strip()
    return run


@mcp.tool()
def run_claude_agent_command(
        prompt: str,
        agent: str = DEFAULT_AGENT

) -> str:
    """Delegate a task to a Claude Code agent in the automation project repo.

        Runs `claude --agent <agent> -p "<prompt>"` with that repo as the
        working directory and returns the agent's final response. Use the
        default agent ("automation-orchestrator") for framework/automation
        changes end-to-end, or name a specific pipeline agent (e.g.
        "code-review-agent", "planning-agent") to invoke just that stage.
    """
    try:
        run = run_claude_agent(prompt, agent)
    except subprocess.TimeoutExpired:
        return f"Agent '{agent}' timed out after {TIMEOUT_S}s."
    if not run.ok:
        detail = run.stderr or run.final_text
        return f"Agent '{agent}' failed (exit {run.returncode}, {run.subtype}): {detail}"

    return run.final_text


if __name__ == "__main__":
    mcp.run()