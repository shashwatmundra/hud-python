from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from tests.conftest import Hud

TASKS_PY = r"""
import shutil
import tempfile
from contextlib import AsyncExitStack
from pathlib import Path

from fastmcp import FastMCP

from hud import Environment
from tests.fixtures.asgi import mcp_server
from tests.fixtures.envs.workspace import fix_the_file

counter = FastMCP("counter")
state = {"count": 0}


@counter.tool
def add(amount: int) -> dict[str, int]:
    state["count"] += amount
    return {"count": state["count"]}


ROOT = Path(tempfile.mkdtemp(prefix="hud-oracle-tools-"))
tools = Environment("tools")
tools.workspace(ROOT, guest_path=str(ROOT))
servers = AsyncExitStack()


@tools.initialize
async def serve_counter() -> None:
    tools.add_capability(await servers.enter_async_context(mcp_server(counter, name="counter")))


@tools.shutdown
async def stop_counter() -> None:
    await servers.aclose()
    shutil.rmtree(ROOT, ignore_errors=True)


@tools.template()
async def count_to(target: int):
    state["count"] = 0
    answer = yield f"Call add until the count is {target}, then answer the count."
    yield 1.0 if state["count"] == target and answer == str(target) else 0.0


@tools.template()
async def guess(secret: str):
    answer = yield "Guess the secret."
    yield 1.0 if answer == secret else 0.0


def solved(task, slug, *rows):
    task.slug = slug
    task.validation = list(rows)
    return task


SOLVE_SH = "#!/bin/sh\nprintf 'one\\n%s\\nthree\\n' \"$LINE\" > notes.txt\n"
UNMARKED = {"type": "exact", "value": "not the answer"}

tasks = [
    solved(
        fix_the_file(),
        "ssh",
        {
            "kind": "solution",
            "name": "script",
            "steps": [
                {
                    "kind": "ssh",
                    "root": ".solution",
                    "files": [{"path": "solve.sh", "content": SOLVE_SH, "executable": True}],
                    "command": "./.solution/solve.sh",
                    "env": {"LINE": "${ORACLE_LINE:-2}"},
                }
            ],
        },
    ),
    solved(
        fix_the_file(),
        "failing-step",
        {
            "kind": "solution",
            "name": "broken",
            "steps": [
                {"kind": "ssh", "command": "echo solver-gave-up >&2; exit 3"},
                {"kind": "ssh", "command": "printf 'one\\n2\\nthree\\n' > notes.txt"},
            ],
        },
    ),
    solved(fix_the_file(), "unsolved", UNMARKED),
    solved(
        fix_the_file(),
        "malformed",
        {"kind": "solution", "name": "empty", "steps": [{"kind": "ssh"}]},
    ),
    solved(
        guess(secret="hunter2"),
        "answer",
        UNMARKED,
        {"kind": "solution", "name": "reveal", "answer": "hunter2"},
    ),
    solved(
        guess(secret="hunter2"),
        "ssh-answer",
        {
            "kind": "solution",
            "name": "echo",
            "steps": [{"kind": "ssh", "id": "say", "command": "echo hunter2"}],
            "answer_from": {"step": "say"},
        },
    ),
    solved(
        count_to(target=5),
        "mcp",
        {
            "kind": "solution",
            "name": "add",
            "steps": [
                {"kind": "mcp", "tool": "add", "arguments": {"amount": 2}},
                {"kind": "mcp", "id": "last", "tool": "add", "arguments": {"amount": 3}},
            ],
            "answer_from": {"step": "last", "path": ["count"]},
        },
    ),
]
"""


def oracle(hud: Hud, slug: str) -> dict[str, Any]:
    (hud.cwd / "tasks.py").write_text(TASKS_PY)
    result = hud("eval", "tasks.py", "oracle", "--task-ids", slug, "--yes", "--json")
    (run,) = result.json["runs"]
    assert run["slug"] == slug
    return run


@pytest.mark.parametrize("slug", ["ssh", "answer", "ssh-answer", "mcp"])
def test_the_oracle_scores_a_task_its_solution_solves(hud: Hud, slug: str) -> None:
    run = oracle(hud, slug)

    assert (run["reward"], run["is_error"], run["trace_error"]) == (1.0, False, None)


def test_a_failing_step_fails_the_run_with_its_output_and_runs_no_later_step(hud: Hud) -> None:
    run = oracle(hud, "failing-step")

    assert run["reward"] == 0.0
    assert run["trace_error"].startswith("[agent loop] RuntimeError: solution 'broken' step 1")
    assert "solver-gave-up" in run["trace_error"]


@pytest.mark.parametrize(
    ("slug", "error"),
    [
        pytest.param(
            "unsolved",
            "[provisioning] ValueError: task 'unsolved' has no reference solution",
            id="no-marked-row",
        ),
        pytest.param(
            "malformed",
            "[provisioning] ValueError: task 'malformed' validation row 0 is marked",
            id="a-marked-row-that-does-not-parse",
        ),
    ],
)
def test_a_task_without_a_usable_solution_fails_before_its_environment_starts(
    hud: Hud, slug: str, error: str
) -> None:
    run = oracle(hud, slug)

    assert run["is_error"] is True
    assert run["trace_error"].startswith(error)
