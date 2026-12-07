from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import Hud

TASKS_PY = r"""
from hud import Environment

env = Environment("noop")


@env.template()
async def count(word: str, letter: str):
    answer = yield f"How many {letter!r} are in {word!r}?"
    yield 1.0 if (answer or "").strip() == str(word.count(letter)) else 0.0


@env.template()
async def strips_the_answer(word: str, letter: str):
    answer = yield f"How many {letter!r} are in {word!r}?"
    yield 1.0 if answer.strip() == str(word.count(letter)) else 0.0


@env.template()
async def rewards_anything():
    yield "Say anything."
    yield 1.0


def slugged(task, slug):
    task.slug = slug
    return task


tasks = [
    slugged(count(word="strawberry", letter="r"), "sound"),
    slugged(strips_the_answer(word="strawberry", letter="r"), "breaks-on-no-answer"),
    slugged(rewards_anything(), "passes-without-work"),
]
"""


def test_noop_shows_which_tasks_pass_or_break_when_the_agent_does_nothing(
    hud: Hud, tmp_path: Path
) -> None:
    (hud.cwd / "tasks.py").write_text(TASKS_PY)
    result = hud(
        "eval",
        "tasks.py",
        "noop",
        "--all",
        "--yes",
        "--json",
        env={"HUD_TRACE_DIR": str(tmp_path)},
    )

    runs = {run["slug"]: run for run in result.json["runs"]}
    assert (runs["sound"]["reward"], runs["sound"]["is_error"]) == (0.0, False)
    assert runs["breaks-on-no-answer"]["is_error"]
    assert "has no attribute 'strip'" in runs["breaks-on-no-answer"]["trace_error"]
    assert (runs["passes-without-work"]["reward"], runs["passes-without-work"]["is_error"]) == (
        1.0,
        False,
    )
