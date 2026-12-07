from __future__ import annotations

from typing import TYPE_CHECKING

from hud.agents.base import Agent
from hud.agents.types import NoopConfig

if TYPE_CHECKING:
    from hud.eval.run import Run


class NoopAgent(Agent[NoopConfig]):
    """Takes no action and gives no answer, so the task grades its untouched state."""

    config_cls = NoopConfig

    async def __call__(self, run: Run) -> None:
        return
