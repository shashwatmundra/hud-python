import base64
import posixpath
import shlex
from contextlib import AsyncExitStack
from typing import Any, Literal

from hud.agents.base import Agent
from hud.agents.cli import WINDOWS_SHELLS
from hud.agents.types import OracleConfig, ToolStep
from hud.capabilities import Capability, MCPClient, SSHClient
from hud.eval.run import Run
from hud.eval.solution import SOLUTION_ROOT, Solution, SolutionFile, SSHStep
from hud.types import TextContent, ToolCall, ToolResult
from hud.utils.env_templates import resolve_env_templates
from hud.utils.time import now_iso

OUTPUT_TAIL_CHARS = 2000


class OracleAgent(Agent[OracleConfig]):
    """Runs a task's reference solution through its capabilities and submits its answer."""

    config_cls = OracleConfig

    async def __call__(
        self,
        run: Run,
        solution: Solution,
        shells: list[Capability[SSHClient]],
        tools: list[Capability[MCPClient]],
    ) -> None:
        shell = _one(solution, "ssh", shells)
        server = _one(solution, "mcp", tools)
        if shell is not None and shell.params.get("shell", "bash") in WINDOWS_SHELLS:
            raise ValueError(
                f"the solution's ssh steps run in a POSIX shell; capability {shell.name!r} "
                "is a Windows shell"
            )
        async with AsyncExitStack() as stack:
            ssh = None if shell is None else await stack.enter_async_context(SSHClient.open(shell))
            mcp = (
                None if server is None else await stack.enter_async_context(MCPClient.open(server))
            )
            for index, step in enumerate(solution.steps, start=1):
                started_at = now_iso()
                if isinstance(step, SSHStep):
                    assert ssh is not None
                    result = await _run_ssh(ssh, step)
                    call = ToolCall(
                        name="ssh",
                        arguments={
                            "command": step.command,
                            "env": step.env,
                            "files": [file.path for file in step.files],
                        },
                    )
                    capability = ssh.capability.name
                else:
                    assert mcp is not None
                    result = await mcp.call_tool(step.tool, step.arguments)
                    call = ToolCall(name=step.tool, arguments=step.arguments)
                    capability = mcp.capability.name
                run.record(ToolStep(call=call, result=result, started_at=started_at))
                if result.isError:
                    raise RuntimeError(
                        f"solution step {index} ({step.kind} on {capability!r}) failed: "
                        f"{_text(result)[-OUTPUT_TAIL_CHARS:]}"
                    )
        run.trace.content = solution.answer


def _one(
    solution: Solution, protocol: Literal["ssh", "mcp"], published: list[Capability[Any]]
) -> Capability[Any] | None:
    if not any(step.kind == protocol for step in solution.steps):
        return None
    if len(published) != 1:
        names = ", ".join(capability.name for capability in published) or "none"
        raise ValueError(
            f"the solution's {protocol} steps need exactly one {protocol} capability; "
            f"the environment publishes {names}"
        )
    return published[0]


async def _run_ssh(ssh: SSHClient, step: SSHStep) -> ToolResult:
    if step.files:
        await _stage(ssh, step.files)
    if step.command is None:
        staged = f"staged {len(step.files)} file(s) under {SOLUTION_ROOT}"
        return ToolResult(content=[TextContent(type="text", text=staged)])
    exports = "".join(
        f"export {key}={shlex.quote(value)}\n"
        for key, value in resolve_env_templates(step.env).items()
    )
    result = await ssh.run(exports + step.command, check=False, encoding=None)
    stdout, stderr = _decode(result.stdout), _decode(result.stderr)
    return ToolResult(
        content=[TextContent(type="text", text=stdout + stderr)],
        structuredContent={"exit_code": result.returncode, "stdout": stdout, "stderr": stderr},
        isError=result.returncode != 0,
    )


async def _stage(ssh: SSHClient, files: list[SolutionFile]) -> None:
    created = await ssh.run(f"mkdir -p {shlex.quote(SOLUTION_ROOT)}", check=False, encoding=None)
    if created.returncode != 0:
        raise RuntimeError(
            f"the agent user cannot create {SOLUTION_ROOT!r} to stage solution files; the "
            f"environment must let it: {_decode(created.stderr).strip()}"
        )
    for file in files:
        path = posixpath.join(SOLUTION_ROOT, file.path)
        target = shlex.quote(path)
        command = f"mkdir -p {shlex.quote(posixpath.dirname(path))} && base64 -d > {target}"
        if file.executable:
            command += f" && chmod +x {target}"
        staged = await ssh.run(
            command, input=base64.b64encode(file.data).decode("ascii"), check=False
        )
        if staged.returncode != 0:
            raise RuntimeError(
                f"staging solution file {file.path!r} under {SOLUTION_ROOT!r} failed: "
                f"{_decode(staged.stderr).strip()}"
            )


def _text(result: ToolResult) -> str:
    return "".join(block.text for block in result.content if isinstance(block, TextContent))


def _decode(value: bytes | str | None) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value or ""
