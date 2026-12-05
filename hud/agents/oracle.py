import base64
import binascii
import json
import posixpath
import shlex
from contextlib import AsyncExitStack
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, TypeVar, cast

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from hud.agents.base import Agent
from hud.agents.cli import WINDOWS_SHELLS
from hud.agents.types import OracleConfig, ShellVariableName, ToolStep
from hud.capabilities import Capability, MCPClient, SSHClient
from hud.capabilities.base import CapabilityClient
from hud.eval.run import Run
from hud.types import TextContent, ToolCall, ToolResult
from hud.utils.env_templates import resolve_env_templates
from hud.utils.time import now_iso

if TYPE_CHECKING:
    from hud.eval.task import Task

SOLUTION_KIND = "solution"
MAX_SOLUTION_BYTES = 1024 * 1024
OUTPUT_TAIL_CHARS = 2000

ClientT = TypeVar("ClientT", bound=CapabilityClient)


class SolutionFile(BaseModel):
    """A file an ``SSHStep`` stages under its ``root``; ``path`` is relative to it."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    content: str
    encoding: Literal["utf-8", "base64"] = "utf-8"
    executable: bool = False

    @model_validator(mode="after")
    def _check(self) -> Self:
        path = PurePosixPath(self.path)
        if path.is_absolute() or ".." in path.parts or "\\" in self.path:
            raise ValueError(f"solution file path {self.path!r} must be relative to its root")
        if self.encoding == "base64":
            try:
                base64.b64decode(self.content, validate=True)
            except binascii.Error as exc:
                raise ValueError(f"solution file {self.path!r} is not valid base64") from exc
        return self

    @property
    def data(self) -> bytes:
        if self.encoding == "base64":
            return base64.b64decode(self.content)
        return self.content.encode("utf-8")


class SSHStep(BaseModel):
    """Stage ``files`` under ``root``, then run ``command`` with ``env`` as the agent's shell."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["ssh"] = "ssh"
    id: str | None = Field(default=None, min_length=1)
    capability: str | None = Field(default=None, min_length=1)
    files: list[SolutionFile] = Field(default_factory=list[SolutionFile])
    root: str = Field(default="/solution", min_length=1)
    command: str | None = Field(default=None, min_length=1)
    env: dict[ShellVariableName, str] = Field(default_factory=dict[str, str])

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.command is None and not self.files:
            raise ValueError("an ssh step needs a command or files to stage")
        if self.command is None and self.env:
            raise ValueError("an ssh step's env needs a command to run with it")
        root = PurePosixPath(self.root)
        if root in (PurePosixPath("/"), PurePosixPath(".")) or ".." in root.parts:
            raise ValueError(f"ssh step root {self.root!r} must name its own directory")
        paths = [PurePosixPath(file.path) for file in self.files]
        if len(set(paths)) != len(paths):
            raise ValueError("an ssh step lists a file path twice")
        return self


class MCPStep(BaseModel):
    """Call the MCP tool ``tool`` with ``arguments``."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["mcp"] = "mcp"
    id: str | None = Field(default=None, min_length=1)
    capability: str | None = Field(default=None, min_length=1)
    tool: str = Field(min_length=1)
    arguments: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])


SolutionStep = Annotated[SSHStep | MCPStep, Field(discriminator="kind")]


class AnswerFrom(BaseModel):
    """The answer read from step ``step``: ssh stdout, or MCP text or ``structuredContent``."""

    model_config = ConfigDict(extra="forbid")

    step: str = Field(min_length=1)
    path: list[str | int] | None = Field(default=None, min_length=1)


class Solution(BaseModel):
    """A task's reference solution, stored as a ``validation`` row marked ``"kind": "solution"``."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["solution"] = SOLUTION_KIND
    name: str = Field(min_length=1)
    steps: list[SolutionStep] = Field(default_factory=list[SolutionStep])
    answer: JsonValue = None
    answer_from: AnswerFrom | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.answer is not None and self.answer_from is not None:
            raise ValueError(f"solution {self.name!r} sets both answer and answer_from")
        if not self.steps and self.answer is None and self.answer_from is None:
            raise ValueError(f"solution {self.name!r} has neither steps nor an answer")
        ids = [step.id for step in self.steps if step.id is not None]
        if len(set(ids)) != len(ids):
            raise ValueError(f"solution {self.name!r} gives two steps the same id")
        if self.answer_from is not None:
            source = next((step for step in self.steps if step.id == self.answer_from.step), None)
            if source is None:
                raise ValueError(
                    f"solution {self.name!r} reads its answer from step "
                    f"{self.answer_from.step!r}, but no step has that id"
                )
            if isinstance(source, SSHStep) and source.command is None:
                raise ValueError(
                    f"solution {self.name!r} reads its answer from ssh step {source.id!r}, "
                    "which runs no command"
                )
            if isinstance(source, SSHStep) and self.answer_from.path is not None:
                raise ValueError(
                    f"solution {self.name!r} gives a path into ssh step {source.id!r}; "
                    "a path reads an MCP result's structuredContent, an ssh answer is its stdout"
                )
        size = sum(
            len(file.data)
            for step in self.steps
            if isinstance(step, SSHStep)
            for file in step.files
        )
        if size > MAX_SOLUTION_BYTES:
            raise ValueError(
                f"solution {self.name!r} files total {size} bytes, over the "
                f"{MAX_SOLUTION_BYTES}-byte limit for a solution carried in its task"
            )
        return self


def task_solution(task: str, validation: list[dict[str, Any]] | None, name: str | None) -> Solution:
    """The solution named ``name`` among a task's solution rows, else its first."""
    solutions: list[Solution] = []
    for index, row in enumerate(validation or []):
        if row.get("kind") != SOLUTION_KIND:
            continue
        try:
            solutions.append(Solution.model_validate(row))
        except ValidationError as exc:
            raise ValueError(
                f'task {task!r} validation row {index} is marked "kind": "solution" '
                f"but is not a valid solution: {exc}"
            ) from None
    if not solutions:
        raise ValueError(
            f'task {task!r} has no reference solution: add a validation row with "kind": '
            '"solution" to run the oracle'
        )
    names = [solution.name for solution in solutions]
    if len(set(names)) != len(names):
        raise ValueError(f"task {task!r} has two reference solutions with the same name")
    if name is None:
        return solutions[0]
    for solution in solutions:
        if solution.name == name:
            return solution
    raise ValueError(
        f"task {task!r} has no reference solution named {name!r}; it has {', '.join(names)}"
    )


class OracleAgent(Agent[OracleConfig]):
    """Runs a task's reference solution through its capabilities and submits its answer."""

    config_cls = OracleConfig

    def check_task(self, task: "Task") -> None:
        task_solution(task.slug, task.validation, self.config.solution)

    async def __call__(
        self,
        run: Run,
        shells: list[Capability[SSHClient]],
        tools: list[Capability[MCPClient]],
    ) -> None:
        assert run.trace.slug is not None
        solution = task_solution(run.trace.slug, run.validation, self.config.solution)
        targets = [
            _target(solution, index, step, shells if isinstance(step, SSHStep) else tools)
            for index, step in enumerate(solution.steps, start=1)
        ]
        outputs: dict[str, str | ToolResult] = {}
        async with AsyncExitStack() as stack:
            clients: dict[str, CapabilityClient] = {}
            for index, (step, capability) in enumerate(
                zip(solution.steps, targets, strict=True), 1
            ):
                started_at = now_iso()
                if isinstance(step, SSHStep):
                    ssh = await _open(stack, clients, SSHClient, capability)
                    result, stdout = await _run_ssh(ssh, step)
                    call = ToolCall(
                        name="ssh",
                        arguments={
                            **step.model_dump(mode="json", exclude={"files"}),
                            "files": [file.path for file in step.files],
                        },
                    )
                    output: str | ToolResult = stdout.strip()
                else:
                    mcp = await _open(stack, clients, MCPClient, capability)
                    result = await mcp.call_tool(step.tool, step.arguments)
                    call = ToolCall(name=step.tool, arguments=step.arguments)
                    output = result
                run.record(ToolStep(call=call, result=result, started_at=started_at))
                if result.isError:
                    raise RuntimeError(
                        f"solution {solution.name!r} step {index} ({step.kind} on "
                        f"{capability.name!r}) failed: {_text(result)[-OUTPUT_TAIL_CHARS:]}"
                    )
                if step.id is not None:
                    outputs[step.id] = output
        run.trace.content = _answer(solution, outputs)


def _target(
    solution: Solution, index: int, step: SSHStep | MCPStep, published: list[Capability[Any]]
) -> Capability[Any]:
    names = ", ".join(capability.name for capability in published) or "none"
    if step.capability is None:
        if len(published) != 1:
            raise ValueError(
                f"solution {solution.name!r} step {index} needs one {step.kind} capability; "
                f"the environment publishes {names}, so name one with capability"
            )
        (capability,) = published
    else:
        found = [capability for capability in published if capability.name == step.capability]
        if not found:
            raise ValueError(
                f"solution {solution.name!r} step {index} names {step.kind} capability "
                f"{step.capability!r}; the environment publishes {names}"
            )
        (capability,) = found
    if step.kind == "ssh" and capability.params.get("shell", "bash") in WINDOWS_SHELLS:
        raise ValueError(
            f"solution {solution.name!r} step {index} runs in a POSIX shell; "
            f"capability {capability.name!r} is a Windows shell"
        )
    return capability


async def _open(
    stack: AsyncExitStack,
    clients: dict[str, CapabilityClient],
    kind: type[ClientT],
    capability: Capability[Any],
) -> ClientT:
    client = clients.get(capability.name)
    if client is None:
        client = clients[capability.name] = await stack.enter_async_context(kind.open(capability))
    return cast("ClientT", client)


async def _run_ssh(ssh: SSHClient, step: SSHStep) -> tuple[ToolResult, str]:
    if step.files:
        await _stage(ssh, step)
    if step.command is None:
        staged = f"staged {len(step.files)} file(s) under {step.root}"
        return ToolResult(content=[TextContent(type="text", text=staged)]), ""
    exports = "".join(
        f"export {key}={shlex.quote(value)}\n"
        for key, value in resolve_env_templates(step.env).items()
    )
    result = await ssh.run(exports + step.command, check=False, encoding=None)
    stdout, stderr = _decode(result.stdout), _decode(result.stderr)
    return (
        ToolResult(
            content=[TextContent(type="text", text=stdout + stderr)],
            structuredContent={"exit_code": result.returncode, "stdout": stdout, "stderr": stderr},
            isError=result.returncode != 0,
        ),
        stdout,
    )


async def _stage(ssh: SSHClient, step: SSHStep) -> None:
    root = PurePosixPath(step.root)
    root_arg = str(root) if root.is_absolute() else f"./{root}"
    created = await ssh.run(f"mkdir -p {shlex.quote(root_arg)}", check=False, encoding=None)
    if created.returncode != 0:
        raise RuntimeError(
            f"the agent user cannot create {step.root!r} to stage solution files; give the "
            f"step a root the agent can write: {_decode(created.stderr).strip()}"
        )
    for file in step.files:
        path = f"{root_arg.rstrip('/')}/{file.path}"
        target = shlex.quote(path)
        command = f"mkdir -p {shlex.quote(posixpath.dirname(path))} && base64 -d > {target}"
        if file.executable:
            command += f" && chmod +x {target}"
        staged = await ssh.run(
            command, input=base64.b64encode(file.data).decode("ascii"), check=False
        )
        if staged.returncode != 0:
            raise RuntimeError(
                f"staging solution file {file.path!r} under {step.root!r} failed: "
                f"{_decode(staged.stderr).strip()}"
            )


def _answer(solution: Solution, outputs: dict[str, str | ToolResult]) -> str | None:
    source = solution.answer_from
    if source is None:
        value = solution.answer
    else:
        output = outputs[source.step]
        if isinstance(output, str):
            return output
        if source.path is None:
            texts = [block.text for block in output.content if isinstance(block, TextContent)]
            if not texts:
                raise ValueError(
                    f"solution {solution.name!r} reads its answer from step {source.step!r}, "
                    "whose result has no text; give answer_from a path into its "
                    "structuredContent"
                )
            return "".join(texts)
        value = _at(solution, source, output.structuredContent)
    return value if value is None or isinstance(value, str) else json.dumps(value)


def _at(solution: Solution, source: AnswerFrom, content: dict[str, Any] | None) -> JsonValue:
    assert source.path is not None
    value: Any = content
    for depth, key in enumerate(source.path):
        if not _holds(value, key):
            raise ValueError(
                f"solution {solution.name!r} reads its answer at {source.path[: depth + 1]!r} "
                f"in the structuredContent of step {source.step!r}, which has no such entry: "
                f"{json.dumps(content)[:OUTPUT_TAIL_CHARS]}"
            )
        value = value[key]
    return value


def _holds(value: Any, key: str | int) -> bool:
    if isinstance(key, str):
        return isinstance(value, dict) and key in value
    return isinstance(value, list) and -len(value) <= key < len(value)


def _text(result: ToolResult) -> str:
    return "".join(block.text for block in result.content if isinstance(block, TextContent))


def _decode(value: bytes | str | None) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value or ""
