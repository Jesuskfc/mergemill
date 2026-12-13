"""Tool registry: every tool is declared once, with its JSON schema, handler and side-effect class.

The schema is plain JSON Schema wrapped in the OpenAI function-calling envelope,
which LiteLLM translates for every provider (Anthropic, Gemini, Ollama, vLLM...).
So a tool written once works with any model.

Side-effect classes drive the permission policy:

* ``read``    reads the workspace or other local state, changes nothing
* ``write``   changes files
* ``exec``    runs a process
* ``network`` talks to the outside world
"""

from __future__ import annotations

import inspect
import shlex
import types
import typing
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from ..tools import ToolError

SIDE_EFFECTS = ("read", "write", "exec", "network")
_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,),
    "array": (list, tuple), "object": (dict,),
}
_PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


@dataclass
class Tool:
    """A tool the model can call. ``handler(**arguments) -> str``; raise ``ToolError`` to report a failure."""

    name: str
    description: str
    parameters: dict  # JSON schema of the arguments object
    handler: Callable[..., str]
    side_effect: str = "read"
    path_args: tuple[str, ...] = ()  # arguments holding workspace paths (checked by the path policy)
    command_arg: str | None = None  # argument holding a command line (checked by the command allowlist)
    path_defaults: dict[str, str] = field(default_factory=dict)  # value checked when a path arg is omitted

    def __post_init__(self) -> None:
        if self.side_effect not in SIDE_EFFECTS:
            raise ValueError(f"tool {self.name}: side_effect must be one of {SIDE_EFFECTS}")
        if not isinstance(self.parameters, dict) or self.parameters.get("type") != "object":
            raise ValueError(f"tool {self.name}: parameters must be a JSON schema of type 'object'")

    def spec(self) -> dict:
        """Provider-agnostic function spec (OpenAI format; LiteLLM converts it per provider)."""
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}

    def validate(self, args: Any) -> str | None:
        """Return an error message if ``args`` does not fit the schema (basic JSON Schema subset)."""
        if not isinstance(args, dict):
            return "arguments must be a JSON object"
        props: dict = self.parameters.get("properties", {})
        for req in self.parameters.get("required", []):
            if req not in args:
                return f"missing required argument '{req}'"
        for k, v in args.items():
            if k not in props:
                if self.parameters.get("additionalProperties", False) is False:
                    return f"unexpected argument '{k}' (expected: {', '.join(props) or 'none'})"
                continue
            t = props[k].get("type")
            if t in _JSON_TYPES:
                ok = isinstance(v, _JSON_TYPES[t]) and not (t in ("integer", "number") and isinstance(v, bool))
                if not ok:
                    return f"argument '{k}' must be of type {t}"
            enum = props[k].get("enum")
            if enum and v not in enum:
                return f"argument '{k}' must be one of {enum}"
        return None


def object_schema(properties: dict, required: Iterable[str] = ()) -> dict:
    return {"type": "object", "properties": properties, "required": list(required)}


def schema_from_signature(fn: Callable) -> dict:
    """JSON schema from a Python signature: str/int/float/bool/list/dict annotations; defaults = optional."""
    hints = typing.get_type_hints(fn)
    props, required = {}, []
    for name, p in inspect.signature(fn).parameters.items():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        ann = hints.get(name, str)
        origin = typing.get_origin(ann) or ann
        if origin in (typing.Union, types.UnionType):  # Optional[X] / X | None -> X
            args = [a for a in typing.get_args(ann) if a is not type(None)]
            origin = (typing.get_origin(args[0]) or args[0]) if args else str
        props[name] = {"type": _PY_TO_JSON.get(origin, "string")}
        if p.default is inspect.Parameter.empty:
            required.append(name)
        elif p.default is not None:
            props[name]["default"] = p.default
    return object_schema(props, required)


class ToolRegistry:
    """Named tools. Agents expose a subset of a registry to their model."""

    def __init__(self, tools: Iterable[Tool] = ()):
        self._tools: dict[str, Tool] = {}
        for t in tools:
            self.register(t)

    def register(self, tool: Tool, *, replace: bool = False) -> Tool:
        if tool.name in self._tools and not replace:
            raise ValueError(f"tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool
        return tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def tool(self, name: str | None = None, *, description: str | None = None, side_effect: str = "read",
             parameters: dict | None = None, path_args: Iterable[str] = (), replace: bool = False):
        """Decorator: register a Python function as a tool (schema derived from its signature)."""
        def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
            def handler(**kw: Any) -> str:
                out = fn(**kw)
                return out if isinstance(out, str) else str(out)
            self.register(Tool(name or fn.__name__, description or (inspect.getdoc(fn) or fn.__name__),
                               parameters or schema_from_signature(fn), handler, side_effect,
                               tuple(path_args)), replace=replace)
            return fn
        return deco

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __iter__(self):
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)

    def copy(self) -> "ToolRegistry":
        return ToolRegistry(self._tools.values())

    def specs(self, names: Iterable[str] | None = None) -> list[dict]:
        names = self.names() if names is None else names
        return [self._tools[n].spec() for n in names if n in self._tools]


# ------------------------------------------------------------ command-backed tools
def command_tool(spec: Any, workspace: Any) -> Tool:
    """Build a Tool from a ``harness.tools`` entry (``CustomToolSpec``).

    The command is split into argv once; ``{arg}`` placeholders are filled per
    argv item, so argument values can never inject extra arguments or shell
    syntax. Values starting with '-' are rejected unless ``allow_flags`` is set.
    The command runs on the host or in the sandbox, like ``run_command``.
    It does not need to match ``workspace.commands``: the operator declared it.
    """
    from ..sandbox import execute

    template = shlex.split(spec.command)
    props = {k: dict(v) for k, v in spec.parameters.items()}
    for v in props.values():
        v.setdefault("type", "string")

    def handler(**args: Any) -> str:
        values = {k: props[k].get("default", "") for k in props}
        for k, v in args.items():
            if isinstance(v, (dict, list)) or v is None:
                raise ToolError(f"argument '{k}' must be a scalar")
            s = str(v).lower() if isinstance(v, bool) else str(v)
            if "\x00" in s:
                raise ToolError(f"argument '{k}' contains a NUL byte")
            if s.startswith("-") and not spec.allow_flags:
                raise ToolError(f"argument '{k}' must not start with '-'")
            values[k] = s
        try:
            argv = [part.format(**values) for part in template]
        except (KeyError, IndexError) as e:
            raise ToolError(f"command template of {spec.name} references unknown argument {e}") from None
        cfg = workspace.config
        res = execute(argv, workspace.root, spec.timeout, cfg.max_tool_output_chars, workspace.sandbox)
        return f"$ {res.command}\nexit={res.returncode}\n{res.output}"

    return Tool(spec.name, spec.description, object_schema(props, spec.required), handler, spec.side_effect,
                tuple(spec.path_args))
