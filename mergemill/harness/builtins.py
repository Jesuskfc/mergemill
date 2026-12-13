"""Built-in tools over a ``Workspace``: list/read/search/write/patch files and run commands.

Names, descriptions and schemas match what the factory stages have always sent
to the model (``Workspace.tool_specs``), so moving the stages onto the harness
changes nothing on the wire.
"""

from __future__ import annotations

from typing import Any

from ..tools import Workspace, _tail
from .tools import Tool, ToolRegistry, command_tool, object_schema

READ_TOOLS = ("list_files", "read_file", "search_code")
WRITE_TOOLS = ("write_file", "replace_in_file")
EXEC_TOOLS = ("run_command",)
BUILTIN_TOOLS = READ_TOOLS + WRITE_TOOLS + EXEC_TOOLS


def workspace_tools(ws: Workspace) -> list[Tool]:
    cap = ws.config.max_tool_output_chars

    def capped(fn):
        def handler(**kw: Any) -> str:
            return _tail(fn(**kw), cap)
        return handler

    return [
        Tool("list_files", "List files under a directory of the repository (recursive).",
             object_schema({"path": {"type": "string", "description": "Directory relative to repo root",
                                     "default": "."}}),
             capped(ws.list_files), "read", path_args=("path",), path_defaults={"path": "."}),
        Tool("read_file", "Read a UTF-8 text file of the repository. Pass start_line/end_line "
             "(1-based, inclusive) to read only part of a large file.",
             object_schema({"path": {"type": "string"},
                            "start_line": {"type": "integer", "minimum": 1},
                            "end_line": {"type": "integer", "minimum": 1}}, ["path"]),
             capped(ws.read_file), "read", path_args=("path",)),
        Tool("search_code", "Search the repository with a regular expression. Returns 'path:line: text' "
             f"matches (at most {ws.config.search_max_results}). Use it to find code before reading files.",
             object_schema({"pattern": {"type": "string", "description": "Python regular expression"},
                            "path": {"type": "string", "description": "File or directory to search", "default": "."},
                            "glob": {"type": "string", "description": "Only files matching this glob, e.g. '*.py'"},
                            "ignore_case": {"type": "boolean", "default": False},
                            "max_results": {"type": "integer", "minimum": 1}}, ["pattern"]),
             capped(ws.search_code), "read", path_args=("path",), path_defaults={"path": "."}),
        Tool("write_file", "Create or overwrite a file with the given content.",
             object_schema({"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
             capped(ws.write_file), "write", path_args=("path",)),
        Tool("replace_in_file", "Replace one exact, unique occurrence of 'old' with 'new' in a file.",
             object_schema({"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                           ["path", "old", "new"]),
             capped(ws.replace_in_file), "write", path_args=("path",)),
        Tool("run_command", f"Run an allowed command in the repo root. Allowed prefixes: {ws.config.commands}",
             object_schema({"command": {"type": "string"}}, ["command"]),
             capped(ws.run), "exec", command_arg="command"),
    ]


def default_registry(ws: Workspace, custom_tools: list | None = None) -> ToolRegistry:
    """Built-in workspace tools plus the command-backed tools declared in ``harness.tools``."""
    reg = ToolRegistry(workspace_tools(ws))
    for spec in custom_tools or []:
        reg.register(command_tool(spec, ws))
    return reg
