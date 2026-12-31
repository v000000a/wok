"""Local, minimal tool execution for wok's <|tool_call|> protocol.

Tools are opt-in (--tools) and intentionally small/sandboxed:
  calc   - safe arithmetic expression via AST (no arbitrary code)
  python - short Python snippet in a subprocess with a timeout
  time   - current UTC time
  echo   - returns its text argument
"""
from __future__ import annotations

import ast
import json
import math
import operator
import re
import subprocess
import sys
from datetime import datetime, timezone

CALL_RE = re.compile(r"<\|tool_call\|>(.*?)<\|tool_end\|>", re.DOTALL)

TOOL_DESCRIPTIONS = [
    {"name": "calc", "description": "Evaluate a math expression like '17 * 23 + 9' or 'sqrt(144)'",
     "arguments": {"expression": "math expression"}},
    {"name": "python", "description": "Run a short Python snippet and return stdout",
     "arguments": {"code": "Python source code"}},
    {"name": "time", "description": "Return the current UTC date and time",
     "arguments": {}},
    {"name": "echo", "description": "Return the given text unchanged",
     "arguments": {"text": "text to echo"}},
]

_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max,
    "floor": math.floor, "ceil": math.ceil, "log": math.log, "log10": math.log10,
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "factorial": math.factorial,
}


def _eval_ast(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        return _BINOPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval_ast(a) for a in node.args])
    raise ValueError("unsupported expression")


def run_tool(name: str, arguments: dict) -> str:
    try:
        if name == "calc":
            expr = str(arguments.get("expression", ""))
            if len(expr) > 500:
                return "error: expression too long"
            return str(_eval_ast(ast.parse(expr, mode="eval").body))
        if name == "python":
            code = str(arguments.get("code", ""))
            if len(code) > 8000:
                return "error: code too long"
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-S", "-c", code],
                    capture_output=True, text=True, timeout=5,
                )
            except subprocess.TimeoutExpired:
                return "error: execution timed out (5s)"
            out = proc.stdout.strip()
            if proc.returncode != 0:
                out += ("\n" if out else "") + proc.stderr.strip()[-1000:]
            return out or "(no output)"
        if name == "time":
            return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        if name == "echo":
            return str(arguments.get("text", ""))
        return f"error: unknown tool '{name}'"
    except Exception as e:
        return f"error: {type(e).__name__}: {e}"


def parse_calls(text: str) -> list[tuple[str, dict]]:
    """Extract (name, arguments) pairs from a generated tool-call string."""
    calls = []
    for match in CALL_RE.finditer(text):
        raw = match.group(1).strip()
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                calls.append((str(obj["name"]), args if isinstance(args, dict) else {}))
        except Exception:
            continue
    return calls


def execute_calls(text: str) -> list[tuple[str, dict, str]]:
    """Run all tool calls found in text; returns (name, arguments, result) triples."""
    return [(name, args, run_tool(name, args)) for name, args in parse_calls(text)]
