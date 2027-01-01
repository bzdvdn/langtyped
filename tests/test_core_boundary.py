from __future__ import annotations

import ast
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPTIONAL_LEAF_MODULES = {
    "src/langtyped/tools/middleware.py",
}
OPTIONAL_ROOTS = {
    "azure",
    "boto3",
    "docx",
    "fastapi",
    "google",
    "httpx",
    "langchain",
    "langchain_openai",
    "mcp",
    "openpyxl",
    "pptx",
    "psycopg",
    "pypdf",
    "starlette",
    "uvicorn",
}


def _top_level_optional_imports(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[tuple[int, str]] = []

    def check(body: list[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(node, ast.ClassDef):
                check(node.body)
                continue
            if isinstance(node, ast.If):
                if "TYPE_CHECKING" in ast.unparse(node.test):
                    check(node.orelse)
                else:
                    check(node.body)
                    check(node.orelse)
                continue
            if isinstance(node, ast.Try):
                check(node.body)
                check(node.orelse)
                check(node.finalbody)
                for handler in node.handlers:
                    check(handler.body)
                continue
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in OPTIONAL_ROOTS:
                        found.append((node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    continue
                root = (node.module or "").split(".")[0]
                if root in OPTIONAL_ROOTS:
                    found.append((node.lineno, node.module or ""))

    check(tree.body)
    return found


def test_core_modules_do_not_import_optional_dependencies_at_import_time() -> None:
    violations: list[str] = []
    for path in sorted((ROOT / "src" / "langtyped").rglob("*.py")):
        if path.relative_to(ROOT).as_posix() in OPTIONAL_LEAF_MODULES:
            continue
        for line, name in _top_level_optional_imports(path):
            violations.append(f"{path.relative_to(ROOT)}:{line}: {name}")
    assert violations == []


def test_import_langtyped_without_optional_extras() -> None:
    banned = sorted(OPTIONAL_ROOTS - {"httpx"})
    script = f"""
import importlib.abc
import sys

BANNED = {set(banned)!r}

class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in BANNED:
            raise ImportError('blocked optional dependency: ' + fullname)
        return None

sys.meta_path.insert(0, BlockOptional())
import langtyped
assert langtyped.ChatAssistant is not None
assert langtyped.TypedGraph is not None
assert langtyped.ToolCatalog is not None
assert "KnowledgeBase" not in langtyped.__all__
assert not hasattr(langtyped, "KnowledgeBase")
loaded = sorted({{module.split('.')[0] for module in sys.modules}} & BANNED)
assert loaded == [], loaded
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr


def test_pyproject_core_dependencies_stay_minimal() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirements = data["project"]["dependencies"]
    names = [re.split(r"[<>=!~;\[\s]", item, maxsplit=1)[0] for item in requirements]
    assert names == ["langgraph", "pydantic"]
