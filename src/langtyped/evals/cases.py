"""Eval dataset model and JSON/JSONL loaders."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..tracing.serialize import to_jsonable


@dataclass(frozen=True)
class EvalCase:
    """One evaluation example: input, optional expected value and metadata."""

    id: str
    input: Any
    expected: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    tags: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, index: int = 0) -> EvalCase:
        if "input" not in data:
            raise ValueError(f"Eval case #{index} is missing 'input'")
        case_id = str(data.get("id", f"case-{index}"))
        metadata = dict(data.get("metadata") or {})
        tags_raw = data.get("tags") or ()
        tags: tuple[str, ...]
        if isinstance(tags_raw, str):
            tags = (tags_raw,)
        else:
            tags = tuple(str(tag) for tag in tags_raw)
        return cls(
            id=case_id,
            input=data.get("input"),
            expected=data.get("expected"),
            metadata=metadata,
            tags=tags,
        )

    @property
    def inputs(self) -> Any:
        return self.input

    @property
    def reference_outputs(self) -> Any:
        return self.expected

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "input": to_jsonable(self.input),
            "expected": to_jsonable(self.expected),
            "metadata": to_jsonable(self.metadata),
            "tags": list(self.tags),
        }


def load_cases(path: str | Path) -> list[EvalCase]:
    """Load ``EvalCase`` items from a JSON array / ``{"cases": [...]}`` or JSONL."""
    source = Path(path)
    text = source.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if source.suffix.lower() in (".jsonl", ".ndjson"):
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        data = json.loads(text)
        if isinstance(data, Mapping):
            if "cases" not in data:
                raise ValueError(
                    f"{source}: expected a JSON array, JSONL or {{'cases': [...]}}"
                )
            rows = data["cases"]
        else:
            rows = data
    if not isinstance(rows, list):
        raise ValueError(f"{source}: cases must be a list")
    return [EvalCase.from_dict(row, index=index) for index, row in enumerate(rows)]


def save_cases(cases: Iterable[EvalCase], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = [case.to_dict() for case in cases]
    if target.suffix.lower() in (".jsonl", ".ndjson"):
        target.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
            encoding="utf-8",
        )
    else:
        target.write_text(
            json.dumps({"cases": rows}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


__all__ = ["EvalCase", "load_cases", "save_cases"]
