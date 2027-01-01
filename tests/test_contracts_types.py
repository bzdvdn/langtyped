from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, TypedDict

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.graph import END, START
from pydantic import BaseModel, Field

from langtyped import TypedGraph
from langtyped.web import create_contracts_router


class Severity(StrEnum):
    low = "low"
    high = "high"


class ServiceCall(BaseModel):
    """One downstream call inside a typed snapshot."""

    name: str
    duration_ms: int = Field(default=0, ge=0, description="Measured latency")
    severity: Severity = Severity.low


class Snapshot(BaseModel):
    summary: str = Field(description="Human-readable summary")
    calls: list[ServiceCall] = Field(default_factory=list)
    owner: str | None = None
    status: Literal["ok", "failed"] = "ok"


@dataclass
class Note:
    text: str
    pinned: bool = False


class Metadata(TypedDict, total=False):
    note: Note
    snapshot: Snapshot


class Context(BaseModel):
    tenant: str


class State(TypedDict, total=False):
    snapshot: Snapshot
    metadata: Metadata
    note: Note


class Client:
    """Unsupported service/resource class for JSON Schema purposes."""

    def fetch(self) -> Snapshot:
        return Snapshot(summary="ok")


def _graph() -> TypedGraph:
    tg = TypedGraph(State, context_schema=Context, resources={Client: Client()})

    @tg.node
    def collect(
        snapshot: Snapshot,
        metadata: Metadata,
        note: Note,
        client: Client,
    ) -> Snapshot:
        """Collect a snapshot."""
        return client.fetch() if metadata is not None and note is not None else snapshot

    tg.chain(START, "collect", END)
    return tg


def test_contracts_include_nested_type_structures() -> None:
    payload = _graph().contracts()
    types = payload["types"]
    assert {
        "Snapshot",
        "ServiceCall",
        "Severity",
        "Metadata",
        "Note",
        "Context",
        "Client",
    } <= set(types)

    snapshot = types["Snapshot"]
    assert snapshot["kind"] == "pydantic"
    assert snapshot["module"] == __name__
    fields = {field["name"]: field for field in snapshot["fields"]}
    assert fields["summary"]["type"] == "str"
    assert fields["summary"]["required"] is True
    assert fields["summary"]["description"] == "Human-readable summary"
    assert fields["calls"]["type"] == "list[ServiceCall]"
    assert fields["calls"]["type_ref"] == "ServiceCall"
    assert fields["calls"]["required"] is False
    assert fields["calls"]["default"] == "<factory>"
    assert fields["owner"]["type"] == "str | None"
    assert fields["owner"]["required"] is False
    assert fields["owner"]["default"] is None
    assert fields["status"]["enum"] == ["ok", "failed"]
    assert "properties" in snapshot["schema"]
    assert snapshot["schema"]["properties"]["summary"]["description"] == (
        "Human-readable summary"
    )

    call = types["ServiceCall"]
    call_fields = {field["name"]: field for field in call["fields"]}
    assert call_fields["severity"]["type"] == "Severity"
    assert call_fields["severity"]["type_ref"] == "Severity"
    assert call_fields["duration_ms"]["default"] == 0
    assert call_fields["duration_ms"]["description"] == "Measured latency"

    severity = types["Severity"]
    assert severity["kind"] == "enum"
    assert severity["values"] == [
        {"name": "low", "value": "low"},
        {"name": "high", "value": "high"},
    ]
    assert severity["schema"]["enum"] == ["low", "high"]

    note = types["Note"]
    assert note["kind"] == "dataclass"
    note_fields = {field["name"]: field for field in note["fields"]}
    assert note_fields["text"]["required"] is True
    assert note_fields["pinned"]["required"] is False
    assert note_fields["pinned"]["default"] is False

    metadata = types["Metadata"]
    assert metadata["kind"] == "typeddict"
    metadata_fields = {field["name"]: field for field in metadata["fields"]}
    assert set(metadata_fields) == {"note", "snapshot"}
    assert all(not field["required"] for field in metadata_fields.values())
    assert metadata_fields["snapshot"]["type_ref"] == "Snapshot"

    assert types["Context"]["fields"][0]["name"] == "tenant"
    client = types["Client"]
    assert client["kind"] == "class"
    assert client["fields"] == []
    assert "error" in client

    nodes = {node["name"]: node for node in payload["nodes"]}
    inputs = {item["parameter"]: item for item in nodes["collect"]["inputs"]}
    assert inputs["snapshot"]["type_ref"] == "Snapshot"
    assert inputs["client"]["kind"] == "resource"
    assert inputs["client"]["type_ref"] == "Client"
    assert nodes["collect"]["outputs"][0]["type_ref"] == "Snapshot"
    fields_by_name = {field["name"]: field for field in payload["fields"]}
    assert fields_by_name["snapshot"]["type_ref"] == "Snapshot"
    assert fields_by_name["metadata"]["type_ref"] == "Metadata"
    assert fields_by_name["note"]["type_ref"] == "Note"

    # Existing keys remain and the payload stays JSON-safe.
    assert payload["input_schema"]
    json.dumps(payload)


def test_contracts_page_and_api_expose_type_inspector() -> None:
    app = FastAPI()
    app.include_router(create_contracts_router(_graph()))
    with TestClient(app) as client:
        payload = client.get("/api/contracts").json()
        assert payload["available"] is True
        assert payload["types"]["Snapshot"]["fields"]
        page = client.get("/contracts/")
        assert page.status_code == 200
        for marker in (
            "type-modal",
            "openType",
            "JSON Schema",
            "Used by",
            "type-link",
            "data-type",
            "Inspect",
        ):
            assert marker in page.text
