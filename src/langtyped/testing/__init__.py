"""Scenario runner and deterministic fault-injection helpers."""

from __future__ import annotations

from .client import GraphTestClient
from .faults import (
    FaultyChatModel,
    FaultyTool,
    ScriptedAgentModel,
    faulty_chat_model,
    faulty_tool,
    scripted_agent_model,
    scripted_chat_model,
)
from .lab import (
    UNSET,
    AssertionFailure,
    LabScenario,
    Mode,
    ResourceFault,
    ScenarioLab,
    ToolFault,
    mode_from_env,
)
from .registry import ScenarioCase, collect, scenario
from .scenarios import (
    Scenario,
    ScenarioFailure,
    ScenarioReport,
    ScenarioResult,
    arun_scenario,
    arun_scenarios,
    run_scenario,
    run_scenarios,
)

__all__ = [
    "UNSET",
    "AssertionFailure",
    "FaultyChatModel",
    "FaultyTool",
    "GraphTestClient",
    "scenario",
    "mode_from_env",
    "collect",
    "ToolFault",
    "ScenarioLab",
    "ScenarioCase",
    "ResourceFault",
    "Mode",
    "LabScenario",
    "Scenario",
    "ScenarioFailure",
    "ScenarioReport",
    "ScenarioResult",
    "ScriptedAgentModel",
    "arun_scenario",
    "arun_scenarios",
    "faulty_chat_model",
    "faulty_tool",
    "run_scenario",
    "run_scenarios",
    "scripted_agent_model",
    "scripted_chat_model",
]
