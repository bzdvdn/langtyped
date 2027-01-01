"""Guardrails, deterministic routing, optional LLM routing and RBAC."""

from __future__ import annotations

import re
from typing import Literal

from langtyped import typed_router

from .llm import LLMClient
from .models import Intent, OpsContext, SafetyVerdict, UserMsg
from .policy import authorize_intent
from .progress import announce
from .state import OpsState

_DESTRUCTIVE = re.compile(
    r"\b(restart|delete|drop|scale\s+down|rollout\s+restart)\b", re.I
)
_PROD = re.compile(r"\b(prod|production)\b", re.I)
_TICKET = re.compile(r"\bCHG-\d+\b", re.I)
_CHG_REASON = (
    "destructive changes to production require a CHG-… change "
    "ticket (for example CHG-2048)"
)


def check_safety(message: UserMsg) -> SafetyVerdict:
    announce("guardrail", "Checking change policy…")
    text = message.text
    if _DESTRUCTIVE.search(text) and _PROD.search(text) and not _TICKET.search(text):
        return SafetyVerdict(allowed=False, reason=_CHG_REASON)
    return SafetyVerdict(allowed=True)


def route_by_rules(text: str) -> Intent:
    """Deterministic keyword router (also the offline fallback)."""
    lower = text.lower()

    if re.search(
        r"\b(pod|pods|crashloop|crashlooping|kubernetes|k8s|deployment|"
        r"restart|namespace|kubectl)\b",
        lower,
    ):
        restart = re.search(r"\b(?:rollout\s+)?restart\b", lower) is not None
        if restart:
            deployment_match = re.search(
                r"(?:rollout\s+restart|restart)\s+(?:deployment\s+)?"
                r"([a-z0-9][a-z0-9-]*)",
                lower,
            )
            namespace_match = re.search(
                r"\b(?:in|namespace|ns)\s+([a-z0-9][a-z0-9-]*)", lower
            )
            return Intent(
                domain="k8s",
                action="restart",
                target=deployment_match.group(1)
                if deployment_match is not None
                else "api",
                namespace=namespace_match.group(1)
                if namespace_match is not None
                else "default",
            )
        namespace_match = re.search(r"\b(?:namespace|ns)\s+([a-z0-9][a-z0-9-]*)", lower)
        return Intent(
            domain="k8s",
            action="diagnose",
            namespace=namespace_match.group(1) if namespace_match is not None else None,
        )

    if re.search(r"\b(merge requests?|mrs?|gitlab)\b", lower):
        project_match = re.search(r"\b([a-z0-9_.-]+/[a-z0-9_.-]+)\b", text, re.I)
        return Intent(
            domain="gitlab",
            action="list_mrs",
            project=project_match.group(1) if project_match is not None else None,
        )

    if re.search(r"\b(ansible|playbook|play recap|site\.ya?ml|deploy\.ya?ml)\b", lower):
        playbook_match = re.search(r"\b([\w.-]+\.ya?ml)\b", lower)
        hosts_match = re.search(r"\bon\s+(.+?)(?:\s+with\s+chg-\d+)?$", lower)
        return Intent(
            domain="ansible",
            action="run_playbook",
            playbook=playbook_match.group(1) if playbook_match is not None else None,
            hosts=hosts_match.group(1).strip() if hosts_match is not None else None,
        )

    return Intent(
        domain="general",
        action="reply",
        reason="Ask about Kubernetes pods, GitLab merge requests or Ansible playbooks.",
    )


def route(
    message: UserMsg,
    safety: SafetyVerdict,
    ctx: OpsContext,
    llm: LLMClient,
) -> Intent:
    announce("route", "Routing request to a specialist…")
    if not safety.allowed:
        return Intent(domain="blocked", action="reply", reason=safety.reason)
    intent = route_by_rules(message.text)
    if intent.domain == "general":
        llm_intent = llm.classify_intent(message.text)
        if llm_intent is not None:
            intent = llm_intent
    if (
        intent.domain == "k8s"
        and intent.action == "restart"
        and (intent.namespace or "").lower() in {"prod", "production"}
        and not _TICKET.search(message.text)
    ):
        return Intent(domain="blocked", action="reply", reason=_CHG_REASON)
    return authorize_intent(intent, ctx.user)


@typed_router(state_schema=OpsState)
def pick_branch(
    intent: Intent,
) -> Literal[
    "k8s_diagnose",
    "k8s_restart",
    "gitlab_list",
    "ansible_run",
    "respond_direct",
]:
    if intent.domain == "k8s":
        return "k8s_diagnose" if intent.action == "diagnose" else "k8s_restart"
    if intent.domain == "gitlab":
        return "gitlab_list"
    if intent.domain == "ansible":
        return "ansible_run"
    return "respond_direct"


__all__ = [
    "check_safety",
    "pick_branch",
    "route",
    "route_by_rules",
]
