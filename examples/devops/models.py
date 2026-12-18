"""Typed artifacts for the product DevOps assistant example."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class UserMsg(BaseModel):
    text: str
    session_id: str = ""
    turn_id: str = ""


class OpsUser(BaseModel):
    username: str
    role: Literal["admin", "analyst"] = "analyst"

    def can(self, capability: str) -> bool:
        if self.role == "admin":
            return True
        return capability in {"k8s:read", "gitlab:read"}


class OpsContext(BaseModel):
    user: OpsUser


class SafetyVerdict(BaseModel):
    allowed: bool
    reason: str = ""


class Intent(BaseModel):
    domain: Literal["k8s", "gitlab", "ansible", "blocked", "denied", "general"]
    action: Literal["diagnose", "restart", "list_mrs", "run_playbook", "reply"] = (
        "reply"
    )
    target: str = ""
    namespace: str | None = None
    project: str | None = None
    playbook: str | None = None
    hosts: str | None = None
    reason: str = ""


class PodState(BaseModel):
    name: str
    namespace: str
    status: str
    restarts: int = 0
    last_state: str = ""
    reason: str = ""


class K8sSnapshot(BaseModel):
    namespace: str
    resource: str
    summary: str
    pods: list[PodState] = Field(default_factory=list)


class MergeRequest(BaseModel):
    iid: str
    title: str
    state: str


class MergeRequests(BaseModel):
    project: str
    query: str
    items: list[MergeRequest] = Field(default_factory=list)


class PlayRecap(BaseModel):
    playbook: str
    hosts: str
    ok: int
    changed: int
    failed: int
    unreachable: int = 0


class RestartResult(BaseModel):
    deployment: str
    namespace: str
    status: str
    message: str


class ClarifyRequest(BaseModel):
    question: str


class ClarifyAnswer(BaseModel):
    text: str


class ApprovalRequest(BaseModel):
    title: str
    detail: str


class ApprovalDecision(BaseModel):
    approved: bool
    note: str = ""


class ChatReply(BaseModel):
    text: str
    kind: str = "text"


class StageEvent(BaseModel):
    stage: str
    label: str
