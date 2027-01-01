"""Typed state contract for the DevOps assistant graph."""

from __future__ import annotations

from typing import TypedDict

from langtyped import assistant_state

from .models import (
    ChatReply,
    Intent,
    K8sSnapshot,
    MergeRequests,
    PlayRecap,
    RestartResult,
    SafetyVerdict,
    UserMsg,
)


@assistant_state(provenance_limit=30, outbox=True)
class OpsState(TypedDict, total=False):
    message: UserMsg
    safety: SafetyVerdict
    intent: Intent
    k8s_snapshot: K8sSnapshot
    merge_requests: MergeRequests
    play_recap: PlayRecap
    restart_result: RestartResult
    reply: ChatReply


__all__ = ["OpsState"]
