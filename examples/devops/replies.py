"""Verified deterministic replies plus optional LLM rewrite."""

from __future__ import annotations

from .llm import LLMClient
from .models import (
    ChatReply,
    Intent,
    K8sSnapshot,
    MergeRequests,
    PlayRecap,
    RestartResult,
)


class ReplyWriter:
    """Compose verified reports for each specialist branch.

    Guardrail/denial/general replies and restart outcomes stay deterministic.
    For diagnostic k8s / GitLab / Ansible reports an enabled LLM may rewrite
    the verified draft while preserving facts; on any LLM error the draft is
    returned unchanged.
    """

    def __init__(self, llm: LLMClient | None = None) -> None:
        self._llm = llm

    def _rewrite(self, *, intent: Intent, user_text: str, draft: str) -> str:
        if self._llm is None or not self._llm.enabled:
            return draft
        rewritten = self._llm.rewrite_reply(
            user_text=user_text,
            intent=intent,
            draft=draft,
        )
        return rewritten or draft

    def k8s_report(
        self,
        snapshot: K8sSnapshot,
        *,
        intent: Intent,
        user_text: str,
    ) -> ChatReply:
        pod_lines = "\n".join(
            f"- {pod.name}: {pod.status}, restarts={pod.restarts}, {pod.reason or 'ok'}"
            for pod in snapshot.pods
        )
        draft = f"{snapshot.summary}\n{pod_lines}"
        text = self._rewrite(intent=intent, user_text=user_text, draft=draft)
        return ChatReply(text=text, kind="report")

    def restart_report(self, result: RestartResult) -> ChatReply:
        return ChatReply(text=result.message, kind="report")

    def gitlab_report(
        self,
        merge_requests: MergeRequests,
        *,
        intent: Intent,
        user_text: str,
    ) -> ChatReply:
        items = "\n".join(
            f"- {mr.iid} {mr.title} ({mr.state})" for mr in merge_requests.items
        )
        draft = f"Open merge requests in {merge_requests.project}:\n{items}"
        text = self._rewrite(intent=intent, user_text=user_text, draft=draft)
        return ChatReply(text=text, kind="report")

    def ansible_report(
        self,
        recap: PlayRecap,
        *,
        intent: Intent,
        user_text: str,
    ) -> ChatReply:
        draft = (
            f"Playbook {recap.playbook} on {recap.hosts}: ok={recap.ok}, "
            f"changed={recap.changed}, failed={recap.failed}, "
            f"unreachable={recap.unreachable}."
        )
        text = self._rewrite(intent=intent, user_text=user_text, draft=draft)
        return ChatReply(text=text, kind="report")

    def direct_reply(self, intent: Intent) -> ChatReply:
        if intent.domain == "blocked":
            return ChatReply(
                text=f"Request refused by a guardrail: {intent.reason}",
                kind="blocked",
            )
        if intent.domain == "denied":
            return ChatReply(
                text=f"Access denied: {intent.reason}",
                kind="denied",
            )
        if intent.domain == "general":
            return ChatReply(
                text=(
                    "I can help with Kubernetes diagnostics, safe restarts, "
                    "GitLab merge requests and Ansible playbooks. Try: "
                    "'pods are crashlooping' or "
                    "'show merge requests in platform/api'."
                ),
                kind="general",
            )
        return ChatReply(
            text="I could not determine a useful response.",
            kind=intent.domain,
        )


__all__ = ["ReplyWriter"]
