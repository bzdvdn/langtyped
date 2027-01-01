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
    SafetyVerdict,
)


class ReplyWriter:
    """Compose reports from verified tool output.

    Guardrail/denial/general replies and restart outcomes stay deterministic.
    For diagnostic specialist reports an enabled LLM may rewrite the verified
    draft while preserving facts; on any LLM error the draft is returned.
    """

    def __init__(self, llm: LLMClient | None = None) -> None:
        self._llm = llm

    def compose(
        self,
        *,
        intent: Intent,
        snapshot: K8sSnapshot | None,
        merge_requests: MergeRequests | None,
        recap: PlayRecap | None,
        restart_result: RestartResult | None,
        safety: SafetyVerdict,
        user_text: str = "",
    ) -> str:
        draft = self._compose_deterministic(
            intent=intent,
            snapshot=snapshot,
            merge_requests=merge_requests,
            recap=recap,
            restart_result=restart_result,
            safety=safety,
        )
        if (
            self._llm is not None
            and self._llm.enabled
            and intent.domain in {"k8s", "gitlab", "ansible"}
            and not (intent.domain == "k8s" and intent.action == "restart")
        ):
            rewritten = self._llm.rewrite_reply(
                user_text=user_text,
                intent=intent,
                draft=draft,
            )
            if rewritten:
                return rewritten
        return draft

    def _compose_deterministic(
        self,
        *,
        intent: Intent,
        snapshot: K8sSnapshot | None,
        merge_requests: MergeRequests | None,
        recap: PlayRecap | None,
        restart_result: RestartResult | None,
        safety: SafetyVerdict,
    ) -> str:
        domain = intent.domain
        if domain == "blocked" or not safety.allowed:
            return f"Request refused by a guardrail: {intent.reason}"
        if domain == "denied":
            return f"Access denied: {intent.reason}"
        if domain == "general":
            return (
                "I can help with Kubernetes diagnostics, safe restarts, GitLab "
                "merge requests and Ansible playbooks. Try: 'pods are "
                "crashlooping' or 'show merge requests in platform/api'."
            )
        if domain == "k8s":
            if restart_result is not None:
                return restart_result.message
            if snapshot is not None:
                pod_lines = "\n".join(
                    f"- {pod.name}: {pod.status}, restarts={pod.restarts}, "
                    f"{pod.reason or 'ok'}"
                    for pod in snapshot.pods
                )
                return f"{snapshot.summary}\n{pod_lines}"
            return "No Kubernetes snapshot was produced."
        if domain == "gitlab":
            if merge_requests is None:
                return "No GitLab merge-request list was produced."
            items = "\n".join(
                f"- {mr.iid} {mr.title} ({mr.state})" for mr in merge_requests.items
            )
            return f"Open merge requests in {merge_requests.project}:\n{items}"
        if domain == "ansible":
            if recap is None:
                return "No Ansible play recap was produced."
            return (
                f"Playbook {recap.playbook} on {recap.hosts}: ok={recap.ok}, "
                f"changed={recap.changed}, failed={recap.failed}, "
                f"unreachable={recap.unreachable}."
            )
        return "I could not determine a useful response."

    def chat_reply(
        self,
        *,
        intent: Intent,
        snapshot: K8sSnapshot | None,
        merge_requests: MergeRequests | None,
        recap: PlayRecap | None,
        restart_result: RestartResult | None,
        safety: SafetyVerdict,
        user_text: str,
    ) -> ChatReply:
        text = self.compose(
            intent=intent,
            snapshot=snapshot,
            merge_requests=merge_requests,
            recap=recap,
            restart_result=restart_result,
            safety=safety,
            user_text=user_text,
        )
        kind = (
            "report"
            if intent.domain not in {"blocked", "denied", "general"}
            else intent.domain
        )
        return ChatReply(text=text, kind=kind)
