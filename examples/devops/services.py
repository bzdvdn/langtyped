"""Simulated DevOps clients, reply writer and outbox-backed memory.

Nothing here touches a real Kubernetes, GitLab or Ansible system; the clients
are deterministic in-memory stand-ins that can be swapped for real adapters
without changing the graph or node contracts.
"""

from __future__ import annotations

import threading
from typing import Any

from fast_assistant import span

from .llm import LLMClient
from .models import (
    K8sSnapshot,
    MergeRequest,
    MergeRequests,
    OpsUser,
    PlayRecap,
    PodState,
    RestartResult,
)

USERS: dict[str, OpsUser] = {
    "admin1": OpsUser(username="admin1", role="admin"),
    "admin2": OpsUser(username="admin2", role="analyst"),
}


class K8sClient:
    """Simulated kubectl client."""

    def get_pods(self, namespace: str) -> K8sSnapshot:
        with span(
            "kubectl get pods",
            kind="tool",
            input={"namespace": namespace},
            metadata={"tool": "kubectl get pods", "provider": "kubernetes"},
        ) as tool_span:
            prod = namespace.lower() in {"prod", "production"}
            if prod:
                pods = [
                    PodState(
                        name="api-7d9f8b6c5-2xk4m",
                        namespace=namespace,
                        status="Running",
                        restarts=14,
                        last_state="Terminated (OOMKilled)",
                        reason="CrashLoopBackOff",
                    ),
                    PodState(
                        name="worker-6c8f7d9b4-q2v7p",
                        namespace=namespace,
                        status="Running",
                        restarts=6,
                        last_state="Terminated (OOMKilled)",
                        reason="CrashLoopBackOff",
                    ),
                ]
                summary = (
                    "2 pods are crashlooping in namespace "
                    f"{namespace}: memory limit appears too low."
                )
            else:
                pods = [
                    PodState(
                        name="api-7d9f8b6c5-local",
                        namespace=namespace,
                        status="Running",
                        restarts=0,
                        last_state="",
                        reason="",
                    )
                ]
                summary = f"Pods in namespace {namespace} are healthy."
            snapshot = K8sSnapshot(
                namespace=namespace,
                resource="pods",
                summary=summary,
                pods=pods,
            )
            tool_span.set_output(snapshot.model_dump(mode="json"))
            return snapshot

    def restart(self, deployment: str, namespace: str) -> RestartResult:
        with span(
            "kubectl rollout restart",
            kind="tool",
            input={"deployment": deployment, "namespace": namespace},
            metadata={"tool": "kubectl rollout restart", "provider": "kubernetes"},
        ) as tool_span:
            result = RestartResult(
                deployment=deployment,
                namespace=namespace,
                status="restarted",
                message=(
                    f"Rollout restart requested for deployment/{deployment} in "
                    f"namespace {namespace} (simulated)."
                ),
            )
            tool_span.set_output(result.model_dump(mode="json"))
            return result


class GitLabClient:
    """Simulated GitLab merge-request API."""

    def list_merge_requests(self, project: str) -> MergeRequests:
        with span(
            "gitlab list_merge_requests",
            kind="tool",
            input={"project": project, "state": "opened"},
            metadata={"tool": "gitlab list_merge_requests", "provider": "gitlab"},
        ) as tool_span:
            result = MergeRequests(
                project=project,
                query="state=opened",
                items=[
                    MergeRequest(
                        iid="!42",
                        title="Harden refund idempotency keys",
                        state="opened",
                    ),
                    MergeRequest(
                        iid="!51",
                        title="Add typed outbox retry metrics",
                        state="opened",
                    ),
                ],
            )
            tool_span.set_output(result.model_dump(mode="json"))
            return result


class AnsibleClient:
    """Simulated Ansible playbook runner."""

    def run_playbook(self, playbook: str, hosts: str) -> PlayRecap:
        with span(
            "ansible-playbook",
            kind="tool",
            input={"playbook": playbook, "hosts": hosts},
            metadata={"tool": "ansible-playbook", "provider": "ansible"},
        ) as tool_span:
            result = PlayRecap(
                playbook=playbook,
                hosts=hosts,
                ok=4,
                changed=2,
                failed=0,
                unreachable=0,
            )
            tool_span.set_output(result.model_dump(mode="json"))
            return result


class MemoryStore:
    """Per-user report memory populated via the outbox dispatcher."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[str, list[dict[str, Any]]] = {}

    def remember(self, *, user: str, summary: str, session_id: str) -> None:
        with self._lock:
            entries = self._entries.setdefault(user, [])
            entries.append({"session_id": session_id, "summary": summary})
            del entries[:-20]

    def entries(self, user: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._entries.get(user, [])]


class ReplyWriter:
    """Report composer: verified draft plus optional LLM rewrite.

    Guardrail/denial/general replies and restart outcomes always stay
    deterministic. For diagnostic specialist reports, an enabled LLM rewrites
    the verified draft while preserving its facts; on any LLM error the
    deterministic draft is returned unchanged.
    """

    def __init__(self, llm: LLMClient | None = None) -> None:
        self._llm = llm

    def compose(
        self,
        *,
        intent: Any,
        snapshot: K8sSnapshot | None,
        merge_requests: MergeRequests | None,
        recap: PlayRecap | None,
        restart_result: RestartResult | None,
        safety: Any,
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
        intent: Any,
        snapshot: K8sSnapshot | None,
        merge_requests: MergeRequests | None,
        recap: PlayRecap | None,
        restart_result: RestartResult | None,
        safety: Any,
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


__all__ = [
    "AnsibleClient",
    "GitLabClient",
    "K8sClient",
    "MemoryStore",
    "ReplyWriter",
    "USERS",
]
