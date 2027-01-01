"""Simulated Kubernetes, GitLab and Ansible clients.

Nothing here touches a real cluster or service: each client is a deterministic
in-memory stand-in traced as a ``tool`` span, so it can be swapped for a real
adapter without changing the graph or node contracts.
"""

from __future__ import annotations

from langtyped import span

from .models import (
    K8sSnapshot,
    MergeRequest,
    MergeRequests,
    PlayRecap,
    PodState,
    RestartResult,
)


class K8sClient:
    """Simulated ``kubectl`` client."""

    def get_pods(self, namespace: str) -> K8sSnapshot:
        with span(
            "kubectl get pods",
            kind="tool",
            input={"namespace": namespace},
            metadata={"tool": "kubectl get pods", "provider": "kubernetes"},
        ) as tool_span:
            if namespace.lower() in {"prod", "production"}:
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


__all__ = ["AnsibleClient", "GitLabClient", "K8sClient"]
