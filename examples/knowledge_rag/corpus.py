"""Small markdown corpus for the knowledge/RAG example."""

from __future__ import annotations

DEMO_DOCUMENTS: dict[str, str] = {
    "docs/refund.md": """# Refund Policy

Refunds are available within 30 days of delivery for delivered orders.
Shipping fees are refunded only for damaged or incorrect items.

## Manager approval

Refunds above $200 require manager approval before they are issued.
""",
    "docs/runbook.md": """# Kubernetes Runbook

## CrashLoopBackOff

Pods in CrashLoopBackOff usually have a low memory limit or a failing readiness probe.
Inspect events with kubectl describe pod and check the previous container logs.

## Rollout restart

Use kubectl rollout restart deployment/<name> after approval for production changes.
""",
    "docs/onboarding.md": """# Engineering Onboarding

## GitLab

Merge requests are reviewed by at least one code owner before merging.
CI pipelines run lint, types and tests.

## On-call

Escalate customer-impacting incidents in the incidents channel and open an incident doc.
""",
}

__all__ = ["DEMO_DOCUMENTS"]
