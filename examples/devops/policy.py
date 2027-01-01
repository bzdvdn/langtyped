"""Demo identities and authorization policy for the DevOps example.

``X-User`` is demo authentication, not proof of identity: anyone can claim it.
A real app resolves the user from a verified session/JWT and keeps the same
capability checks. This module is deliberately pure policy — no clients,
storage, providers or graph wiring.
"""

from __future__ import annotations

from collections.abc import Mapping

from .models import Intent, OpsUser

ROLE_CAPABILITIES: dict[str, set[str]] = {
    "admin": {"*"},
    "analyst": {"k8s:read", "gitlab:read"},
}

USERS: dict[str, OpsUser] = {
    "admin1": OpsUser(username="admin1", role="admin"),
    "admin2": OpsUser(username="admin2", role="analyst"),
}


def can(user: OpsUser, capability: str) -> bool:
    """Whether ``user`` has ``capability`` according to the demo policy."""
    capabilities = ROLE_CAPABILITIES.get(user.role, set())
    return "*" in capabilities or capability in capabilities


def get_user(username: str) -> OpsUser:
    try:
        return USERS[username]
    except KeyError as exc:
        raise KeyError(f"unknown devops user {username!r}") from exc


def user_from_request(request: Mapping[str, object] | None) -> str | None:
    user = (request or {}).get("user", "admin1")
    return str(user) if isinstance(user, str) and user in USERS else None


def authorize_intent(intent: Intent, user: OpsUser) -> Intent:
    """Apply deterministic RBAC after either rule or LLM classification."""
    if (
        intent.domain == "k8s"
        and intent.action == "restart"
        and not can(user, "k8s:restart")
    ):
        return Intent(
            domain="denied",
            action="reply",
            reason=(f"user {user.username!r} ({user.role}) cannot restart deployments"),
        )
    if (
        intent.domain == "k8s"
        and intent.action == "diagnose"
        and not can(user, "k8s:read")
    ):
        return Intent(domain="denied", reason="missing k8s:read capability")
    if intent.domain == "gitlab" and not can(user, "gitlab:read"):
        return Intent(domain="denied", reason="missing gitlab:read capability")
    if intent.domain == "ansible" and not can(user, "ansible:run"):
        return Intent(
            domain="denied",
            action="reply",
            reason=(
                f"user {user.username!r} ({user.role}) cannot run Ansible playbooks"
            ),
        )
    return intent


__all__ = [
    "ROLE_CAPABILITIES",
    "USERS",
    "authorize_intent",
    "can",
    "get_user",
    "user_from_request",
]
