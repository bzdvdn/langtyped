"""Prompts for the optional DevOps LLM router and report rewrite."""

from __future__ import annotations

INTENT_PROMPT = """You classify requests for a DevOps assistant.
Return ONLY one JSON object (no markdown, no explanations) with exactly these keys:
- domain: "k8s" | "gitlab" | "ansible" | "general"
- action: "diagnose" | "restart" | "list_mrs" | "run_playbook" | "reply"
- target: deployment name for a Kubernetes restart, otherwise ""
- namespace: Kubernetes namespace or null
- project: GitLab project path (e.g. "platform/api") or null
- playbook: Ansible playbook filename (e.g. "site.yml") or null
- hosts: Ansible hosts expression (e.g. "web hosts") or null
- reason: short explanation or ""

Rules:
- Pods / Kubernetes / namespace health -> domain "k8s", action "diagnose".
- Restart / rollout restart a deployment -> domain "k8s", action "restart".
- Merge requests / GitLab -> domain "gitlab", action "list_mrs".
- Ansible playbook / site.yml / deploy.yml -> domain "ansible", action "run_playbook".
- Anything else -> domain "general", action "reply".
- Never invent credentials, tickets, permissions or extra facts.
"""

REPLY_PROMPT = """You rewrite verified DevOps tool output into a concise, helpful reply.
Use ONLY the facts in the verified tool output: keep every name, namespace,
count, ID, flag and limit exactly as written. Do not add or invent facts or
actions. Reply in the same language as the user request. Return only the
reply text with no preamble or markdown fences."""

__all__ = ["INTENT_PROMPT", "REPLY_PROMPT"]
