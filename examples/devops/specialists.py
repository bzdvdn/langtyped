"""Typed specialist nodes for the DevOps assistant graph."""

from __future__ import annotations

from langtyped import ask
from langtyped.outbox import Outbox

from .clients import AnsibleClient, GitLabClient, K8sClient
from .models import (
    ApprovalDecision,
    ApprovalRequest,
    ChatReply,
    ClarifyAnswer,
    ClarifyRequest,
    Intent,
    K8sSnapshot,
    MergeRequests,
    OpsContext,
    PlayRecap,
    RestartResult,
    UserMsg,
)
from .progress import announce
from .replies import ReplyWriter


def k8s_diagnose(intent: Intent, k8s: K8sClient) -> K8sSnapshot:
    namespace = intent.namespace
    if not namespace:
        answer = ask(
            ClarifyRequest(
                question=(
                    "Which Kubernetes namespace should I inspect? "
                    "(for example production, staging or default)"
                )
            ),
            response_model=ClarifyAnswer,
            kind="clarify",
        )
        namespace = answer.text.strip() or "default"
    announce("k8s", f"Inspecting pods in namespace {namespace}…")
    return k8s.get_pods(namespace)


def k8s_restart(intent: Intent, k8s: K8sClient) -> RestartResult:
    deployment = intent.target or "api"
    namespace = intent.namespace or "default"
    announce("approval", f"Waiting for approval to restart {deployment}…")
    decision = ask(
        ApprovalRequest(
            title=f"Restart deployment {deployment} in {namespace}?",
            detail=(
                "This is a destructive production action. Approve only if the "
                "change is covered by the change ticket."
            ),
        ),
        response_model=ApprovalDecision,
        kind="approval",
    )
    if not decision.approved:
        note = f" Note: {decision.note}" if decision.note else ""
        return RestartResult(
            deployment=deployment,
            namespace=namespace,
            status="declined",
            message=(
                f"Restart of deployment {deployment} in {namespace} was declined.{note}"
            ),
        )
    announce("restart", f"Restarting deployment {deployment}…")
    return k8s.restart(deployment, namespace)


def gitlab_list(intent: Intent, gitlab: GitLabClient) -> MergeRequests:
    project = intent.project
    if not project:
        answer = ask(
            ClarifyRequest(
                question="Which GitLab project should I inspect? (e.g. platform/api)"
            ),
            response_model=ClarifyAnswer,
            kind="clarify",
        )
        project = answer.text.strip() or "platform/api"
    announce("gitlab", f"Listing merge requests in {project}…")
    return gitlab.list_merge_requests(project)


def ansible_run(intent: Intent, ansible: AnsibleClient) -> PlayRecap:
    playbook = intent.playbook or "site.yml"
    hosts = intent.hosts
    if not hosts:
        answer = ask(
            ClarifyRequest(
                question="Which hosts should I run the playbook on? (e.g. web hosts)"
            ),
            response_model=ClarifyAnswer,
            kind="clarify",
        )
        hosts = answer.text.strip() or "web hosts"
    announce("ansible", f"Running {playbook} on {hosts}…")
    return ansible.run_playbook(playbook, hosts)


def _remember_reply(
    reply: ChatReply,
    *,
    message: UserMsg,
    ctx: OpsContext,
    outbox: Outbox,
) -> ChatReply:
    outbox.act(
        "remember",
        key=f"remember:{ctx.user.username}:{message.session_id}:{message.turn_id}",
        payload={
            "user": ctx.user.username,
            "session_id": message.session_id,
            "summary": reply.text[:240],
        },
    )
    return reply


def respond_k8s(
    intent: Intent,
    message: UserMsg,
    k8s_snapshot: K8sSnapshot,
    writer: ReplyWriter,
    ctx: OpsContext,
    outbox: Outbox,
) -> ChatReply:
    announce("reply", "Composing Kubernetes report…")
    return _remember_reply(
        writer.k8s_report(
            k8s_snapshot,
            intent=intent,
            user_text=message.text,
        ),
        message=message,
        ctx=ctx,
        outbox=outbox,
    )


def respond_restart(
    message: UserMsg,
    restart_result: RestartResult,
    writer: ReplyWriter,
    ctx: OpsContext,
    outbox: Outbox,
) -> ChatReply:
    announce("reply", "Composing restart report…")
    return _remember_reply(
        writer.restart_report(restart_result),
        message=message,
        ctx=ctx,
        outbox=outbox,
    )


def respond_gitlab(
    intent: Intent,
    message: UserMsg,
    merge_requests: MergeRequests,
    writer: ReplyWriter,
    ctx: OpsContext,
    outbox: Outbox,
) -> ChatReply:
    announce("reply", "Composing GitLab report…")
    return _remember_reply(
        writer.gitlab_report(
            merge_requests,
            intent=intent,
            user_text=message.text,
        ),
        message=message,
        ctx=ctx,
        outbox=outbox,
    )


def respond_ansible(
    intent: Intent,
    message: UserMsg,
    play_recap: PlayRecap,
    writer: ReplyWriter,
    ctx: OpsContext,
    outbox: Outbox,
) -> ChatReply:
    announce("reply", "Composing Ansible report…")
    return _remember_reply(
        writer.ansible_report(
            play_recap,
            intent=intent,
            user_text=message.text,
        ),
        message=message,
        ctx=ctx,
        outbox=outbox,
    )


def respond_direct(
    intent: Intent,
    message: UserMsg,
    writer: ReplyWriter,
    ctx: OpsContext,
    outbox: Outbox,
) -> ChatReply:
    announce("reply", "Composing direct reply…")
    return _remember_reply(
        writer.direct_reply(intent),
        message=message,
        ctx=ctx,
        outbox=outbox,
    )


__all__ = [
    "ansible_run",
    "gitlab_list",
    "k8s_diagnose",
    "k8s_restart",
    "respond_ansible",
    "respond_direct",
    "respond_gitlab",
    "respond_k8s",
    "respond_restart",
]
