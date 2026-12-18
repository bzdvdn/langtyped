"""Typed LangGraph workflow for the DevOps ops assistant example."""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START

from fast_assistant import (
    Outbox,
    OutboxAction,
    TypedGraph,
    ask,
    bounded_provenance_reducer,
    emit,
    outbox_reducer,
    typed_router,
)

from .llm import LLMClient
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
    SafetyVerdict,
    StageEvent,
    UserMsg,
)
from .services import (
    AnsibleClient,
    GitLabClient,
    K8sClient,
    MemoryStore,
    ReplyWriter,
)

_DESTRUCTIVE = re.compile(
    r"\b(restart|delete|drop|scale\s+down|rollout\s+restart)\b", re.I
)
_PROD = re.compile(r"\b(prod|production)\b", re.I)
_TICKET = re.compile(r"\bCHG-\d+\b", re.I)
_CHG_REASON = (
    "destructive changes to production require a CHG-… change "
    "ticket (for example CHG-2048)"
)


class OpsState(TypedDict, total=False):
    message: UserMsg
    safety: SafetyVerdict
    intent: Intent
    k8s_snapshot: K8sSnapshot
    merge_requests: MergeRequests
    play_recap: PlayRecap
    restart_result: RestartResult
    reply: ChatReply
    __fast_assistant_provenance__: Annotated[
        list[dict[str, Any]], bounded_provenance_reducer(30)
    ]
    __fast_assistant_outbox__: Annotated[list[OutboxAction], outbox_reducer]


def _stage(stage: str, label: str) -> None:
    emit(StageEvent(stage=stage, label=label))


def check_safety(message: UserMsg) -> SafetyVerdict:
    _stage("guardrail", "Checking change policy…")
    text = message.text
    if _DESTRUCTIVE.search(text) and _PROD.search(text) and not _TICKET.search(text):
        return SafetyVerdict(allowed=False, reason=_CHG_REASON)
    return SafetyVerdict(allowed=True)


def _route_by_rules(text: str) -> Intent:
    """Deterministic keyword router (also the offline fallback)."""
    lower = text.lower()

    if re.search(
        r"\b(pod|pods|crashloop|crashlooping|kubernetes|k8s|deployment|"
        r"restart|namespace|kubectl)\b",
        lower,
    ):
        restart = re.search(r"\b(?:rollout\s+)?restart\b", lower) is not None
        if restart:
            deployment_match = re.search(
                r"(?:rollout\s+restart|restart)\s+(?:deployment\s+)?"
                r"([a-z0-9][a-z0-9-]*)",
                lower,
            )
            namespace_match = re.search(
                r"\b(?:in|namespace|ns)\s+([a-z0-9][a-z0-9-]*)", lower
            )
            return Intent(
                domain="k8s",
                action="restart",
                target=deployment_match.group(1)
                if deployment_match is not None
                else "api",
                namespace=namespace_match.group(1)
                if namespace_match is not None
                else "default",
            )
        namespace_match = re.search(r"\b(?:namespace|ns)\s+([a-z0-9][a-z0-9-]*)", lower)
        return Intent(
            domain="k8s",
            action="diagnose",
            namespace=namespace_match.group(1) if namespace_match is not None else None,
        )

    if re.search(r"\b(merge requests?|mrs?|gitlab)\b", lower):
        project_match = re.search(r"\b([a-z0-9_.-]+/[a-z0-9_.-]+)\b", text, re.I)
        return Intent(
            domain="gitlab",
            action="list_mrs",
            project=project_match.group(1) if project_match is not None else None,
        )

    if re.search(r"\b(ansible|playbook|play recap|site\.ya?ml|deploy\.ya?ml)\b", lower):
        playbook_match = re.search(r"\b([\w.-]+\.ya?ml)\b", lower)
        hosts_match = re.search(r"\bon\s+(.+?)(?:\s+with\s+chg-\d+)?$", lower)
        return Intent(
            domain="ansible",
            action="run_playbook",
            playbook=playbook_match.group(1) if playbook_match is not None else None,
            hosts=hosts_match.group(1).strip() if hosts_match is not None else None,
        )

    return Intent(
        domain="general",
        action="reply",
        reason="Ask about Kubernetes pods, GitLab merge requests or Ansible playbooks.",
    )


def _authorize_intent(intent: Intent, ctx: OpsContext) -> Intent:
    """Apply deterministic RBAC after either rule or LLM classification."""
    if (
        intent.domain == "k8s"
        and intent.action == "restart"
        and not ctx.user.can("k8s:restart")
    ):
        return Intent(
            domain="denied",
            action="reply",
            reason=(
                f"user {ctx.user.username!r} ({ctx.user.role}) cannot "
                "restart deployments"
            ),
        )
    if (
        intent.domain == "k8s"
        and intent.action == "diagnose"
        and not ctx.user.can("k8s:read")
    ):
        return Intent(domain="denied", reason="missing k8s:read capability")
    elif intent.domain == "gitlab" and not ctx.user.can("gitlab:read"):
        return Intent(domain="denied", reason="missing gitlab:read capability")
    elif intent.domain == "ansible" and not ctx.user.can("ansible:run"):
        return Intent(
            domain="denied",
            action="reply",
            reason=(
                f"user {ctx.user.username!r} ({ctx.user.role}) cannot run "
                "Ansible playbooks"
            ),
        )
    return intent


def route(
    message: UserMsg,
    safety: SafetyVerdict,
    ctx: OpsContext,
    llm: LLMClient,
) -> Intent:
    _stage("route", "Routing request to a specialist…")
    if not safety.allowed:
        return Intent(domain="blocked", action="reply", reason=safety.reason)
    intent = _route_by_rules(message.text)
    if intent.domain == "general":
        llm_intent = llm.classify_intent(message.text)
        if llm_intent is not None:
            intent = llm_intent
    if (
        intent.domain == "k8s"
        and intent.action == "restart"
        and (intent.namespace or "").lower() in {"prod", "production"}
        and not _TICKET.search(message.text)
    ):
        return Intent(domain="blocked", action="reply", reason=_CHG_REASON)
    return _authorize_intent(intent, ctx)


@typed_router(state_schema=OpsState)
def pick_branch(
    intent: Intent,
) -> Literal["k8s_diagnose", "k8s_restart", "gitlab_list", "ansible_run", "respond"]:
    if intent.domain == "k8s":
        return "k8s_diagnose" if intent.action == "diagnose" else "k8s_restart"
    if intent.domain == "gitlab":
        return "gitlab_list"
    if intent.domain == "ansible":
        return "ansible_run"
    return "respond"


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
    _stage("k8s", f"Inspecting pods in namespace {namespace}…")
    return k8s.get_pods(namespace)


def k8s_restart(intent: Intent, k8s: K8sClient) -> RestartResult:
    deployment = intent.target or "api"
    namespace = intent.namespace or "default"
    _stage("approval", f"Waiting for approval to restart {deployment}…")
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
    _stage("restart", f"Restarting deployment {deployment}…")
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
    _stage("gitlab", f"Listing merge requests in {project}…")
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
    _stage("ansible", f"Running {playbook} on {hosts}…")
    return ansible.run_playbook(playbook, hosts)


def respond(
    message: UserMsg,
    safety: SafetyVerdict,
    intent: Intent,
    k8s_snapshot: K8sSnapshot | None,
    merge_requests: MergeRequests | None,
    play_recap: PlayRecap | None,
    restart_result: RestartResult | None,
    writer: ReplyWriter,
    ctx: OpsContext,
    outbox: Outbox,
) -> ChatReply:
    _stage("reply", "Composing report…")
    text = writer.compose(
        intent=intent,
        snapshot=k8s_snapshot,
        merge_requests=merge_requests,
        recap=play_recap,
        restart_result=restart_result,
        safety=safety,
        user_text=message.text,
    )
    outbox.act(
        "remember",
        key=f"remember:{ctx.user.username}:{message.session_id}:{message.turn_id}",
        payload={
            "user": ctx.user.username,
            "session_id": message.session_id,
            "summary": text[:240],
        },
    )
    return ChatReply(
        text=text,
        kind="report"
        if intent.domain not in {"blocked", "denied", "general"}
        else intent.domain,
    )


def build_ops_typed_graph(
    memory: MemoryStore,
    llm: LLMClient | None = None,
) -> TypedGraph:
    llm_client = llm if llm is not None else LLMClient(None)
    graph = TypedGraph(
        OpsState,
        context_schema=OpsContext,
        resources={
            K8sClient: K8sClient(),
            GitLabClient: GitLabClient(),
            AnsibleClient: AnsibleClient(),
            LLMClient: llm_client,
            ReplyWriter: ReplyWriter(llm_client),
        },
    )

    def remember(action: OutboxAction) -> None:
        payload = action.payload
        if isinstance(payload, dict):
            memory.remember(
                user=str(payload.get("user", "")),
                summary=str(payload.get("summary", "")),
                session_id=str(payload.get("session_id", "")),
            )

    graph.register_dispatcher("remember", remember)
    graph.typed_node(check_safety)
    graph.typed_node(route)
    graph.typed_node(k8s_diagnose)
    graph.typed_node(k8s_restart)
    graph.typed_node(gitlab_list)
    graph.typed_node(ansible_run)
    graph.typed_node(respond)
    graph.add_edge(START, "check_safety")
    graph.add_edge("check_safety", "route")
    graph.add_conditional_edges("route", pick_branch)
    for node in ("k8s_diagnose", "k8s_restart", "gitlab_list", "ansible_run"):
        graph.add_edge(node, "respond")
    graph.add_edge("respond", END)
    return graph
