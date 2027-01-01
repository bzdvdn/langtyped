"""Typed LangGraph wiring for the DevOps ops assistant example."""

from __future__ import annotations

from langgraph.graph import END, START

from langtyped import TypedGraph

from .clients import AnsibleClient, GitLabClient, K8sClient
from .llm import LLMClient
from .memory import MemoryStore, remember_dispatcher
from .models import OpsContext
from .replies import ReplyWriter
from .routing import check_safety, pick_branch, route
from .specialists import (
    ansible_run,
    gitlab_list,
    k8s_diagnose,
    k8s_restart,
    respond_ansible,
    respond_direct,
    respond_gitlab,
    respond_k8s,
    respond_restart,
)
from .state import OpsState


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
    graph.register_dispatcher("remember", remember_dispatcher(memory))
    for node in (
        check_safety,
        route,
        k8s_diagnose,
        k8s_restart,
        gitlab_list,
        ansible_run,
        respond_k8s,
        respond_restart,
        respond_gitlab,
        respond_ansible,
        respond_direct,
    ):
        graph.typed_node(node)
    graph.add_edge(START, "check_safety")
    graph.add_edge("check_safety", "route")
    graph.add_conditional_edges("route", pick_branch)
    graph.add_edge("k8s_diagnose", "respond_k8s")
    graph.add_edge("k8s_restart", "respond_restart")
    graph.add_edge("gitlab_list", "respond_gitlab")
    graph.add_edge("ansible_run", "respond_ansible")
    for terminal in (
        "respond_k8s",
        "respond_restart",
        "respond_gitlab",
        "respond_ansible",
        "respond_direct",
    ):
        graph.add_edge(terminal, END)
    return graph


__all__ = ["OpsState", "build_ops_typed_graph"]
