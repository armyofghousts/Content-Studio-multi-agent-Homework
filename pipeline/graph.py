"""LangGraph workflow for multi-agent article generation."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from pipeline.conditions import (
    route_after_editor,
    route_after_fact_check,
    route_after_final_fact_check,
    route_after_seo,
    route_after_start_agent,
    route_after_writer,
)
from pipeline.nodes import (
    editor_node,
    fact_checker_node,
    final_fact_checker_node,
    mark_cancelled_node,
    mark_failed_node,
    outliner_node,
    researcher_node,
    save_article_node,
    seo_node,
    writer_node,
)
from pipeline.state import PipelineState


def build_graph():
    """Build and compile the article generation graph."""
    builder = StateGraph(PipelineState)

    builder.add_node("researcher", researcher_node)
    builder.add_node("outliner", outliner_node)
    builder.add_node("writer", writer_node)
    builder.add_node("fact_checker", fact_checker_node)
    builder.add_node("editor", editor_node)
    builder.add_node("final_fact_checker", final_fact_checker_node)
    builder.add_node("seo", seo_node)
    builder.add_node("save_article", save_article_node)
    builder.add_node("mark_failed", mark_failed_node)
    builder.add_node("mark_cancelled", mark_cancelled_node)

    builder.add_edge(START, "researcher")
    builder.add_conditional_edges(
        "researcher",
        route_after_start_agent,
        {
            "continue": "outliner",
            "failed": "mark_failed",
            "cancelled": "mark_cancelled",
        },
    )
    builder.add_conditional_edges(
        "outliner",
        route_after_start_agent,
        {
            "continue": "writer",
            "failed": "mark_failed",
            "cancelled": "mark_cancelled",
        },
    )
    builder.add_conditional_edges(
        "writer",
        route_after_writer,
        {
            "continue": "fact_checker",
            "failed": "mark_failed",
            "cancelled": "mark_cancelled",
        },
    )
    builder.add_conditional_edges(
        "fact_checker",
        route_after_fact_check,
        {
            "editor": "editor",
            "revise": "writer",
            "revision_limit": "mark_failed",
            "failed": "mark_failed",
            "cancelled": "mark_cancelled",
        },
    )
    builder.add_conditional_edges(
        "editor",
        route_after_editor,
        {
            "continue": "final_fact_checker",
            "failed": "mark_failed",
            "cancelled": "mark_cancelled",
        },
    )
    builder.add_conditional_edges(
        "final_fact_checker",
        route_after_final_fact_check,
        {
            "seo": "seo",
            "revise": "writer",
            "revision_limit": "mark_failed",
            "failed": "mark_failed",
            "cancelled": "mark_cancelled",
        },
    )
    builder.add_conditional_edges(
        "seo",
        route_after_seo,
        {
            "continue": "save_article",
            "failed": "mark_failed",
            "cancelled": "mark_cancelled",
        },
    )
    builder.add_edge("save_article", END)
    builder.add_edge("mark_failed", END)
    builder.add_edge("mark_cancelled", END)
    return builder.compile()


GRAPH = None


def get_graph():
    global GRAPH
    if GRAPH is None:
        GRAPH = build_graph()
    return GRAPH


def run_pipeline(state: PipelineState) -> PipelineState:
    graph = get_graph()
    result = graph.invoke(state)
    return result
