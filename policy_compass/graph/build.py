"""StateGraph 装配。流转图见设计文档 5.2。"""

from langgraph.graph import END, StateGraph

from policy_compass.graph.nodes import MAX_REWRITES, make_nodes
from policy_compass.graph.state import GraphState


def build_graph(retriever, llm):
    nodes = make_nodes(retriever, llm)
    g = StateGraph(GraphState)
    for name, fn in nodes.items():
        g.add_node(name, fn)
    g.set_entry_point("route")

    g.add_conditional_edges(
        "route",
        lambda s: s["intent"],
        {"qa": "retrieve", "compare": "retrieve", "clarify": "clarify", "chitchat": "chitchat"},
    )
    g.add_edge("clarify", END)
    g.add_edge("chitchat", END)

    def after_retrieve(s):
        return "generate" if s["intent"] == "compare" else "grade"  # 对比路径跳过评分

    g.add_conditional_edges("retrieve", after_retrieve, {"generate": "generate", "grade": "grade"})

    def after_grade(s):
        if s["grade"] == "sufficient":
            return "generate"
        return "rewrite" if s["rewrite_count"] < MAX_REWRITES else "refuse"

    g.add_conditional_edges(
        "grade", after_grade, {"generate": "generate", "rewrite": "rewrite", "refuse": "refuse"}
    )
    g.add_edge("rewrite", "retrieve")
    g.add_edge("refuse", END)

    g.add_edge("generate", "verify")

    def after_verify(s):
        if s["verify_result"] == "pass":
            return END
        return "degrade" if s.get("regenerated") else "mark_regenerated"

    g.add_conditional_edges(
        "verify",
        after_verify,
        {END: END, "degrade": "degrade", "mark_regenerated": "mark_regenerated"},
    )
    g.add_edge("mark_regenerated", "generate")
    g.add_edge("degrade", END)
    return g.compile()
