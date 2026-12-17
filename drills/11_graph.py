"""D-11: corrective RAG as a LangGraph StateGraph.

    START -> retrieve -> (grade) -> answer -> END
                 ^          |
                 |          v
                 +------ rewrite      (at most max_rewrites times)

Run:  python drills/11_graph.py
"""

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph


class RagState(TypedDict, total=False):
    question: str
    docs: list[str]
    answer: str
    rewrites: int
    trace: Annotated[list[str], operator.add]


def build_graph(retrieve, grade, rewrite, answer, max_rewrites: int = 2):
    def retrieve_node(state: RagState) -> dict:
        return {"docs": retrieve(state["question"]), "trace": [f"retrieve: {state['question']}"]}

    def rewrite_node(state: RagState) -> dict:
        better = rewrite(state["question"])
        return {"question": better, "rewrites": state.get("rewrites", 0) + 1, "trace": [f"rewrite -> {better}"]}

    def answer_node(state: RagState) -> dict:
        return {"answer": answer(state["question"], state["docs"]), "trace": ["answer"]}

    def route_after_retrieve(state: RagState) -> str:
        if grade(state["question"], state["docs"]):
            return "answer"
        if state.get("rewrites", 0) >= max_rewrites:
            return "answer"
        return "rewrite"

    graph = StateGraph(RagState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("answer", answer_node)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", route_after_retrieve, ["answer", "rewrite"])
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("answer", END)
    return graph.compile()


if __name__ == "__main__":
    corpus = {"checkout": ["checkout pods were OOMKilled after release 2.3"]}

    def retrieve(question):
        return [doc for key, docs in corpus.items() if key in question.lower() for doc in docs]

    def grade(question, docs):
        return bool(docs)

    def rewrite(question):
        return question.replace("payment page", "checkout")

    def answer(question, docs):
        return f"Based on {len(docs)} doc(s): {docs[0]}" if docs else "I don't know."

    graph = build_graph(retrieve, grade, rewrite, answer)
    print(graph.get_graph().draw_mermaid())
    for question in ("why did checkout crash?", "why did the payment page crash?", "what is the wifi password?"):
        path = [node for update in graph.stream({"question": question}, stream_mode="updates") for node in update]
        result = graph.invoke({"question": question})
        print(f"\n{question}\n  path:  {' -> '.join(path)}\n  trace: {result['trace']}\n  answer: {result['answer']}")
