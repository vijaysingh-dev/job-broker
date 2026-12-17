"""D-12: checkpointer, threads and a human approval step.

Run:  python drills/12_checkpointer.py chat A "hi, I'm Vijay"     (run again, it remembers: state is in SQLite)
      python drills/12_checkpointer.py chat A "what's my name?"
      python drills/12_checkpointer.py chat B "what's my name?"    (different thread, no memory)
      python drills/12_checkpointer.py history A
      python drills/12_checkpointer.py approve "restart checkout pods"

A checkpoint is a snapshot of the whole graph state after one step (a "super-step"), saved under the thread id,
together with which nodes run next, any pending writes and interrupts, and metadata (step number, source, parent
checkpoint). That's what makes resume, time travel and human-in-the-loop possible.
"""

import sqlite3
import sys
from typing import TypedDict

from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command, interrupt

DB = "drills/checkpoints.sqlite"


def build_chat_graph(reply, checkpointer):
    def chat(state: MessagesState) -> dict:
        return {"messages": [("ai", reply(state["messages"]))]}

    graph = StateGraph(MessagesState)
    graph.add_node("chat", chat)
    graph.add_edge(START, "chat")
    graph.add_edge("chat", END)
    return graph.compile(checkpointer=checkpointer)


class ApprovalState(TypedDict, total=False):
    action: str
    status: str


def build_approval_graph(checkpointer):
    def ask_human(state: ApprovalState) -> Command:
        approved = interrupt({"question": "Approve this action?", "action": state["action"]})
        return Command(goto="execute" if approved else "cancel")

    def execute(state: ApprovalState) -> dict:
        return {"status": "done"}

    def cancel(state: ApprovalState) -> dict:
        return {"status": "rejected"}

    graph = StateGraph(ApprovalState)
    graph.add_node("ask_human", ask_human, destinations=("execute", "cancel"))
    graph.add_node("execute", execute)
    graph.add_node("cancel", cancel)
    graph.add_edge(START, "ask_human")
    graph.add_edge("execute", END)
    graph.add_edge("cancel", END)
    return graph.compile(checkpointer=checkpointer)


def llm_reply(messages) -> str:
    from _llm import CHAT_MODEL, client

    roles = {"human": "user", "ai": "assistant", "system": "system"}
    history = [{"role": roles[m.type], "content": m.content} for m in messages]
    response = client().chat.completions.create(model=CHAT_MODEL, messages=history)
    return response.choices[0].message.content


if __name__ == "__main__":
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.checkpoint.sqlite import SqliteSaver

    command = sys.argv[1]
    if command in ("chat", "history"):
        conn = sqlite3.connect(DB, check_same_thread=False)
        graph = build_chat_graph(llm_reply, SqliteSaver(conn))
        config = {"configurable": {"thread_id": sys.argv[2]}}
        if command == "chat":
            result = graph.invoke({"messages": [("user", sys.argv[3])]}, config)
            print(result["messages"][-1].content)
        else:
            for snapshot in graph.get_state_history(config):
                step = snapshot.metadata.get("step")
                print(f"step {step}: {len(snapshot.values.get('messages', []))} messages, next={snapshot.next}")
    elif command == "approve":
        graph = build_approval_graph(InMemorySaver())
        config = {"configurable": {"thread_id": "approval-1"}}
        result = graph.invoke({"action": sys.argv[2]}, config)
        print("paused with:", result["__interrupt__"][0].value)
        answer = input("approve? [y/N] ").strip().lower() == "y"
        print(graph.invoke(Command(resume=answer), config))
