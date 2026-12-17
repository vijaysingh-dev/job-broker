"""D-14: a tool-calling loop by hand (Chat Completions API).

Run:  python drills/14_tools.py

The loop: send the messages and tool schemas -> if the model asks for tools, run every requested call (there can be
several in one turn), append one "tool" message per call with the matching tool_call_id -> repeat until the model
answers in plain text or the step limit is hit.
"""

import json
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from _llm import CHAT_MODEL, client

DOCS = {
    "checkout": "checkout pods restarted with OOMKilled after the 2.3 release",
    "deploy": "deploys go through Argo CD; roll back with argocd app rollback",
}


def get_time(timezone: str) -> str:
    try:
        return datetime.now(ZoneInfo(timezone)).isoformat(timespec="seconds")
    except ZoneInfoNotFoundError:
        raise ValueError(f"unknown timezone {timezone!r}") from None


def search_docs(query: str, k: int = 3) -> list[str]:
    return [text for key, text in DOCS.items() if key in query.lower()][:k]


TOOLS = {"get_time": get_time, "search_docs": search_docs}

SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Current date and time in a timezone.",
            "parameters": {
                "type": "object",
                "properties": {"timezone": {"type": "string", "description": "IANA name, e.g. Europe/Berlin"}},
                "required": ["timezone"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search runbooks and incident notes about our services.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "k": {"type": "integer", "description": "max results, 1-10"},
                },
                "required": ["query", "k"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
]


def execute(name: str, raw_arguments: str) -> str:
    tool = TOOLS.get(name)
    if tool is None:
        return json.dumps({"error": f"unknown tool {name!r}"})
    try:
        arguments = json.loads(raw_arguments or "{}")
        return json.dumps({"result": tool(**arguments)})
    except Exception as exc:
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"})


def run_agent(question: str, max_steps: int = 5, llm=None, verbose: bool = True) -> str:
    llm = llm or client()
    messages = [
        {"role": "system", "content": "You are an SRE assistant. Use tools when they help; answer briefly."},
        {"role": "user", "content": question},
    ]
    for _ in range(max_steps):
        response = llm.chat.completions.create(model=CHAT_MODEL, messages=messages, tools=SCHEMAS)
        message = response.choices[0].message
        if not message.tool_calls:
            return message.content
        messages.append(
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [call.model_dump() for call in message.tool_calls],
            }
        )
        for call in message.tool_calls:
            output = execute(call.function.name, call.function.arguments)
            if verbose:
                print(f"  tool {call.function.name}({call.function.arguments}) -> {output}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
    return "Stopped: step limit reached before a final answer."


if __name__ == "__main__":
    for question in (
        "What is 17 * 3?",
        "Why did checkout crash last time?",
        "What time is it in Berlin, and how do we roll back a deploy?",
    ):
        print(f"\nQ: {question}")
        print(f"A: {run_agent(question)}")
