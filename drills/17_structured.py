"""D-17: structured output with a schema the model must follow.

Run:  python drills/17_structured.py

- JSON mode (response_format={"type": "json_object"}): the output is valid JSON, but any shape. You still validate.
- Strict structured output (a JSON schema with strict=true, which .parse() builds from a Pydantic model): decoding
  is constrained, so the output always matches the schema. Limits: every field required, no extra keys, a subset
  of JSON Schema. The model can still refuse, so check `refusal`.
- Parse with retry: ask for JSON in the prompt, validate with Pydantic, and on failure send the validation error
  back and ask again. Works with any model, but costs extra calls and can still fail.
"""

from typing import Literal

from pydantic import BaseModel, Field

from _llm import CHAT_MODEL, client

GRADER_PROMPT = """You grade whether a retrieved passage helps answer a question.
"relevant" means the passage contains facts needed to answer, not just the same topic.
Give a one-sentence reason that points at the deciding fact or its absence."""


class Grade(BaseModel):
    relevant: bool
    confidence: Literal["low", "medium", "high"]
    reason: str = Field(description="one sentence")


def grade(question: str, passage: str, llm=None) -> Grade:
    llm = llm or client()
    completion = llm.chat.completions.parse(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": GRADER_PROMPT},
            {"role": "user", "content": f"<question>{question}</question>\n<passage>{passage}</passage>"},
        ],
        response_format=Grade,
    )
    message = completion.choices[0].message
    if message.refusal:
        raise RuntimeError(f"model refused: {message.refusal}")
    return message.parsed


if __name__ == "__main__":
    question = "Why did checkout pods restart?"
    for passage in ("checkout pods were OOMKilled after release 2.3", "the cafeteria menu changes on Mondays"):
        print(grade(question, passage).model_dump())
