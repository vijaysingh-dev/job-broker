import argparse
import sys
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def stream_output(query, model):
    client = OpenAI()
    start = time.monotonic()
    stream = client.responses.create(
        model=model,
        input=[{"role": "user", "content": query}],
        stream=True,
    )

    ttft, usage = None, None
    try:
        for event in stream:
            if event.type == "response.output_text.delta":
                if ttft is None:
                    ttft = time.monotonic() - start
                print(event.delta, end="", flush=True)
            elif event.type == "response.completed":
                usage = event.response.usage
    except KeyboardInterrupt:
        print("\n[interrupted]", file=sys.stderr)
    finally:
        stream.close()
    total_time = time.monotonic() - start

    print()
    print(f"Time to first token: {ttft:.3f}s" if ttft is not None else "Time to first token: n/a")
    print(f"Total time: {total_time:.3f}s")
    if usage:
        print(
            f"Tokens: input={usage.input_tokens} output={usage.output_tokens} "
            f"(reasoning={usage.output_tokens_details.reasoning_tokens}) total={usage.total_tokens}"
        )
    else:
        print("Tokens: unavailable (stream did not complete)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--model", default="gpt-4o")
    args = parser.parse_args()

    stream_output(args.query.strip(), args.model)
