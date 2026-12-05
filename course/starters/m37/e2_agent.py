"""Exercise m37-e2: The tool-use loop

Language models can't calculate reliably or know your private data, but they can ask *you* to
run a tool and use the result. With tool use, you describe your tools to Claude as JSON schemas
(`TOOLS` below). When Claude wants one, its response stops with `stop_reason == "tool_use"` and
contains `tool_use` blocks naming the tool and its input. Your code runs the tool and sends back
`tool_result` blocks, and Claude continues. Write that loop.

1. `calculate(expression)` evaluates arithmetic **safely**. Never use `eval()` on text a model
   wrote: `eval("__import__('os').remove('notes.txt')")` would run. Parse it with
   `ast.parse(expression, mode="eval")` and walk the tree yourself, allowing only numbers
   (`ast.Constant` holding an int or float), the operators + - * / ** (`ast.BinOp`) and unary
   minus and plus (`ast.UnaryOp`). Anything else (names, calls, attributes, strings) raises
   `ValueError`. So does an exponent above 1000, or `9 ** 9 ** 9` would freeze your program.
2. `run_tool(name, args)` runs one tool and returns `(text, is_error)`. `calculator` takes
   `{"expression": ...}` and `lookup_module` takes `{"module": ...}`; return `str()` of the result
   and `False`. If the tool doesn't exist, or raises any exception (bad input, division by zero,
   an unknown module), return `"Error: "` followed by `TypeName: message` and `True`, so
   Claude can see what went wrong and try again.
3. `run_agent(client, question, max_turns=6)` answers a question:
   - start `messages` with the user's question, and call
     `client.messages.create(model=MODEL, max_tokens=16000, system=SYSTEM, tools=TOOLS, messages=messages)`;
   - if `response.stop_reason == "tool_use"`: append `{"role": "assistant", "content": response.content}`
     (the whole content list, unchanged), run **every** `tool_use` block in it, and append **one**
     user message whose content is a list of `tool_result` blocks, one per call, in order:
     `{"type": "tool_result", "tool_use_id": block.id, "content": text, "is_error": is_error}`;
     then call the model again;
   - if `response.stop_reason == "end_turn"`: return the text of the response's `text` blocks
     joined with newlines (skip other block types, such as `thinking`);
   - on any other stop reason (such as `"max_tokens"` or `"refusal"`), raise `AgentError`;
   - if the model is still asking for tools after `max_turns` calls, raise `AgentError`.

The checks use a fake client that behaves like the real one, so you don't need an API key. To
try the real thing, sign in (Module 37, Lesson 1 explains how) and run this file.

Check your work:  uv run pfz check m37-e2
"""

import ast
import operator

MODEL = "claude-opus-5-5"

SYSTEM = (
    "You are the teaching assistant for the Python from Zero course. Use the calculator tool for "
    "any arithmetic, and the lookup_module tool to find out what a module of the course covers. "
    "Answer in a sentence or two."
)

TOOLS = [
    {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression using + - * / ** and parentheses, "
        "for example (2 + 3) * 4. Use it for every calculation.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "The expression to evaluate."}
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
    {
        "name": "lookup_module",
        "description": "Look up what a module of Part 4 of the course covers, by its number (29 to 37).",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "module": {"type": "integer", "description": "The module number, 29 to 37."}
            },
            "required": ["module"],
            "additionalProperties": False,
        },
    },
]

MODULES = {
    29: "Your developer workstation: the terminal, uv, Git, GitHub and VS Code.",
    30: "Performance and concurrency: profiling, threads, processes and asyncio.",
    31: "HTTP and web APIs: resilient clients with httpx, and APIs with FastAPI.",
    32: "Databases and SQL: SQLite, SQLAlchemy and PostgreSQL.",
    33: "Shipping software: configuration, logging, Docker and CI.",
    34: "PyTorch fundamentals: tensors, autograd and training loops.",
    35: "Convolutional networks and computer vision.",
    36: "Transformers: building and training a GPT.",
    37: "Working with large language models: the Claude API, RAG, tool use and evaluation.",
}


def lookup_module(module: int) -> str:
    if module not in MODULES:
        raise KeyError(f"there is no module {module} in Part 4")
    return MODULES[module]


class AgentError(Exception):
    pass


def calculate(expression: str) -> float:
    raise NotImplementedError("write calculate")


def run_tool(name: str, args: dict) -> tuple[str, bool]:
    raise NotImplementedError("write run_tool")


def run_agent(client, question: str, max_turns: int = 6) -> str:
    raise NotImplementedError("write run_agent")


if __name__ == "__main__":
    import anthropic

    answer = run_agent(
        anthropic.Anthropic(), "What is 2 ** 10 + 7 * 6, and what does module 32 cover?"
    )
    print(answer)
