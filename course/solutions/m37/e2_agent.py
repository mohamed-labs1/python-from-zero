"""Reference solution for m37-e2: The tool-use loop."""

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


_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return _OPERATORS[type(node.op)](left, right)
    raise ValueError(f"not allowed in a calculation: {type(node).__name__}")


def calculate(expression: str) -> float:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"not a valid expression: {expression!r}") from e
    return _evaluate(tree.body)


def run_tool(name: str, args: dict) -> tuple[str, bool]:
    functions = {
        "calculator": lambda a: calculate(a["expression"]),
        "lookup_module": lambda a: lookup_module(a["module"]),
    }
    if name not in functions:
        return f"Error: unknown tool {name!r}", True
    try:
        return str(functions[name](args)), False
    except Exception as e:  # noqa: BLE001  (every failure goes back to the model)
        return f"Error: {type(e).__name__}: {e}", True


def run_agent(client, question: str, max_turns: int = 6) -> str:
    messages = [{"role": "user", "content": question}]
    for _ in range(max_turns):
        response = client.messages.create(
            model=MODEL, max_tokens=16000, system=SYSTEM, tools=TOOLS, messages=messages
        )
        if response.stop_reason == "end_turn":
            return "\n".join(b.text for b in response.content if b.type == "text")
        if response.stop_reason != "tool_use":
            raise AgentError(f"the model stopped with stop_reason={response.stop_reason!r}")
        messages.append({"role": "assistant", "content": response.content})
        results = []
        for block in response.content:
            if block.type == "tool_use":
                text, is_error = run_tool(block.name, block.input)
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": text,
                        "is_error": is_error,
                    }
                )
        messages.append({"role": "user", "content": results})
    raise AgentError(f"still calling tools after {max_turns} turns")


if __name__ == "__main__":
    import anthropic

    answer = run_agent(
        anthropic.Anthropic(), "What is 2 ** 10 + 7 * 6, and what does module 32 cover?"
    )
    print(answer)
