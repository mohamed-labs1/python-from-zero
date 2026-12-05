import copy
import time
from types import SimpleNamespace as NS

import pytest

from pfz.testing import load

ex = load("m37.e2_agent")


def text(t):
    return NS(type="text", text=t)


def thinking():
    return NS(type="thinking", thinking="", signature="sig")


def tool(id_, name, input_):
    return NS(type="tool_use", id=id_, name=name, input=input_)


def response(stop_reason, *blocks):
    return NS(stop_reason=stop_reason, content=list(blocks))


class FakeClient:
    """Behaves like anthropic.Anthropic() for messages.create, replaying scripted responses."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls: list[dict] = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))  # a snapshot: the caller keeps changing its list
        return self.responses.pop(0)


@pytest.mark.parametrize(
    "expression,value",
    [
        ("2 + 3 * 4", 14),
        ("(2 + 3) * 4", 20),
        ("2 ** 10", 1024),
        ("-3 + 5", 2),
        ("7 / 2", 3.5),
        ("+4 - -1", 5),
        ("1.5 * 2", 3.0),
    ],
)
def test_calculate(expression, value):
    assert ex.calculate(expression) == value


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').getcwd()",
        "open('notes.txt')",
        "x + 1",
        "len('abc')",
        "'a' * 3",
        "(1).__class__",
        "2 ** 1001",
        "[1, 2]",
        "1 if 2 else 3",
        "2 +",
    ],
)
def test_calculate_refuses_anything_but_arithmetic(expression):
    with pytest.raises(ValueError):
        ex.calculate(expression)


def test_calculate_refuses_huge_powers_quickly():
    start = time.perf_counter()
    with pytest.raises(ValueError):
        ex.calculate("9 ** 9 ** 9")
    assert time.perf_counter() - start < 1


def test_run_tool_calculator():
    assert ex.run_tool("calculator", {"expression": "6 * 7"}) == ("42", False)


def test_run_tool_lookup_module():
    out, is_error = ex.run_tool("lookup_module", {"module": 32})
    assert not is_error and "SQL" in out


@pytest.mark.parametrize(
    "name,args,expected",
    [
        ("calculator", {"expression": "1 / 0"}, "Error: ZeroDivisionError"),
        ("lookup_module", {"module": 99}, "Error: KeyError"),
        ("calculator", {}, "Error: KeyError"),
        ("weather", {"city": "Paris"}, "Error"),
    ],
)
def test_run_tool_reports_errors_instead_of_raising(name, args, expected):
    out, is_error = ex.run_tool(name, args)
    assert is_error is True and out.startswith(expected), out


def test_an_answer_without_tools():
    client = FakeClient(
        response("end_turn", thinking(), text("Module 29 is about your workstation."))
    )
    assert ex.run_agent(client, "What is module 29?") == "Module 29 is about your workstation."
    [call] = client.calls
    assert call["model"] == ex.MODEL and call["system"] == ex.SYSTEM and call["tools"] == ex.TOOLS
    assert call["messages"] == [{"role": "user", "content": "What is module 29?"}]
    assert call["max_tokens"] >= 1024


def test_one_tool_call_then_the_answer():
    first = response(
        "tool_use",
        text("Let me calculate."),
        tool("toolu_1", "calculator", {"expression": "6 * 7"}),
    )
    client = FakeClient(first, response("end_turn", text("It is 42.")))
    assert ex.run_agent(client, "What is 6 times 7?") == "It is 42."
    second = client.calls[1]["messages"]
    assert second[0] == {"role": "user", "content": "What is 6 times 7?"}
    assert second[1]["role"] == "assistant"
    assert [b.type for b in second[1]["content"]] == ["text", "tool_use"], (
        "send back the whole response.content"
    )
    assert second[2]["role"] == "user"
    [result] = second[2]["content"]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "toolu_1"
    assert result["content"] == "42" and not result.get("is_error", False)


def test_several_tool_calls_answered_in_one_message():
    first = response(
        "tool_use",
        tool("toolu_a", "calculator", {"expression": "2 ** 10"}),
        tool("toolu_b", "lookup_module", {"module": 34}),
    )
    client = FakeClient(first, response("end_turn", text("Done.")))
    ex.run_agent(client, "Two things, please.")
    messages = client.calls[1]["messages"]
    assert len(messages) == 3, "all the tool results go in ONE user message"
    results = messages[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["toolu_a", "toolu_b"]
    assert results[0]["content"] == "1024" and "PyTorch" in results[1]["content"]


def test_tool_errors_go_back_to_the_model():
    first = response("tool_use", tool("toolu_x", "calculator", {"expression": "1 / 0"}))
    client = FakeClient(first, response("end_turn", text("You can't divide by zero.")))
    assert ex.run_agent(client, "What is 1 / 0?") == "You can't divide by zero."
    [result] = client.calls[1]["messages"][2]["content"]
    assert result["is_error"] is True and result["content"].startswith("Error")


def test_a_conversation_with_several_rounds_of_tools():
    client = FakeClient(
        response("tool_use", tool("t1", "lookup_module", {"module": 30})),
        response("tool_use", tool("t2", "calculator", {"expression": "30 + 7"})),
        response("end_turn", text("Module 30 covers concurrency;"), text("30 + 7 is 37.")),
    )
    answer = ex.run_agent(client, "Tell me about module 30, then add 7 to its number.")
    assert answer == "Module 30 covers concurrency;\n30 + 7 is 37."
    assert len(client.calls) == 3 and len(client.calls[2]["messages"]) == 5


def test_too_many_turns_raises_agent_error():
    loop = [
        response("tool_use", tool(f"t{i}", "calculator", {"expression": "1 + 1"}))
        for i in range(10)
    ]
    client = FakeClient(*loop)
    with pytest.raises(ex.AgentError):
        ex.run_agent(client, "Keep calculating", max_turns=3)
    assert len(client.calls) == 3


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_other_stop_reasons_raise_agent_error(stop_reason):
    with pytest.raises(ex.AgentError):
        ex.run_agent(FakeClient(response(stop_reason, text("..."))), "Hello")
