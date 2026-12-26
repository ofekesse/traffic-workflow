"""Tests for agent.py. A fake client replaces the API, so nothing is billed."""

import json
import sys
from types import SimpleNamespace

import pytest

import agent


def fake_client(*responses: SimpleNamespace) -> tuple[SimpleNamespace, list]:
    """Goal: build a client that returns prepared responses in order.

    INPUT: responses - what each request should return.
    OUTPUT: (client, list that records the messages of every request).
    Edge cases: more requests than responses raises StopIteration.
    Example: fake_client(text_response("hi"))
    """
    queue = iter(responses)
    requests = []

    def create(**kwargs: object) -> SimpleNamespace:
        requests.append(list(kwargs["messages"]))
        return next(queue)

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    return client, requests


USAGE = SimpleNamespace(input_tokens=1000, output_tokens=100)


def text_response(text: str) -> SimpleNamespace:
    """Goal: a final answer from the model.

    INPUT: text.
    OUTPUT: fake response with stop_reason end_turn.
    Edge cases: none.
    Example: text_response("hi")
    """
    block = SimpleNamespace(type="text", text=text)
    return SimpleNamespace(stop_reason="end_turn", content=[block], usage=USAGE)


def tool_response(name: str, tool_input: dict) -> SimpleNamespace:
    """Goal: a response in which the model asks for a tool.

    INPUT: name, tool_input.
    OUTPUT: fake response with stop_reason tool_use.
    Edge cases: none.
    Example: tool_response("get_intersection_report", {"intersection_id": "TLV-01"})
    """
    block = SimpleNamespace(type="tool_use", id="toolu_1", name=name, input=tool_input)
    return SimpleNamespace(stop_reason="tool_use", content=[block], usage=USAGE)


def test_tool_result_is_sent_back() -> None:
    """Goal: check the full loop: tool request, result, final answer.

    INPUT: none.
    OUTPUT: None (asserts).
    Edge cases: tool_use_id must match the request.
    Example: TLV-05 report -> valid_count 4 reaches the model
    """
    client, requests = fake_client(
        tool_response("get_intersection_report", {"intersection_id": "TLV-05"}),
        text_response("done"),
    )

    assert agent.ask("?", client) == "done"
    result = requests[1][-1]["content"][0]
    assert result["tool_use_id"] == "toolu_1"
    assert result["is_error"] is False
    assert json.loads(result["content"])["valid_count"] == 4


@pytest.mark.parametrize(
    "name, tool_input",
    [
        ("delete_files", {}),
        ("find_intersections", {"place_name": "x", "geocoder": "evil"}),
        ("get_intersection_report", {"wrong": 1}),
    ],
)
def test_bad_tool_request_returns_error(name: str, tool_input: dict) -> None:
    """Goal: check that a bad request from the model does not crash or run.

    INPUT: name, tool_input.
    OUTPUT: None (asserts).
    Edge cases: unknown tool, forbidden argument, wrong argument name.
    Example: "delete_files" -> error
    """
    content, is_error = agent.run_tool(name, tool_input)

    assert is_error
    assert "error" in json.loads(content)


def test_loop_stops_after_max_turns() -> None:
    """Goal: check that the agent cannot loop (and bill) forever.

    INPUT: none.
    OUTPUT: None (asserts).
    Edge cases: the model asks for a tool every time.
    Example: MAX_TURNS tool requests -> RuntimeError
    """
    response = tool_response("get_intersection_report", {"intersection_id": "TLV-05"})
    client, requests = fake_client(*[response] * agent.MAX_TURNS)

    with pytest.raises(RuntimeError):
        agent.ask("?", client)
    assert len(requests) == agent.MAX_TURNS


def test_schemas_match_functions() -> None:
    """Goal: check that tools.json agrees with the code.

    INPUT: none.
    OUTPUT: None (asserts).
    Edge cases: additionalProperties must be false for strict tools.
    Example: every schema name is a function that can run
    """
    schemas = agent.load_tool_schemas()

    assert {s["name"] for s in schemas} == set(agent.TOOL_FUNCTIONS)
    for schema in schemas:
        assert schema["input_schema"]["additionalProperties"] is False


def test_second_question_includes_history() -> None:
    """Goal: check that a follow-up question is sent with the conversation.

    INPUT: none.
    OUTPUT: None (asserts).
    Edge cases: the first final answer must be part of the history.
    Example: ask "first", then "second" with the same list
    """
    client, requests = fake_client(text_response("answer 1"), text_response("answer 2"))
    history = []

    agent.ask("first", client, history)
    agent.ask("second", client, history)

    assert [m["role"] for m in requests[1]] == ["user", "assistant", "user"]
    assert requests[1][0]["content"] == "first"
    assert requests[1][1]["content"][0].text == "answer 1"
    assert requests[1][2]["content"] == "second"


def test_failed_question_leaves_history_unchanged() -> None:
    """Goal: check that a failed request does not break the conversation.

    INPUT: none.
    OUTPUT: None (asserts).
    Edge cases: a tool request without a result must not stay in history.
    Example: stop_reason max_tokens -> history stays empty
    """
    broken = SimpleNamespace(stop_reason="max_tokens", content=[], usage=USAGE)
    client, _ = fake_client(broken)
    history = []

    with pytest.raises(RuntimeError):
        agent.ask("first", client, history)
    assert history == []


def test_usage_sums_all_requests_of_a_question() -> None:
    """Goal: check that tokens of every request are counted.

    INPUT: none.
    OUTPUT: None (asserts).
    Edge cases: a tool call means two billed requests.
    Example: 2 requests of 1000 + 100 tokens -> 2000 + 200
    """
    client, _ = fake_client(
        tool_response("get_intersection_report", {"intersection_id": "TLV-05"}),
        text_response("done"),
    )
    usage = agent.new_usage()

    agent.ask("?", client, usage=usage)

    assert usage == {"input_tokens": 2000, "output_tokens": 200}


def test_cost_uses_model_prices() -> None:
    """Goal: check the price calculation.

    INPUT: none.
    OUTPUT: None (asserts).
    Edge cases: input and output have different prices.
    Example: one million of each -> $4 + $20
    """
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}

    assert agent.cost_usd(usage) == pytest.approx(24.0)


def test_exit_prints_session_total(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    """Goal: check the per-answer usage and the total printed on exit.

    INPUT: monkeypatch, capsys - pytest helpers.
    OUTPUT: None (asserts).
    Edge cases: a failed question is billed too, so it is counted.
    Example: two questions, then "exit" -> total of both
    """
    broken = SimpleNamespace(stop_reason="max_tokens", content=[], usage=USAGE)
    client, _ = fake_client(text_response("answer"), broken)
    typed = iter(["first", "second", "exit"])
    monkeypatch.setattr(sys, "argv", ["agent.py"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    monkeypatch.setattr(agent.anthropic, "Anthropic", lambda: client)

    agent.main()

    output = capsys.readouterr().out
    assert output.count("[tokens: 1,000 in, 100 out") == 2
    assert "Session total: 2,000 in, 200 out, about $0.0120" in output
