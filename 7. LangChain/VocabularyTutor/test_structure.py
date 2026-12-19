"""Graded structure tests - the same for every scenario. Do not edit.

Run with:  pytest -q        (offline: the internet and the LLM are both faked)
"""
import ast
import importlib
import os
from pathlib import Path

import pytest
import requests

from fake_llm import ScriptedChatModel, call, final

agent_module = importlib.import_module(os.environ.get("AGENT_MODULE", "my_agent"))
OWN_TESTS = Path(__file__).parent / os.environ.get("AGENT_TESTS", "test_my_agent.py")
TOOLS = {t.name: t for t in agent_module.TOOLS}
API_TOOLS = agent_module.API_TOOLS
LOCAL_TOOLS = [name for name in TOOLS if name not in API_TOOLS]


@pytest.fixture
def no_internet(monkeypatch):
    """Every HTTP call fails like a dropped connection. Records each call's arguments."""
    calls = []

    def fail(*args, **kwargs):
        calls.append(kwargs)
        raise requests.ConnectionError("internet is off in tests")

    for name in ("get", "post", "request"):
        monkeypatch.setattr(requests, name, fail)
    return calls


def test_enough_tools_of_each_kind():
    assert len(TOOLS) >= 3, "need at least 3 tools"
    assert len(API_TOOLS) >= 2, "at least 2 tools must call an API"
    assert set(API_TOOLS) <= set(TOOLS), "API_TOOLS lists a name that is not in TOOLS"
    assert LOCAL_TOOLS, "need at least 1 tool that is plain Python (no API)"
    assert set(agent_module.SAMPLE_INPUTS) == set(TOOLS), "give SAMPLE_INPUTS for every tool"


def test_tool_descriptions_are_written():
    for name, t in TOOLS.items():
        assert len(t.description) >= 30 and "TODO" not in t.description, f"{name}: write a real docstring"


def test_api_tools_use_timeout_and_never_crash(no_internet):
    for name in API_TOOLS:
        before = len(no_internet)
        result = TOOLS[name].invoke(agent_module.SAMPLE_INPUTS[name])
        assert isinstance(result, str) and result.startswith("Error"), f"{name} must return 'Error...'"
        assert len(no_internet) > before, f"{name} made no HTTP call through requests"
    assert all(kw.get("timeout") for kw in no_internet), "every HTTP call needs a timeout"


def test_local_tools_work_offline(no_internet):
    for name in LOCAL_TOOLS:
        result = TOOLS[name].invoke(agent_module.SAMPLE_INPUTS[name])
        assert isinstance(result, str) and not result.startswith("Error"), f"{name} failed on its sample"
    assert not no_internet, "local tools must not call the internet"


def test_system_prompt_names_every_tool():
    prompt = agent_module.SYSTEM_PROMPT
    assert len(prompt) >= 150, "the system prompt is too short to guide the agent"
    for name in TOOLS:
        assert name in prompt, f"system prompt never mentions {name}"
    assert "error" in prompt.lower(), "tell the agent what to do when a tool returns an error"


def test_agent_passes_tool_errors_to_the_model(no_internet):
    first = API_TOOLS[0]
    model = ScriptedChatModel(replies=[call(first, **agent_module.SAMPLE_INPUTS[first]),
                                       final("Sorry, the service is down.")], seen=[])
    answer, used = agent_module.ask(agent_module.build_agent(model), "test question")
    assert answer == "Sorry, the service is down." and used == [first]
    assert "Error" in str(model.seen[-1][-1].content), "the tool's error never reached the model"
    assert agent_module.SYSTEM_PROMPT in str(model.seen[0][0].content), "system prompt not used"


def test_agent_chains_two_tools(no_internet):
    api, local = API_TOOLS[0], LOCAL_TOOLS[0]
    model = ScriptedChatModel(replies=[call(api, **agent_module.SAMPLE_INPUTS[api]),
                                       call(local, **agent_module.SAMPLE_INPUTS[local]),
                                       final("done")], seen=[])
    answer, used = agent_module.ask(agent_module.build_agent(model), "test question")
    assert (answer, used) == ("done", [api, local])


def test_you_wrote_your_own_tests():
    assert OWN_TESTS.exists(), f"create {OWN_TESTS.name}"
    source = OWN_TESTS.read_text()
    tests = [n for n in ast.walk(ast.parse(source))
             if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
    assert len(tests) >= 3, "write at least 3 tests of your own"
    assert "monkeypatch" in source, "fake the API replies with monkeypatch (tests must run offline)"
    assert "raise NotImplementedError" not in source, "finish your own tests"
