"""Offline tests. All web responses and model replies are supplied locally."""
import pytest
import requests
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

import my_agent as tutor


class Response:
    def __init__(self, data, status=200):
        self.data = data
        self.status_code = status
        self.checked = False

    def raise_for_status(self):
        self.checked = True
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code), response=self)

    def json(self):
        assert self.checked
        return self.data


def mock_get(monkeypatch, response):
    def get(url, *, timeout, params=None):
        assert timeout == tutor.TIMEOUT
        if url == tutor.DATAMUSE:
            assert params == {"rel_syn": "resilient", "max": 5}
        else:
            assert url.startswith(tutor.DICTIONARY)
        return response

    monkeypatch.setattr(requests, "get", get)


ENTRY = [{"word": "resilient", "phonetics": [], "meanings": [{
    "partOfSpeech": "adjective",
    "definitions": [{"definition": "Able to recover quickly.", "synonyms": []}],
}]}]


def test_meanings(monkeypatch):
    mock_get(monkeypatch, Response(ENTRY))
    assert tutor.fetch_meanings(" Resilient ") == [
        {"pos": "adjective", "definition": "Able to recover quickly."}
    ]


def test_unknown_word(monkeypatch):
    response = Response({"title": "No Definitions Found", "message": "No results"}, 404)
    mock_get(monkeypatch, response)
    with pytest.raises(ValueError, match="qzxvplmzzk"):
        tutor.fetch_meanings("qzxvplmzzk")
    assert response.checked
    assert tutor.get_meanings.invoke({"word": "qzxvplmzzk"}).startswith("Error")


def test_synonyms(monkeypatch):
    rows = [{"word": "bouncy", "score": 1001}, {"word": "elastic", "score": 1000}]
    mock_get(monkeypatch, Response(rows))
    assert tutor.fetch_synonyms("resilient") == rows
    assert tutor.get_synonyms.invoke({"word": "resilient"}) == "bouncy (score 1001)\nelastic (score 1000)"


def test_no_synonyms(monkeypatch):
    mock_get(monkeypatch, Response([]))
    with pytest.raises(ValueError, match="No synonyms"):
        tutor.fetch_synonyms("resilient")


def test_quiz_by_hand(monkeypatch):
    monkeypatch.setattr(tutor.random, "shuffle", lambda items: items.reverse())
    result = tutor.make_quiz.invoke({"word": "tiny", "correct_meaning": "Very small",
                                     "wrong_meanings": ["Very loud", "Very fast"]})
    assert result == "What does 'tiny' mean?\nA. Very fast\nB. Very loud\nC. Very small\nChoose one letter."


def test_duplicate_options():
    assert tutor.make_quiz.invoke({"word": "tiny", "correct_meaning": "Small",
                                   "wrong_meanings": [" small ", "Tall"]}).startswith("Error")


@pytest.mark.parametrize("api", [tutor.get_meanings, tutor.get_synonyms])
def test_timeout(monkeypatch, api):
    def timeout(*args, **kwargs):
        raise requests.Timeout("Offline")
    monkeypatch.setattr(requests, "get", timeout)
    assert api.invoke(tutor.SAMPLE_INPUTS[api.name]).startswith("Error")


@pytest.mark.parametrize("api", [tutor.get_meanings, tutor.get_synonyms])
def test_bad_schema(monkeypatch, api):
    mock_get(monkeypatch, Response([{}]))
    assert api.invoke(tutor.SAMPLE_INPUTS[api.name]).startswith("Error")


class ScriptedModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_agent_order(monkeypatch):
    mock_get(monkeypatch, Response(ENTRY))
    quiz = dict(tutor.SAMPLE_INPUTS["make_quiz"], correct_meaning="Able to recover quickly.")
    model = ScriptedModel(responses=[
        AIMessage(content="", tool_calls=[{"name": "get_meanings", "args": {"word": "resilient"}, "id": "1"}]),
        AIMessage(content="", tool_calls=[{"name": "make_quiz", "args": quiz, "id": "2"}]),
        AIMessage(content=[{"type": "text", "text": "Choose one letter."}]),
    ])
    answer, calls = tutor.ask(tutor.build_agent(model), "Quiz me on resilient.")
    assert calls == ["get_meanings", "make_quiz"]
    assert answer == "Choose one letter."
