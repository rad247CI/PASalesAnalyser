import pytest

from app import llm
from app.llm import LLMClient, LLMError


class Reply:
    status_code = 200

    def __init__(self, content):
        self.content, self.text = content, content

    def json(self):
        return {"choices": [{"message": {"content": self.content}}]}


def client_with_replies(monkeypatch, replies):
    sent = []

    def post(*args, **kwargs):
        sent.append(1)
        return Reply(replies[len(sent) - 1])
    monkeypatch.setattr(llm.requests, "post", post)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    return LLMClient(api_key="test"), sent


def test_a_reply_that_is_not_json_is_asked_for_once_more(monkeypatch):
    client, sent = client_with_replies(monkeypatch, ["Sorry, here it is:", '{"Outcome": "Committed"}'])
    assert client.complete_json("prompt", "transcript") == {"Outcome": "Committed"}
    assert len(sent) == 2


def test_two_replies_that_are_not_json_raise(monkeypatch):
    client, sent = client_with_replies(monkeypatch, ["not json", "still not json", '{"ok": 1}'])
    with pytest.raises(LLMError, match="not valid JSON"):
        client.complete_json("prompt", "transcript")
    assert len(sent) == 2                                      # one retry only
