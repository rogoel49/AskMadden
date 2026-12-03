"""2026-12-03: Chat was down in production for three days.

recommend.py pinned claude-sonnet-4-5-20250929; Anthropic retired it on
2026-11-30 and every /api/chat call 404'd at the model API, which reached
the user as a bare "500 Internal Server Error". Nothing noticed: the health
endpoint only knew about the data refresh, and a failed chat still counted
against the user's daily limit.

Pinned here: the model id is a current one and an empty override cannot
blank it; the request is shaped for a model that always thinks; a refusal
or a cut-off turn is an answer the page can show; and a model-API failure
is a 503 with a sentence, refunded, recorded, and visible on /api/health.
"""
from types import SimpleNamespace

import anthropic
import httpx2 as httpx

from src.api import main
from src.reasoning import recommend
from tests.test_api_main import _SEASON, _WEEK, _login_and_session, _script_grounded_answer, api  # noqa: F401 -- the fixture

RETIRED = {"claude-sonnet-4-5-20250929", "claude-sonnet-4-5", "claude-opus-4-1", "claude-3-7-sonnet-latest"}


def test_the_default_model_is_current_and_an_empty_override_does_not_blank_it(monkeypatch):
    import importlib

    assert recommend.DEFAULT_MODEL not in RETIRED
    assert recommend.DEFAULT_MODEL == "claude-sonnet-5-5"
    assert not recommend.DEFAULT_MODEL[-8:].isdigit(), "current model ids carry no date suffix"
    try:
        monkeypatch.setenv("ASKMADDEN_MODEL", "")  # how .env.example ships it
        assert importlib.reload(recommend).DEFAULT_MODEL == "claude-sonnet-5-5"
        monkeypatch.setenv("ASKMADDEN_MODEL", "claude-opus-5-5")
        assert importlib.reload(recommend).DEFAULT_MODEL == "claude-opus-5-5"
    finally:
        monkeypatch.delenv("ASKMADDEN_MODEL", raising=False)
        importlib.reload(recommend)


def test_the_request_is_shaped_for_a_model_that_always_thinks(api):
    session_id = _login_and_session(api)
    _script_grounded_answer(api["claude"])
    resp = api["client"].post("/api/chat", json={"session_id": session_id, "question": "q", "season": _SEASON, "as_of_week": _WEEK})
    assert resp.status_code == 200
    for call in api["claude"].calls:
        assert call["model"] == recommend.DEFAULT_MODEL
        assert call["max_tokens"] >= 8000, "thinking counts toward max_tokens; 1,024 would cut a turn off"
        assert call["output_config"] == {"effort": recommend.DEFAULT_EFFORT}
        # Rejected with a 400 by this model, so never sent:
        assert "temperature" not in call and "tool_choice" not in call and "thinking" not in call


def test_the_real_client_goes_through_the_beta_endpoint_with_the_refusal_fallback():
    seen = {}

    def create(**kwargs):
        seen.update(kwargs)
        return "response"

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)), messages=None)
    assert recommend._create_message(client, model="m", messages=[]) == "response"
    assert seen["fallbacks"] == "default" and seen["betas"] == [recommend.REFUSAL_FALLBACK_BETA] and seen["model"] == "m"


def _stopped(reason):
    return SimpleNamespace(content=[], stop_reason=reason)


def test_a_refusal_or_a_cut_off_turn_is_an_answer_not_a_crash_and_leaves_the_conversation_usable(api):
    session_id = _login_and_session(api)
    for reason, phrase in (("refusal", "can't answer"), ("max_tokens", "too long")):
        api["claude"].responses = [_stopped(reason)]
        resp = api["client"].post("/api/chat", json={"session_id": session_id, "question": "q", "season": _SEASON, "as_of_week": _WEEK})
        assert resp.status_code == 200
        body = resp.json()
        assert body["error"] == reason and phrase in body["recommendation"]
        assert body["messages"] == [], "the failed question is not left dangling in the history"


def _api_error(cls, status):
    response = httpx.Response(status, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    return cls("model: claude-sonnet-4-5-20250929 was not found. It was retired on 2026-11-30.", response=response, body=None)


def test_a_model_api_failure_is_a_503_with_a_sentence_refunded_recorded_and_on_health(api):
    session_id = _login_and_session(api)
    storage = main.app.dependency_overrides[main.get_storage]()
    assert api["client"].get("/api/health").json()["chat"] == {"model": recommend.DEFAULT_MODEL, "last_failure": None}

    def retired(**kwargs):
        raise _api_error(anthropic.NotFoundError, 404)

    api["claude"].messages.create = retired
    resp = api["client"].post("/api/chat", json={"session_id": session_id, "question": "start Cook?"})
    assert resp.status_code == 503
    detail = resp.json()["detail"]
    assert "problem on our side" in detail and "not counted" in detail
    assert "retired" not in detail and "claude" not in detail, "the model API's message is for the operator, not the user"
    assert storage.queries_today("rogoel49") == 0 and storage.queries_today(main.GLOBAL_CAP_USERNAME) == 0

    failure = api["client"].get("/api/health").json()["chat"]["last_failure"]
    assert failure["error"] == "NotFoundError" and failure["status"] == 404 and failure["at"]
    assert set(failure) == {"at", "error", "status"}, "health is public: no question text, no username"

    def busy(**kwargs):
        raise _api_error(anthropic.RateLimitError, 429)

    api["claude"].messages.create = busy
    resp = api["client"].post("/api/chat", json={"session_id": session_id, "question": "start Cook?"})
    assert resp.status_code == 503 and "try again in a minute" in resp.json()["detail"]
    assert storage.queries_today("rogoel49") == 0
