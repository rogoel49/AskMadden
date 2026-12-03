"""Phase 5.2: the FastAPI app -- thin HTTP endpoints over the existing
reasoning layer. Nothing here reasons about football; every answer
comes from recommend() / generate_report() exactly as the CLI gets it.

    uvicorn src.api.main:app --reload            # API + the UI at http://127.0.0.1:8000/
    python -m web.dev_server                     # same app, bound to 0.0.0.0 for a phone on the LAN

Phase 5.6: this one app is the whole deployment. It serves the responsive
frontend (design/askmadden-ui-mockup.html, its manifest, service worker
and icons) as a static mount at /ui and redirects / there, so the
browser's fetch() calls to /api/* are same-origin and there is no CORS
configuration anywhere. The frontend keeps its /ui prefix on purpose:
the service worker's scope is the directory it is served from, so
/api/ stays outside it and is never intercepted or cached (see
design/sw.js). web/dev_server.py used to compose this mount around the
API from the outside (5.3 was scoped not to touch src/api/); it is now a
thin launcher over this module.

The Phase 5.7 background refresh (src/scheduler/refresh.py) also starts
from this app's lifespan, on by default -- a server whose data quietly
stops updating is the failure that module exists to prevent. Set
ASKMADDEN_REFRESH_ENABLED=0 on a host that runs more than one replica or
sleeps idle ones, and run `python -m src.scheduler.refresh --once` from a
cron job / scheduled worker there instead (refresh.py's docstring says
why an in-process thread is the wrong shape for that).

Endpoints (all JSON):
  GET  /api/health
        -> {ok: true, ...} plus the refresh's last-cycle summary when one
           has run. For a host's health check and for "is the data
           moving" at a glance; always 200 while the process is up
           (stale data is reported, not treated as an outage).
  POST /api/leagues            {username, season?}
        -> log in: Sleeper username -> user + their leagues (with the
           user's roster_id in each), stored. Live Sleeper call.
  GET  /api/leagues/{username}
        -> the stored league list for a user who has logged in.
  POST /api/sessions           {username, league_id, roster_id?}
        -> pick the active league; ingests that league's data on first
           use (Sleeper + nflverse, network). Returns a session_id.
  GET  /api/sessions/{session_id}
  GET  /api/roster?session_id=
        -> the session's own roster: the flat player list, plus `lineup`
           (starting slots in the league's order, each with its player
           or null), `bench` and `reserve`, the way Sleeper's roster
           screen lays it out.
  GET  /api/reports/{report_type}?session_id=[&season=&as_of_week=]
        -> generate_report() output, verbatim (no Claude call, not
           counted against the query cap).
  POST /api/chat               {session_id, question, messages?}
        -> recommend(), one Claude-backed turn; pass back the returned
           `messages` for multi-turn (Phase 3.5's existing support --
           the API only exposes the parameter). Counted against the
           per-user daily cap (ASKMADDEN_DAILY_QUERY_CAP, default 25)
           and a whole-deployment daily cap
           (ASKMADDEN_GLOBAL_DAILY_QUERY_CAP, default 100) that bounds
           the operator's API bill.

**data_gaps and stale markers are passed through as their own fields,
never collapsed.** Phase 3.6 (stale/source_season/source_as_of_week)
and Phase 3.7 (data_gaps with reason no_signal_data |
out_of_scope_capability) are three distinct facts a UI must render
distinctly (TODO.md's 5.3 plan says so explicitly). Shapes, as they
actually are in the reasoning layer today (Phase 5.2's investigation):
  - recommend(): `data_gaps` is a top-level list of
    {reason, detail, player_name?} straight from the model's
    submit_recommendation call. Stale/has_signals markers are NOT
    top-level -- they live on each get_player_signals tool result
    inside `tool_calls` ({has_signals, stale, source_season,
    source_as_of_week}). /api/chat therefore returns `data_gaps`
    verbatim AND lifts every resolved get_player_signals result into
    `signals_consulted`, each entry carrying those exact fields
    unmodified -- a projection of real tool output, not a
    reconstruction.
  - generate_report(): every entry already carries {stale,
    source_season, source_as_of_week} and the report carries `notes`;
    there is no data_gaps concept in reports (their gaps are `notes`).
    /api/reports returns the report dict verbatim.

**Whose roster.** The session's roster_id is passed explicitly into
recommend()/generate_report() (Phase 5.2 threads it down to
src/rag/lookup.py); the server never relies on the MY_ROSTER_ID
environment variable, which stays a CLI-only convenience.

**.env** is loaded once at startup (recommend.load_dotenv_once()), not
per request -- see that function for the investigation note.

**Validation status.** Sleeper's API and the Claude API are both
unreachable from the sandbox this was built in, so tests/test_api_main.py
drives every endpoint through FastAPI's TestClient with the Sleeper
login mocked at the auth-module boundary, league ingest mocked to seed
fixture data, and a scripted fake Claude client -- the reasoning layer
and its real tools run for real against real-shaped fixture data. The
live username -> leagues -> ingest -> chat flow still needs one real
run on a machine with network access; see TODO.md's Phase 5.2 entry.
"""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anthropic
import requests
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.api import auth, leagues
from src.api.storage import DEFAULT_DB_PATH, QueryCapExceeded, Storage
from src.rag import lookup
from src.reasoning import recommend, report
from src.reasoning.league import LeagueMismatchError
from src.scheduler import refresh

DEFAULT_DAILY_QUERY_CAP = 25
# A second, whole-deployment cap on Claude-backed chats per UTC day: the
# per-user cap bounds one person, this bounds the bill. Nobody pays for
# Ask Madden, so the operator's API credit is the only thing between a
# shared link and an unbounded day. At ~$0.05-0.10 a chat, 100/day is at
# most ~$10 on the worst day; friend-group usage is a fraction of that.
DEFAULT_GLOBAL_DAILY_QUERY_CAP = 100
POINTS_PROXY_NOTE = (
    "Player comparisons above are points-per-game under this league's scoring: how each player has been scoring, "
    "not a projection, not adjusted for position scarcity, injuries, schedule, or the other manager's needs, and "
    "not a market value. Draft picks are not valued. The other side may see it completely differently."
)
GLOBAL_CAP_USERNAME = "__all_users__"  # the query_counts row the global cap is kept in
# The shared, league-agnostic signals table every league's reports rank
# from (see src/api/leagues.py) -- module-level so tests can point it at
# fixture data.
SIGNALS_DIR = report.SIGNALS_DIR

# Phase 5.6: the one responsive frontend, served by this app. The file
# keeps its name (every doc references it) and its /ui prefix (see the
# module docstring: the service worker's scope must not include /api/).
DESIGN_DIR = Path(__file__).resolve().parents[2] / "design"
UI_PREFIX = "/ui"
UI_FILENAME = "askmadden-ui-mockup.html"
UI_INDEX_PATH = f"{UI_PREFIX}/"

# The background refresh started by the lifespan, kept so /api/health can
# say whether it is running in this process; None when disabled or before
# startup.
_refresh_thread = None


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    global _refresh_thread
    recommend.load_dotenv_once()  # once per server process, not per request; before refresh reads its env
    started = refresh.start_background_refresh()  # None when ASKMADDEN_REFRESH_ENABLED is off
    _refresh_thread = started[0] if started is not None else None
    try:
        yield
    finally:
        if started is not None:
            _thread, stop = started
            stop.set()  # let the loop end between cycles rather than mid-write
        _refresh_thread = None


app = FastAPI(title="Ask Madden API", version="0.5.8", lifespan=_lifespan)

# One canonical host. The page's remember-me token lives in the browser's
# storage, which is per origin: a login on www.askmadden.com is invisible
# on askmadden.com (2026-09-23: "I logged in, closed the tab, typed
# askmadden.com and had to log in again"). Set ASKMADDEN_CANONICAL_HOST
# (fly.toml does) and every other host that serves this app redirects to
# it, path and query intact. Health checks (Fly probes the machine by IP)
# and an unset variable are left alone.
CANONICAL_HOST = (os.environ.get("ASKMADDEN_CANONICAL_HOST") or "").strip().lower()


@app.middleware("http")
async def _canonical_host(request, call_next):
    host = (request.headers.get("host") or "").split(":")[0].lower()
    if CANONICAL_HOST and host and host != CANONICAL_HOST and not request.url.path.startswith("/api/health") and "." in host:
        from fastapi.responses import RedirectResponse as _R

        return _R(str(request.url.replace(netloc=CANONICAL_HOST, scheme="https")), status_code=308)  # 308 keeps the method: a 301 turns a POST into a GET
    return await call_next(request)


# ---- dependencies (overridable in tests) ----

_storage: Storage | None = None


def get_storage() -> Storage:
    global _storage
    if _storage is None:
        _storage = Storage(os.environ.get("ASKMADDEN_DB", str(DEFAULT_DB_PATH)))
    return _storage


def daily_query_cap() -> int:
    return int(os.environ.get("ASKMADDEN_DAILY_QUERY_CAP", DEFAULT_DAILY_QUERY_CAP))


def global_daily_query_cap() -> int:
    return int(os.environ.get("ASKMADDEN_GLOBAL_DAILY_QUERY_CAP", DEFAULT_GLOBAL_DAILY_QUERY_CAP))


def anthropic_client() -> Any:
    """None means recommend() builds the real anthropic.Anthropic() from
    ANTHROPIC_API_KEY; tests override this to inject a fake client."""
    return None


# ---- request/response models ----


class LoginRequest(BaseModel):
    username: str
    season: str | int | None = None


class SessionRequest(BaseModel):
    username: str
    league_id: str
    roster_id: str | int | None = None
    refresh: bool = Field(default=False, description="re-ingest the league's data even if it's already on disk")


class ChatRequest(BaseModel):
    session_id: str
    question: str
    messages: list[dict] | None = Field(
        default=None,
        description="prior turns exactly as returned in a previous /api/chat response's `messages`, for multi-turn",
    )
    season: int | None = None
    as_of_week: int | None = None


# ---- helpers ----


def _session_or_404(storage: Storage, session_id: str) -> dict:
    session = storage.session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"unknown session {session_id!r}")
    if not session.get("league_id"):
        raise HTTPException(status_code=409, detail="session has no active league -- POST /api/sessions first")
    return session


def _league_for_session(session: dict):
    try:
        return leagues.ensure_league_data(session["league_id"])
    except LeagueMismatchError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e


def _jsonable(obj: Any) -> Any:
    """recommend()'s `messages` contain Anthropic SDK content blocks
    (pydantic models) for assistant turns; convert them to plain dicts so
    the API can return them and accept them back unchanged (the SDK
    accepts dict-shaped blocks in `messages`)."""
    if hasattr(obj, "model_dump"):
        return _jsonable(obj.model_dump(exclude_none=True))
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def _signals_consulted(tool_calls: list[dict]) -> list[dict]:
    """Every resolved get_player_signals result the agent actually saw,
    with its stale/has_signals markers exactly as the tool returned them
    -- the per-player counterpart to the top-level data_gaps list."""
    consulted = []
    for call in tool_calls:
        if call.get("name") != "get_player_signals":
            continue
        result = call.get("result") or {}
        if not result.get("resolved"):
            continue
        consulted.append(
            {
                "player_id": result.get("player_id"),
                "player_name": result.get("player_name"),
                "position": result.get("position"),
                "team": result.get("team"),
                "has_signals": result.get("has_signals"),
                "stale": result.get("stale"),
                "source_season": result.get("source_season"),
                "source_as_of_week": result.get("source_as_of_week"),
            }
        )
    return consulted


# ---- endpoints ----


class EventRequest(BaseModel):
    session_id: str
    kind: str = Field(max_length=40)
    detail: dict | None = None


@app.post("/api/events")
def ui_event(body: EventRequest, storage: Storage = Depends(get_storage)) -> dict:
    """UI events the page sends (tab views, filter and chip clicks). Tied to a
    real session so they carry a user and league; anything else is dropped."""
    session = storage.session(body.session_id)
    if session is None:
        return {"ok": False}
    storage.record_event(f"ui:{body.kind}", session["username"], session.get("league_id"), body.detail)
    return {"ok": True}


def stats_key() -> str:
    return (os.environ.get("ASKMADDEN_STATS_KEY") or "").strip()


@app.get("/stats", include_in_schema=False)
def stats_page(key: str = "", storage: Storage = Depends(get_storage)):
    """A private usage page: who, how often, what they ask. Gated by
    ASKMADDEN_STATS_KEY; unset means the page doesn't exist."""
    from fastapi.responses import HTMLResponse
    from html import escape

    expected = stats_key()
    if not expected or key != expected:
        raise HTTPException(status_code=404, detail="Not Found")
    st = storage.usage_stats()

    def table(rows: list[dict], cols: list[str] | None = None) -> str:
        if not rows:
            return "<p class=m>none yet</p>"
        cols = cols or list(rows[0].keys())
        head = "".join(f"<th>{escape(c)}</th>" for c in cols)
        body = "".join("<tr>" + "".join(f"<td>{escape(str(r.get(c, '')))}</td>" for c in cols) + "</tr>" for r in rows)
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    questions = [{"ts": r["ts"][:16], "user": r["username"], "league": r["league_id"], **(json.loads(r["detail"]) if r.get("detail") else {})} for r in st["recent_questions"]]
    html = f"""<!doctype html><meta charset=utf-8><title>Ask Madden usage</title>
<style>body{{font:14px/1.45 -apple-system,system-ui,sans-serif;background:#0b0e13;color:#e6e9ef;margin:24px;max-width:1100px}}
h1{{font-size:20px}}h2{{font-size:15px;margin:26px 0 8px;color:#39e39a}}table{{border-collapse:collapse;width:100%;font-size:12.5px}}
th,td{{text-align:left;padding:5px 8px;border-bottom:1px solid #222831;vertical-align:top}}th{{color:#8a93a3;font-weight:600}}.m{{color:#8a93a3}}</style>
<h1>Ask Madden usage</h1><p class=m>Events since {escape(st['since'][:10])} (UTC). Chat counts include API checks run from the dev machine as rohangoel.</p>
<h2>Users</h2>{table(st['users'])}
<h2>Sessions by user</h2>{table(st['sessions_by_user'])}
<h2>Sessions by day</h2>{table(st['sessions_by_day'])}
<h2>Chat questions by day</h2>{table(st['chats_by_day'])}
<h2>Events by kind</h2>{table(st['events_by_kind'])}
<h2>Events by day</h2>{table(st['events_by_day'])}
<h2>Recent chat questions</h2>{table(questions, ['ts', 'user', 'league', 'question', 'turn', 'tools', 'data_gaps', 'answer_chars'])}
<h2>Recent events</h2>{table([{**r, 'ts': r['ts'][:16]} for r in st['recent_events']])}
"""
    return HTMLResponse(html)


def _last_chat_failure(storage: Storage) -> dict | None:
    try:
        return storage.last_event("chat_failed")
    except Exception:  # noqa: BLE001 -- health must answer even if the database cannot
        return None


@app.get("/api/health")
def health(storage: Storage = Depends(get_storage)) -> dict:
    """Process is up -> 200, always. The refresh summary is informational:
    a host's health check must not restart a perfectly good server because
    nflverse was down for a cycle."""
    status = refresh.read_status() or {}
    last = status.get("last_run") or {}
    return {
        "ok": True,
        "version": app.version,
        "refresh": {
            "enabled": refresh.refresh_enabled(),
            "running_in_process": _refresh_thread is not None and _refresh_thread.is_alive(),
            # A cycle actually executing right now (CPU-heavy: signals + every league's re-embed) -- the
            # thing to check when the site feels slow.
            "cycle_in_progress": refresh.cycle_in_progress(),
            "cycle_started_at": refresh.cycle_started_at(),
            "last_outcome": last.get("outcome"),
            "last_finished_at": last.get("finished_at"),
            "season": last.get("season"),
            "as_of_week": last.get("as_of_week"),
            # The next week's table, computed early once this week has started (2026-10-05) -- see refresh.py.
            "early_as_of_week": last.get("early_as_of_week"),
            "consecutive_failures": status.get("consecutive_failures"),
            "next_run_after": status.get("next_run_after"),
        },
        # The model Chat calls, and when the last chat failed at the model API (None = none on record). A
        # retired model id took Chat down for three days without anything on this endpoint changing.
        "chat": {"model": recommend.DEFAULT_MODEL, "last_failure": _last_chat_failure(storage)},
    }


# ---- the frontend (Phase 5.6) ----
# Order matters: FastAPI matches routes in registration order, so the
# explicit /ui/ index route must exist before the /ui mount or the
# StaticFiles app would answer /ui/ with a 404 (no index.html there).


@app.get("/", include_in_schema=False)
def _root() -> RedirectResponse:
    return RedirectResponse(UI_INDEX_PATH)


@app.get(UI_INDEX_PATH, include_in_schema=False)
def _ui_index() -> FileResponse:
    return FileResponse(DESIGN_DIR / UI_FILENAME, media_type="text/html")


app.mount(UI_PREFIX, StaticFiles(directory=str(DESIGN_DIR)), name="ui")


@app.post("/api/leagues")
def login(body: LoginRequest, storage: Storage = Depends(get_storage)) -> dict:
    try:
        resolved = auth.resolve_user_leagues(body.username, season=body.season)
    except auth.UnknownSleeperUser as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Sleeper API unreachable: {e}") from e
    storage.save_user_leagues(resolved["user"], resolved["leagues"])
    return {"user": resolved["user"], "leagues": storage.leagues(resolved["user"]["username"])}


@app.get("/api/leagues/{username}")
def stored_leagues(username: str, storage: Storage = Depends(get_storage)) -> dict:
    user = storage.user(username)
    if user is None:
        raise HTTPException(status_code=404, detail=f"{username!r} hasn't logged in -- POST /api/leagues first")
    return {"user": user, "leagues": storage.leagues(username)}


@app.post("/api/sessions")
def create_session(body: SessionRequest, storage: Storage = Depends(get_storage)) -> dict:
    league = storage.league(body.username, body.league_id)
    if league is None:
        raise HTTPException(
            status_code=404, detail=f"league {body.league_id!r} is not one of {body.username!r}'s stored leagues"
        )
    roster_id = body.roster_id if body.roster_id is not None else league.get("roster_id")
    if roster_id is None:
        raise HTTPException(
            status_code=409,
            detail=f"{body.username!r} has no roster in league {body.league_id!r} (commissioner-only?); pass roster_id",
        )
    try:
        config = leagues.ensure_league_data(body.league_id, refresh=body.refresh)
    except LeagueMismatchError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except requests.RequestException as e:  # first-use ingest hits Sleeper (and nflverse)
        raise HTTPException(status_code=502, detail=f"upstream data source unreachable while ingesting league: {e}") from e
    session = storage.create_session(body.username, league_id=body.league_id, roster_id=roster_id)
    storage.record_event("league_open", body.username, body.league_id, {"league_name": config.name, "league_type": config.league_type})
    return {**session, "league_name": config.name, "scoring_settings": config.scoring_settings, "status": config.status,
            "league_type": config.league_type}


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str, storage: Storage = Depends(get_storage)) -> dict:
    return _session_or_404(storage, session_id)


@app.get("/api/roster")
def roster(session_id: str = Query(...), storage: Storage = Depends(get_storage)) -> dict:
    session = _session_or_404(storage, session_id)
    config = _league_for_session(session)
    team = lookup.team_roster_for_roster_id(session["roster_id"], config.raw_dir)
    if team is None:
        raise HTTPException(
            status_code=404, detail=f"roster {session['roster_id']!r} not found in league {config.league_id!r}"
        )
    # Plus the roster the way Sleeper shows it: starting slots in league
    # order (from the league's roster_positions + the team's `starters`),
    # then bench, then reserve. `players`/`counts_by_position` stay as
    # they were for anything that reads the flat list.
    lineup = lookup.lineup_for_roster_id(session["roster_id"], config.roster_positions, config.raw_dir) or {}
    storage.record_event("roster", session["username"], config.league_id)
    return {
        "league_id": config.league_id,
        "league_name": config.name,
        "roster_positions": config.roster_positions,
        **team,
        **lineup,
    }


@app.get("/api/reports/{report_type}")
def get_report(
    report_type: str,
    session_id: str = Query(...),
    season: int | None = None,
    as_of_week: int | None = None,
    storage: Storage = Depends(get_storage),
) -> dict:
    session = _session_or_404(storage, session_id)
    config = _league_for_session(session)
    storage.record_event("report", session["username"], config.league_id, {"type": report_type})
    try:
        return report.generate_report(
            report_type,
            config.league_id,
            raw_dir=config.raw_dir,
            persist_dir=config.persist_dir,
            season=season,
            as_of_week=as_of_week,
            signals_dir=SIGNALS_DIR,
            roster_id=session["roster_id"],
            # Live product: points per game count this week's finished games
            # (2026-10-05) -- see ranking.SignalTables.points_through_week.
            count_games_played_this_week=True,
        )
    except ValueError as e:  # unknown report_type
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:  # e.g. week not ingested, roster not found
        raise HTTPException(status_code=409, detail=str(e)) from e


@app.post("/api/chat")
def chat(
    body: ChatRequest,
    storage: Storage = Depends(get_storage),
    cap: int = Depends(daily_query_cap),
    global_cap: int = Depends(global_daily_query_cap),
    client: Any = Depends(anthropic_client),
) -> dict:
    session = _session_or_404(storage, body.session_id)
    config = _league_for_session(session)
    # Whole-deployment cap first (a cheap read), then the per-user one
    # (check-and-increment), then count the query against the global row.
    if storage.queries_today(GLOBAL_CAP_USERNAME) >= global_cap:
        raise HTTPException(
            status_code=429,
            detail=f"Ask Madden has used all {global_cap} of today's chat queries across everyone -- try again tomorrow (UTC).",
        )
    try:
        used = storage.record_query(session["username"], cap)
    except QueryCapExceeded as e:
        raise HTTPException(status_code=429, detail=str(e)) from e
    storage.record_query(GLOBAL_CAP_USERNAME, global_cap + 1)  # +1: the read above already admitted this one

    try:
        result = recommend.recommend(
            body.question,
            config.league_id,
            messages=body.messages,
            raw_dir=config.raw_dir,
            persist_dir=config.persist_dir,
            season=body.season,
            as_of_week=body.as_of_week,
            client=client,
            roster_id=session["roster_id"],
            count_games_played_this_week=True,
        )
    except anthropic.APIError as e:
        # The model API failed: the model id was retired (2026-11-30, three
        # days of bare 500s), the key is out of credit, a rate limit, an
        # outage. The user gets a sentence instead of "500 Internal Server
        # Error", the failed question is not counted against anyone's cap,
        # and the event is recorded so the stats page shows it happening.
        storage.refund_query(session["username"])
        storage.refund_query(GLOBAL_CAP_USERNAME)
        status = getattr(e, "status_code", None)
        storage.record_event(
            "chat_failed", session["username"], config.league_id,
            {"question": body.question, "error": type(e).__name__, "status": status, "message": str(e)[:300]},
        )
        busy = isinstance(e, anthropic.RateLimitError) or (status is not None and status >= 500) or isinstance(e, anthropic.APIConnectionError)
        raise HTTPException(
            status_code=503,
            detail=(
                "Chat is busy right now -- try again in a minute. This question was not counted against your daily limit."
                if busy else
                "Chat is unavailable right now because of a problem on our side, not with your question. "
                "It was not counted against your daily limit. The Feed, Moves and Roster tabs still work."
            ),
        ) from e
    # Phase 6: whenever this turn compared players via the points proxy
    # (any get_league_rosters call), the caveat is attached here,
    # deterministically -- the first live trade answer used the numbers
    # correctly but left the "crude proxy" label out of its text.
    used_proxy = any(call.get("name") in ("get_league_rosters", "get_waiver_targets") for call in result["tool_calls"])
    storage.record_event(
        "chat", session["username"], config.league_id,
        {"question": body.question, "turn": len(body.messages or []) // 2 + 1,
         "tools": [c.get("name") for c in result["tool_calls"]], "data_gaps": len(result["data_gaps"] or []),
         "error": result["error"], "answer_chars": len(result["recommendation"] or "")},
    )
    return {
        "recommendation": result["recommendation"],
        "reasoning": result["reasoning"],
        "points_proxy_note": POINTS_PROXY_NOTE if used_proxy else None,
        "player_id": result["player_id"],
        # Phase 3.7, verbatim: [{reason, detail, player_name?}] -- [] means fully grounded.
        "data_gaps": result["data_gaps"],
        # Phase 3.6, per player the agent looked up: has_signals / stale / source_season / source_as_of_week.
        "signals_consulted": _signals_consulted(result["tool_calls"]),
        "error": result["error"],
        "league_id": result["league_id"],
        "roster_id": result["roster_id"],
        "messages": _jsonable(result["messages"]),
        "queries_used_today": used,
        "daily_query_cap": cap,
    }
