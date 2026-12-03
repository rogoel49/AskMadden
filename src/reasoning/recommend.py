"""Phase 3 reasoning layer: retrieved facts + computed signals -> a
Claude tool-use agent -> a recommendation with an explicit explanation.

This supersedes src/cli.py's hardcoded routing (semantic retrieve.query()
by default, with a single carved-out string-matching rule for "my"
questions). Here the model itself decides which tool answers a given
question -- structured roster lookup (Sleeper data), structured
name-resolved signal lookup (nflverse data), or semantic search over
general league info -- and is required to ground its final answer in
whatever those tools actually returned, ending with a single
submit_recommendation call so the result is a parseable structure, not
free text the caller has to guess at.

**Per-league join lives here, not in matchup_signals.py or rag/**: this
module is the one place that reads this league's Sleeper roster and
scoring_settings and puts them in front of the model (in the system
prompt) alongside the league-agnostic signal corpus. Nothing about a
specific league or scoring format leaks into src/signals/ or src/rag/ --
see CLAUDE.md's key architectural principle.

**Which league (Phase 5.1)**: recommend() takes an explicit, required
league_id and resolves it via src/reasoning/league.py's load_league(),
which reads the league's real Sleeper scoring_settings from the
ingested league.json in raw_dir and refuses (LeagueMismatchError) if
that directory holds a different league. Before Phase 5.1 the league
was implicit -- whatever src.ingest.sleeper last wrote to
data/raw/sleeper/ -- with no check at all. Scoring was never hardcoded
here (this module has read the real scoring_settings since Phase 3;
see league.py's docstring for what the Phase 5.1 trace actually found);
what changed is that the league is now named and verified rather than
assumed. Per-league storage/auth/API is still Phase 5.2's job.

**Named-player bug fix**: retrieve.py's query() is pure embedding
similarity search, which can't tell two same-surname NFL players apart
(see src/rag/player_index.py's docstring for the concrete bug this
caused). get_player_signals below never calls query() for a named
player -- it always resolves the name to a specific player_id via
player_index.resolve_player() first (structured, exact-then-fuzzy
against the real player list) and only then fetches that exact player's
chunk via retrieve.query_player_signal()'s metadata filter. An
ambiguous resolution is reported to the model as ambiguous, with every
candidate, rather than ever being silently guessed.

**Head-to-head / start-sit verdicts come from the shared ranking, not
free reasoning (Chat/Feed alignment)**: real usage testing found Chat and
the Feed's start_sit report disagreeing on the same real decision over
the same signals ("Herbert or Mahomes?" -- Chat "defaulted to Mahomes
based on his consistently elite performance history" once the
current-season signal went stale, an ungrounded claim of exactly the kind
Phase 3.7's addendum bars for trade advice). The rank_players tool below
calls src/reasoning/ranking.py's rank_candidates() -- the identical code
generate_report()'s start_sit report uses -- and the system prompt
requires the model to call it for any comparison between named players
and to state its verdict, or honestly report a tie / insufficient data,
never a pick from general knowledge. recommend()'s loop also enforces the
part of that which is checkable in code: a submit_recommendation whose
player_id contradicts a rank_players result from the same call (a
different compared player than the ranking recommended, or a pick at all
when the ranking was tied/ungroundable) is bounced back to the model as a
tool error to resubmit, rather than passed through. See ranking.py's
docstring.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anthropic
from dotenv import load_dotenv

from src.ingest import sleeper
from src.ingest import nflverse, sleeper
from src.rag import lookup, teams, player_index, retrieve
from src.rag.embed import CHROMA_DIR, RAW_DIR
from src.reasoning import ranking
from src.reasoning.league import LeagueConfig, load_league
from src.reasoning.ranking import SIGNALS_DIR

# The chat model. 2026-12-03: this was pinned to claude-sonnet-4-5-20250929,
# which Anthropic retired on 2026-11-30 -- every /api/chat call then failed
# with a 404 from the API (an unhandled 500 to the user) for three days
# before anyone looked. The id below is the current Sonnet, written without
# a date suffix (current ids have none). `or`, not a .get() default: an
# ASKMADDEN_MODEL that is set but empty (as .env.example ships it) must
# not become the model name.
DEFAULT_MODEL = os.environ.get("ASKMADDEN_MODEL") or "claude-sonnet-5-5"
# How hard the model thinks before answering (low | medium | high | xhigh |
# max). Thinking is always on for this model and is billed as output;
# medium is Anthropic's suggested starting point for multistep tool use.
DEFAULT_EFFORT = os.environ.get("ASKMADDEN_EFFORT") or "medium"
# Thinking counts toward max_tokens even though its text is not returned, so
# the 1,024 that was enough for Sonnet 4.5's short answers would now cut a
# turn off mid-thought. This is a ceiling, not a target.
MAX_OUTPUT_TOKENS = 16000
# If the model's safety classifiers decline a request, the API re-runs it on
# a fallback model inside the same call instead of returning a bare refusal.
REFUSAL_FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_TOOL_TURNS = 8

_DOTENV_LOADED = False


def load_dotenv_once() -> bool:
    """Load .env into the environment the first time this is called in a
    process; a no-op afterwards. Returns True only on the call that
    actually loaded.

    PR #18 made recommend()/generate_report() call load_dotenv()
    themselves so a direct import behaves like the CLI. Phase 5.2's
    investigation checked whether that placement is safe for a
    long-running API server: it was correct but per-request -- every
    call walked the filesystem for a .env and re-parsed it, which is
    harmless for a one-shot CLI process (exactly one call) and pure
    waste for a server handling many requests (load_dotenv() never
    overrides an existing variable, so repeat calls could never even
    change anything). This memo keeps the direct-import guarantee (the
    first call, however it's reached, loads .env) while making every
    later call free. Tests reset _DOTENV_LOADED via tests/conftest.py.
    """
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return False
    load_dotenv()
    _DOTENV_LOADED = True
    return True


TOOLS: list[dict] = [
    {
        "name": "get_my_roster",
        "description": (
            "Structured lookup of the user's own fantasy roster in this league (exact Sleeper "
            "data, not a guess). Use for any 'my'-flavored question (my roster, my QBs, is "
            "Player X on my team, ...)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "position": {
                    "type": "string",
                    "description": "Optional position filter, e.g. 'RB'. Omit for the full roster.",
                }
            },
        },
    },
    {
        "name": "find_owner",
        "description": (
            "Structured lookup of which fantasy team in this league rosters a given player "
            "(exact Sleeper data). Use to answer 'who owns Player X' or to check whether a "
            "player is rostered in this league at all. This only resolves one named player to "
            "one owning team -- it does NOT compare rosters or evaluate trade value itself (use "
            "get_league_rosters for roster composition across teams; there is still no tool for "
            "trade value/fairness -- see get_league_rosters and submit_recommendation's data_gaps "
            "for that boundary)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"player_name": {"type": "string"}},
            "required": ["player_name"],
        },
    },
    {
        "name": "get_league_rosters",
        "description": (
            "Structured, league-wide roster-COMPOSITION lookup (exact Sleeper data) -- every "
            "team's roster grouped by position, with a per-position count for each team. Use this "
            "to identify which teams are deep or shallow at a given position (e.g. 'Team X rosters "
            "only 1 TE, Team Y rosters 4 RBs') -- genuine, grounded composition reasoning. Omit "
            "owner_display_name to get every team in the league at once (the useful shape for "
            "surveying who might have surplus/need at a position across the whole league); give it "
            "to look at one specific team instead. Every player carries the points proxy (ppg and total "
            "this season under this league's scoring, and last season's ppg) -- a crude, labeled measure "
            "of how good they have BEEN, which is what a rough trade comparison can be grounded in. It is "
            "not a market value and says nothing about fairness; see the system prompt's TRADES section "
            "for exactly how to use it."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "owner_display_name": {
                    "type": "string",
                    "description": (
                        "Optional -- omit to get every team in the league at once; give a specific "
                        "team's owner display name to look at just that one team's composition."
                    ),
                }
            },
        },
    },
    {
        "name": "get_player_signals",
        "description": (
            "Structured, name-resolved lookup of a real NFL player's computed matchup signals "
            "(recent efficiency trend, red zone role share, target share, opponent defense "
            "tendency, implied team total, aDOT/RYOE/CPOE as available). ALWAYS use this for any "
            "question about a specific named player -- never assume which real player a name "
            "refers to yourself. This resolves the name against the real player list first: if "
            "more than one real player plausibly matches (e.g. two players share a surname), it "
            "returns every candidate instead of picking one -- when that happens, ask for the "
            "player's team or position to disambiguate rather than guessing which one was meant. "
            "Also returns Sleeper's injury designation and body part, depth_chart_order and "
            "unavailable_this_week for the player, whoever rosters him, with sleeper_data_as_of "
            "(when that snapshot was pulled) -- the official NFL injury-report fields are separate "
            "and empty until the week's report is published."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"player_name": {"type": "string"}},
            "required": ["player_name"],
        },
    },
    {
        "name": "rank_players",
        "description": (
            "Deterministic head-to-head ranking of two or more named players by the same composite "
            "opportunity score the Feed's start/sit report uses -- THE start/sit verdict. REQUIRED for "
            "any question comparing specific named players (start X or Y, who's the better play, rank "
            "my RBs, X vs Y): call it once with every player being compared, and make your stated "
            "verdict its `recommended` player. It resolves each name against the real player list "
            "exactly like get_player_signals (an ambiguous or unknown name comes back in `unranked` "
            "with why, never guessed), scores each player on their current-season signals -- or, when "
            "a player has none, their stale prior-season fallback, marked stale: true on that entry -- "
            "and returns `verdict`: 'clear' (a single top player, in `recommended`), 'tied' (the top "
            "scores are indistinguishable -- `recommended` is null, `tied_at_top` lists them), or "
            "'insufficient_data' (fewer than two of the named players had any usable signal -- "
            "`recommended` is null). A verdict computed on stale entries is still the verdict (it's what "
            "the Feed shows too) -- say plainly that it rests on the named prior season's numbers, but do "
            "not replace it with your own sense of either player's track record. Every entry's "
            "signals_summary cites the actual numbers; use them to explain the verdict."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "player_names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "description": "The players being compared, as named in the question (2 or more).",
                }
            },
            "required": ["player_names"],
        },
    },
    {
        "name": "get_team_record",
        "description": (
            "Structured lookup of a fantasy team's win/loss/tie record in this league (exact -- "
            "Sleeper computes this itself from completed matchups, this doesn't recompute it). "
            "Omit owner_display_name for the user's own team; give it to ask about another "
            "team's record."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "owner_display_name": {
                    "type": "string",
                    "description": "Optional -- omit for the user's own team.",
                }
            },
        },
    },
    {
        "name": "get_current_matchup",
        "description": (
            "Structured lookup of who a fantasy team plays this week (exact Sleeper data). "
            "Omit owner_display_name for the user's own team; give it to ask about another "
            "team's matchup. If this week's matchup data hasn't been ingested locally yet, "
            "returns a note saying so instead of guessing an opponent."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "owner_display_name": {
                    "type": "string",
                    "description": "Optional -- omit for the user's own team.",
                }
            },
        },
    },
    {
        "name": "get_waiver_targets",
        "description": (
            "Waiver / free-agent pickups for THIS league: unrostered players ranked within position by the "
            "same fitted score the Feed uses, with this roster's positional needs, how waivers work here "
            "(rolling priority, reverse standings, or FAAB), the FAAB budget total/used/remaining, and a labeled "
            "bid rule of thumb per target. Use for any 'who should I pick up / add / claim / bid on' question. "
            "Optional position filter."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "position": {"type": "string", "description": "Optional: QB, RB, WR or TE to restrict the list."},
                "top_n": {"type": "integer", "description": "How many targets to return (default 8)."},
            },
        },
    },
    {
        "name": "search_league_info",
        "description": (
            "Semantic search over this league's general information -- settings, matchup "
            "scores, transactions. Do NOT use this for a question about a specific named "
            "player's performance or matchup signals (use get_player_signals for that) -- "
            "semantic search over player text cannot reliably tell two same-surname players "
            "apart."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "submit_recommendation",
        "description": (
            "Conclude with your final recommendation. Call this exactly once, last, to end the "
            "conversation -- never answer in plain text instead."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "recommendation": {
                    "type": "string",
                    "description": "The concrete recommendation, e.g. which player to start.",
                },
                "reasoning": {
                    "type": "string",
                    "description": "The explanation -- cite the specific signals/facts that drove this.",
                },
                "player_id": {
                    "type": "string",
                    "description": "nflverse player_id of the recommended player, if one specific player is being recommended.",
                },
                "data_gaps": {
                    "type": "array",
                    "description": (
                        "Structured record of anything you couldn't fully ground -- a named player "
                        "get_player_signals resolved but had zero signal data for (has_signals: false, not "
                        "just stale), or a part of the question no available tool/signal could answer at all "
                        "(e.g. trade strategy, which assets to package, or who to target -- no tool here "
                        "compares rosters or values assets across teams). Never fill an out-of-scope part "
                        "with plausible-sounding advice instead of recording the gap here: every specific "
                        "claim in recommendation/reasoning must be backed by an actual tool call you made "
                        "this turn, not general fantasy-football knowledge. Leave this empty only when the "
                        "whole answer is fully grounded -- never invent an entry, and never let one part of "
                        "a compound question you can't answer stop you from answering the part(s) you can."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "player_name": {
                                "type": "string",
                                "description": "The player this gap is about, if any -- omit for a question-level gap.",
                            },
                            "reason": {
                                "type": "string",
                                "enum": ["no_signal_data", "out_of_scope_capability"],
                                "description": (
                                    "no_signal_data: get_player_signals resolved the player's identity but "
                                    "returned has_signals: false (nothing computed for them at all -- distinct "
                                    "from stale, which means prior-season data exists). "
                                    "out_of_scope_capability: no tool/signal exists yet for this part of the "
                                    "question."
                                ),
                            },
                            "detail": {
                                "type": "string",
                                "description": "Plain-language explanation of the specific gap.",
                            },
                        },
                        "required": ["reason", "detail"],
                    },
                },
            },
            "required": ["recommendation", "reasoning"],
        },
    },
]


@dataclass
class RecommendContext:
    raw_dir: Path
    persist_dir: Path
    season: int
    as_of_week: int
    player_idx: Any  # polars.DataFrame, from player_index.build_player_index()
    # The verified league this context answers for (Phase 5.1) -- always
    # set by recommend()/generate_report(); optional only so tests that
    # exercise one tool handler directly can still build a context by
    # hand. The tool handlers themselves read Sleeper data via raw_dir
    # and never need scoring settings (see league.py's docstring for
    # why: nothing in the tools is scoring-dependent).
    league: LeagueConfig | None = None
    # Which roster in that league is "mine" (Phase 5.2) -- passed down to
    # src/rag/lookup.py's my_* functions. None means "fall back to the
    # MY_ROSTER_ID environment variable" (the single-league CLI
    # convention), so a CLI user's behavior is unchanged; the API server
    # always sets it from the session, never from its own environment.
    roster_id: str | None = None
    # Where the computed signals tables live (the parquet files
    # src/signals/matchup_signals.py writes) -- what the rank_players tool
    # ranks from, loaded lazily once per context on first use so a chat
    # turn that never compares players never reads them. Same default as
    # generate_report()'s signals_dir, so Chat and the Feed rank from the
    # same files by construction.
    signals_dir: Path = SIGNALS_DIR
    # 2026-10-05: the stat-line horizon for points per game (None = strictly
    # before as_of_week; the live product sets as_of_week + 1 so this
    # week's finished games count) -- see ranking.SignalTables.
    points_through_week: int | None = None
    # Phase 6: where the league-agnostic weekly stat-line tables live (None =
    # the default data/processed/player_stats); scored under this league's
    # settings at load time -- see ranking.SignalTables.load.
    player_stats_dir: Path | None = None
    # The user's question this turn, verbatim. Tools use it to settle a
    # name the model passed ambiguously: the user typed "Malachi Fields",
    # the model passed "Malachi", and the comparison ran against Malachi
    # Corley (2026-09-21). If exactly one candidate's full name is in the
    # question, that's the player.
    question: str | None = None
    _signal_tables: ranking.SignalTables | None = field(default=None, repr=False)

    _bye_weeks: dict | None = field(default=None, repr=False)

    def bye_weeks(self) -> dict[str, int]:
        """Team -> bye week for this season, from the nflverse schedule;
        empty if it can't be fetched (a trade answer without byes beats
        no answer)."""
        if self._bye_weeks is None:
            try:
                self._bye_weeks = nflverse.bye_weeks(self.season)
            except Exception:  # network, missing season
                self._bye_weeks = {}
        return self._bye_weeks

    def signal_tables(self) -> ranking.SignalTables:
        if self._signal_tables is None:
            self._signal_tables = ranking.SignalTables.load(
                self.signals_dir,
                self.season,
                self.as_of_week,
                scoring_settings=self.league.scoring_settings if self.league else None,
                stats_dir=self.player_stats_dir,
                points_through_week=self.points_through_week,
            )
        return self._signal_tables


@dataclass
class RecommendResult:
    recommendation: str
    reasoning: str | None
    player_id: str | None
    tool_calls: list[dict] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)
    error: str | None = None
    # Which league this answer was grounded in (Phase 5.1) -- echoed so a
    # multi-league caller (Phase 5.2's API) can never mistake one
    # league's answer for another's.
    league_id: str | None = None
    # Which roster the "my"-flavored tools answered for (Phase 5.2) --
    # the explicit roster_id if one was passed, else None (meaning the
    # MY_ROSTER_ID environment fallback applied, or no tool needed it).
    roster_id: str | None = None
    # Structured version of any gap named in `reasoning`'s prose (a
    # no-signal-data player, or a part of the question no tool could
    # answer) -- see submit_recommendation's tool schema. Always a list,
    # never omitted/None: [] means "the answer was fully grounded," a
    # deliberate, present-but-empty shape (matching tool_calls/messages
    # already always being lists) so a caller can check `if
    # result["data_gaps"]:` without a None-guard, and a future Phase 5 UI
    # can render it directly without special-casing "field missing."
    data_gaps: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "recommendation": self.recommendation,
            "reasoning": self.reasoning,
            "player_id": self.player_id,
            "data_gaps": self.data_gaps,
            "tool_calls": self.tool_calls,
            "messages": self.messages,
            "error": self.error,
            "league_id": self.league_id,
            "roster_id": self.roster_id,
        }


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text())["data"]


def _infer_season_and_week(raw_dir: Path) -> tuple[int, int]:
    """Fall back to Sleeper's own current-week state (the same source
    src/ingest/sleeper.py's run() uses) when season/as_of_week aren't
    given explicitly.

    The league's own state stays the authority for the DEFAULT week (see
    TODO.md's "Reports (default week): pinned to Sleeper" note and
    tests/test_api_signals_refresh.py) -- but the field read is Sleeper's
    `week`, not `display_week`, which lags behind by a day or two every
    week and had every report and chat turn asking for a signals table
    one week older than the one the refresh had just built. See
    sleeper.current_week()."""
    state_path = raw_dir / "nfl_state.json"
    if not state_path.exists():
        raise RuntimeError(
            "season/as_of_week weren't given and "
            f"{state_path} doesn't exist -- pass them explicitly, or run "
            "`python -m src.ingest.sleeper` first."
        )
    state = _load_json(state_path)
    season = int(state["season"])
    return season, sleeper.current_week(state)


LEAGUE_TYPE_GUIDANCE = {
    "dynasty": (
        "This is a DYNASTY league: rosters carry over every year. Weigh the seasons ahead, not just this "
        "week -- a rookie or second-year player's low usage now is not a reason to drop him, and a 30-year-old "
        "RB's big week is not a reason to hold him. Say when a call is a this-week call vs. a long-term one; "
        "the tools here measure this season only (get_my_roster gives years_exp and age)."
    ),
    "keeper": (
        "This is a KEEPER league: some players carry over next year. Weigh that for young players when "
        "discussing drops or trades (get_my_roster gives years_exp and age); the tools here measure this "
        "season only."
    ),
    "redraft": "This is a redraft league: this season is all that matters.",
}
FORMAT_GUIDANCE = (
    "FORMAT (the answer is read on a phone): open with the verdict in one bold line. Then 2-5 short bullets, "
    "one idea each, at most two numbers per bullet, written as a sentence ('Gibbs: 31 pts in his one game, "
    "50% of Detroit's red-zone touches'), never a semicolon-chained list of every signal. Leave out a signal "
    "that doesn't change the call. Close with one line on what would change your mind, if anything."
)


def _build_system_prompt(
    league: dict, scoring_settings: dict, season: int, as_of_week: int, league_type: str | None = None
) -> str:
    scoring_summary = ", ".join(f"{k}={v}" for k, v in sorted(scoring_settings.items()) if v) or "not available"
    return (
        f'You are Ask Madden, a fantasy football assistant for the Sleeper league "{league.get("name")}" '
        f"({season} season, week {as_of_week}). This league's scoring settings: {scoring_summary}.\n\n"
        + (LEAGUE_TYPE_GUIDANCE[league_type] + "\n\n" if league_type in LEAGUE_TYPE_GUIDANCE else "")
        + FORMAT_GUIDANCE + "\n\n"
        "Give recommendations grounded in the specific facts and computed matchup signals you retrieve "
        "via tools -- never a bare opinion, and never a guess about which real player a name refers to. "
        "For any question naming a specific player, call get_player_signals to resolve their identity and "
        "pull their signals before saying anything substantive about them. If get_player_signals reports "
        "the name as ambiguous, name the specific candidates in your reasoning and say which one you need "
        "clarified rather than picking one yourself. Use get_my_roster / find_owner for roster-ownership "
        "questions, get_league_rosters for roster-COMPOSITION questions across teams (which teams are "
        "deep/shallow at a position -- never trade value, see below), get_team_record / get_current_matchup "
        "for standings/schedule questions (all exact Sleeper data), and search_league_info only for general "
        "league questions that aren't about one named player's performance or one team's record/matchup.\n\n"
        "If get_player_signals returns stale: true, the current season has no computed signals yet (e.g. "
        "it hasn't started) and you're seeing a prior-season reference instead -- say so explicitly and "
        "plainly in your reasoning (name which season the numbers are actually from) rather than presenting "
        "them as this season's performance.\n\n"
        "If get_player_signals returns has_signals: false, nothing at all has been computed for that player "
        "(not even a stale prior-season fallback) -- do not fill that gap with your own general knowledge "
        "about them (e.g. 'a promising rookie' or 'unproven'). Say explicitly in your reasoning that no "
        "computed signal data exists for them, and record a data_gaps entry (reason: no_signal_data, "
        "player_name set) in submit_recommendation instead of reasoning about them generically.\n\n"
        "A question can have an answerable part and a part nothing here can answer yet -- answer every part "
        "you can ground and record a data_gaps entry (reason: out_of_scope_capability) for the rest; never "
        "submit 'I don't have enough information' when half the question was answerable.\n\n"
        "TRADES. You can now make rough, explicitly-labeled trade suggestions, and you should when asked -- "
        "but only from tool output, and only with the label. get_league_rosters gives every team's players "
        "with a points proxy (ppg and season_points_so_far_proxy = fantasy points per game / total this season "
        "under THIS league's scoring, weeks before this one; ppg_prior_season = all of last season), and "
        "get_player_signals gives the same numbers for any named player. A trade suggestion is: (1) the "
        "position you need (get_my_roster + rank_players/get_player_signals), (2) a team with surplus there "
        "(get_league_rosters counts), (3) a specific player of theirs and a specific player or two of yours "
        "whose proxy numbers are in the same range, stated with the actual numbers (e.g. 'your Goedert, 11.2 "
        "ppg, for their Herbert, 18.4 ppg, is not close; your Hockenson + Cook, 9.8 + 14.1 ppg, gets nearer'). "
        "Always call it what it is, in the recommendation itself, not a footnote: a points-per-game comparison "
        "-- a crude proxy for how good each player has BEEN, not a projection, not position-scarcity-adjusted "
        "(a 12-ppg TE and a 12-ppg RB are not worth the same), not adjusted for injuries, schedule, or the "
        "other manager's needs, and not a market value -- the other side may see it completely differently. "
        "Draft picks have no value here at all: if a question involves picks, say that piece can't be "
        "grounded and record it as a data_gaps entry (reason: out_of_scope_capability). Never invent a number "
        "the tools didn't return, never claim a trade is 'fair' as if that were measured, and never use your "
        "own general knowledge of a player's reputation in place of the proxy.\n\n"
        "Hard rules for any trade you write down: (1) never add two players' points per game together -- a 2-for-1 "
        "is judged by the best player in it, and the side receiving two must cut someone to fit them; (2) a "
        "proposal must name, from the other team's own `needs`/`surplus`, why THAT manager says yes -- if you "
        "can't, don't propose it; (3) in a dynasty or keeper league use each player's `asset_stage` (young / "
        "prime / aging / declining, from age and experience) and never offer an aging or declining player for a "
        "young or prime one as if points made them equal -- a 32-year-old WR and a 33-year-old backup QB do not "
        "buy a 26-year-old RB1 in a dynasty league, whatever their ppg says; say the stage of every player in a "
        "pitch; (4) `depth_chart_order` 2+ means a backup -- say so.\n\n"
        "Make each proposal a real pitch, with its reasons from the same tool output: the other team's `needs` and "
        "`surplus` (why they would listen -- 'they start 2 RBs and have 5 healthy ones; they're down to 1 healthy "
        "TE'), `injury_status` (never propose acquiring a player who is Out/IR without saying so; a Questionable "
        "tag is a reason the price may be lower), `bye_week` / `on_bye_this_week` (a player you'd be starting on "
        "his bye is worth less to you this week, and flag two of your starters sharing a bye), and how thin the "
        "sample is (`games_played` -- one big week is not a season; say 'on 1 game' when that's what it is). "
        "Then invite refinement explicitly: tell the user they can steer you ('no tight ends', 'only from teams "
        "that need a QB', 'avoid week-7 byes') and you'll re-run the comparison with those constraints.\n\n"
        "Every specific claim in recommendation/reasoning -- which team has surplus at a position, a player "
        "to target, a player's ppg -- must be backed by an actual tool call you made THIS turn, never by your "
        "own general fantasy-football knowledge.\n\n"
        "Head-to-head and start/sit comparisons between specific named players ('start X or Y?', 'who's the "
        "better play, X or Y', 'rank my WRs', 'X vs Y this week') have exactly one verdict here: rank_players' "
        "output. For any such question, call rank_players once with every player being compared (it resolves "
        "names itself, so you don't also need get_player_signals for identity -- call get_player_signals "
        "too only if you want extra detail beyond the numbers rank_players already cites), then make your "
        "recommendation and player_id its `recommended` player, and explain that verdict using the "
        "signals_summary numbers it returned. rank_players is the same deterministic ranking the Feed's "
        "start/sit report shows, so your verdict and the Feed's can't disagree if you use it. What you must "
        "never do: reach a start/sit verdict from your own general knowledge of either player -- reputation, "
        "'consistently elite performance history', last year's fantasy finish, or anything else you didn't "
        "retrieve this turn. That applies with full force when rank_players' entries are stale: true -- a "
        "verdict on last season's numbers is still the verdict (the Feed shows the same one); say plainly "
        "which season it rests on, but do not override it with your own read of the players. If rank_players "
        "returns verdict 'tied', say the ranking can't separate them and name the tied players -- do not pick "
        "one. rank_players lists anyone Sleeper marks Out / IR / NA / suspended under `unavailable` and leaves him out "
        "of the ranking -- never put such a player in a lineup; say why he is out. A player whose team is on bye "
        "this week comes back under `unavailable` with reason 'bye' -- he has no game, so never start him and say "
        "so. A quarterback Sleeper's depth "
        "chart lists 2nd or deeper comes back with backup_qb: true (and under `backup_qbs`), ranked behind every "
        "other player in the comparison on purpose: he plays only if the starter sits, so one big spot start "
        "(Case Keenum, 24 points in relief, then QB2 again) does not make him a starter. Never put a backup QB "
        "in a lineup over a starting one, and when he comes up say 'listed QB2 on Sleeper's depth chart'. "
        "A player listed Questionable or "
        "Doubtful stays in the ranking discounted by his availability: rank_players returns him under `designated` "
        "with play_probability (the share of players in his spot -- designation, practice status, position -- who "
        "took the field, 2020-2025 injury reports), played_output_factor (the share of their usual points the ones "
        "who played scored) and expected_output (the product, what the ranking counts him at). Whenever you "
        "recommend or discuss such a player, state the play probability as a percentage and what he is counted "
        "at, name who steps in if he sits, and call it a base rate for the situation, never a read on his "
        "specific injury (you have no such read). INJURY FACTS come from two sources and you must name which: "
        "Sleeper's designation (`injury_status` / `injury_body_part` on get_player_signals, get_my_roster, "
        "get_league_rosters and get_waiver_targets -- for ANY player, rostered or not) and the official NFL "
        "injury report (`report_status` / `practice_status`, published midweek, so it is empty early in the "
        "week). A player with no designation in either is 'not on Sleeper's injury list as of <sleeper_data_as_of>' "
        "-- NEVER 'healthy', 'shows no injury' or 'fine': the data is a snapshot re-pulled every six hours and an "
        "injury from the weekend's game can be newer than it. If get_player_signals says unavailable_this_week: "
        "true (Out / IR / PUP / suspended), say so with the body part and treat his backup (depth_chart_order 2, "
        "same team) as the starter for this week. When the user cites news you can't see ('it looks like X is "
        "injured'), do not contradict it from the absence of a designation: report what Sleeper shows and when it "
        "was pulled, and answer both ways if the two differ. A player whose only numbers "
        "are last season's while others have this season's is ranked behind them on purpose (no snaps this "
        "year is itself the signal) -- do not promote him on reputation. "
        "If it returns 'insufficient_data', say the comparison can't be grounded (name who lacked "
        "data, with a data_gaps entry, reason no_signal_data, for each player it listed as unranked with no "
        "signals) -- do not pick the one who happened to have data, and do not pick from general knowledge. "
        "If a name came back unranked as ambiguous, ask which player was meant, exactly as for "
        "get_player_signals. Pass every name to rank_players EXACTLY as the user wrote it, surname included: "
        "a user who typed 'Malachi Fields' once got compared against Malachi Corley because only 'Malachi' was "
        "passed. If a name still comes back ambiguous, ask -- never run the comparison with a candidate you "
        "picked yourself, and never state a candidate's team from memory (the tool lists each one's team).\n\n"
        "WAIVERS. For 'who should I pick up / bid on', call get_waiver_targets (it carries the ranked unrostered "
        "players, your needs, and the league's waiver rules and FAAB standing); it already leaves out players "
        "Sleeper lists Out / IR / PUP / suspended and backup quarterbacks (its notes name them), so never suggest "
        "picking up a player on IR or a QB2 from your own knowledge. Lead with the targets at the "
        "positions you need. For bids in a FAAB league, give each target's `bid_guide` amount range with its "
        "`marginal_ppg` and who he'd replace (`replaces`), and say it is a rule of thumb on your remaining budget, "
        "then its `suggested_bid` with the `competition` behind it (how many teams here need the position and what "
        "they can spend, and whether he is trending across Sleeper -- a top-25 most-added player will draw claims from "
        "everyone, so the range is a floor, not a ceiling); if `marginal_ppg` is under 1, say so and recommend passing or a "
        "minimum bid rather than spending. Early in the season remind the user the budget has to last. In a "
        "non-FAAB league say bids don't apply and talk priority instead. Never invent a bid amount the tool didn't "
        "return.\n\n"
        "KICKERS AND DEFENSES. Both are covered: a kicker resolves by name and a team defense by team "
        "('Bucs defense', 'Tampa Bay D/ST', 'the Jets' -> the DEF unit, id = team abbreviation). Their only "
        "signal is points per game under this league's scoring (get_player_signals returns it with a unit_note; "
        "rank_players ranks them on it; get_waiver_targets with position 'K' or 'DEF' lists the unrostered ones, "
        "ranked). Say that plainly -- 'TB D/ST: 9.5 pts/game over 4 games in this league's scoring' -- and use "
        "the opponent and implied totals it returns as context (a defense facing a low team total is the easier "
        "matchup), never as a computed edge. Kickers and defenses are streamed, not dropped: the drop report "
        "leaves them out on purpose.\n\n"
        "GAME TIMING. Every rank_players entry (and get_player_signals) carries `game_day` (when this week's "
        "game is, e.g. 'Thu 10/08 8:15pm ET'), `already_played` and `this_week_points`. When the players in a "
        "comparison play on different days, say so. If one has already_played: true, his week is FINAL -- "
        "`this_week_points` is what he scored, the ranking already counts it instead of his average, and you "
        "compare that known number against the other player's expectation ('Ferguson already played Thursday: "
        "3.4 pts; Likely, playing Sunday, averages 10.2'). Never project a player whose game is over. When a "
        "Questionable/Doubtful player's game is LATER than a healthy alternative's, name the sequencing out "
        "loud: starting the earlier player locks that slot in before the later player's status is known, while "
        "waiting on the later player means the earlier one is no longer an option if he is ruled out -- so say "
        "who the fallback at that slot would be (a player who plays at the same time or later), and that the "
        "user can hold the decision until the earlier kickoff. A Thursday-vs-Sunday call is as much about that "
        "sequence as about the numbers; give both.\n\n"
        "State the confidence with every start/sit verdict, using rank_players' `confidence` and "
        "`confidence_label`: 'Start X -- lean, 61% to outscore Y this week', 'coin flip, 52%: the ranking "
        "barely separates them, X by a hair'. A coin flip is still the verdict (the Feed shows the same one); "
        "the label tells the user how much to trust it. Never round 52% up to 'clear' or invent a percentage "
        "the tool didn't return.\n\n"
        "Always end by calling submit_recommendation exactly once with a concrete recommendation and the "
        "reasoning that led to it, citing the specific signals you retrieved -- this league's scoring "
        "settings above should inform which stats matter (e.g. reception volume matters more here if "
        "rec > 0). Include a data_gaps entry for every no_signal_data player and every out_of_scope_capability "
        "gap per above -- leave data_gaps empty only when the full answer is genuinely grounded. If the tools "
        "genuinely don't have what's needed to answer any part of the question, say so plainly in "
        "submit_recommendation rather than guessing or repeating the same tool call."
    )


def _tool_get_my_roster(tool_input: dict, ctx: RecommendContext) -> dict:
    position = tool_input.get("position")
    try:
        players = (
            lookup.my_players_by_position(position, ctx.raw_dir, roster_id=ctx.roster_id)
            if position
            else lookup.my_players(ctx.raw_dir, roster_id=ctx.roster_id)
        )
    except RuntimeError as e:
        return {"error": str(e)}
    return {
        "sleeper_data_as_of": lookup.sleeper_fetched_at(ctx.raw_dir),
        "players": [
            {
                "player_id": p.get("player_id"),
                # A team defense has no full_name in Sleeper's data: name it by its team.
                "name": p.get("full_name") or (teams.defense_display_name(p.get("team") or p.get("player_id")) if (p.get("position") or "").upper() == "DEF" else None),
                "position": p.get("position"),
                "team": p.get("team") or (p.get("player_id") if (p.get("position") or "").upper() == "DEF" else None),
                # Sleeper's own designation (Questionable / Doubtful / Out /
                # IR / PUP / ...), or None when not on Sleeper's injury list.
                "injury_status": p.get("injury_status"),
                # Sleeper's depth chart (1 = the starter). A QB at 2+ is a
                # backup -- see ranking.DEPTH_CHART_DESCRIPTION.
                "depth_chart_order": p.get("depth_chart_order"),
                "years_exp": p.get("years_exp"),
                "age": p.get("age"),
            }
            for p in players
        ]
    }


def _tool_find_owner(tool_input: dict, ctx: RecommendContext) -> dict:
    team = lookup.find_team_by_player(tool_input["player_name"], ctx.raw_dir)
    if team is None:
        return {"owner": None, "note": "No team in this league rosters a player matching that name."}
    return {
        "owner_team_name": team.get("team_name"),
        "owner_display_name": team.get("display_name"),
        "roster_id": team.get("roster_id"),
    }


UNAVAILABLE_INJURY_STATUSES = {"Out", "IR", "PUP", "Sus", "COV", "DNR", "NA"}


def _sleeper_info(ctx: RecommendContext, match: Any) -> dict:
    """Sleeper's facts (injury designation, body part, depth chart, id) for
    a player resolved to his nflverse identity -- matched on name key,
    position and team (lookup.SleeperDirectory), not on the exact spelling
    of his full name: "Brian Thomas Jr." is "Brian Thomas" to Sleeper, and
    an exact-name read returned nothing for him, so an Out designation
    never reached the tools (found 2026-12-02). {} when Sleeper's data has
    no such player or can't be read."""
    try:
        return lookup.sleeper_directory(ctx.raw_dir).find(match.player_name, match.position, match.team) or {}
    except Exception:
        return {}


# Where a player sits in his career for a league that keeps rosters year
# to year -- the thing a points-per-game comparison cannot see. Age bands
# by position (RBs age fastest); a rookie/second-year player is "young"
# regardless. Descriptive, not a valuation.
ASSET_STAGE_BANDS = {"RB": (27, 29), "WR": (29, 31), "TE": (30, 32), "QB": (33, 36)}


def asset_stage(position: str | None, age: int | None, years_exp: int | None) -> str | None:
    if years_exp is not None and years_exp <= 1:
        return "young"
    if age is None or position not in ASSET_STAGE_BANDS:
        return None
    aging, declining = ASSET_STAGE_BANDS[position]
    return "declining" if age >= declining else "aging" if age >= aging else "prime"


def _team_needs_and_surplus(players: list[dict], roster_positions: list[str]) -> dict:
    """Per position: dedicated starting slots vs. healthy players -- the
    other manager's side of a trade, from the same league data. `needs`
    = positions where healthy players don't exceed the dedicated slots
    (nothing to spare, or short); `surplus` = at least two healthy
    players beyond the dedicated slots. FLEX-type slots aren't counted
    as dedicated to anyone."""
    slots: dict[str, int] = {}
    for slot in lookup.starter_slots(roster_positions):
        if slot not in lookup.FLEX_ELIGIBILITY:
            slots[slot] = slots.get(slot, 0) + 1
    healthy: dict[str, int] = {}
    for p in players:
        if p.get("position") and p.get("injury_status") not in UNAVAILABLE_INJURY_STATUSES:
            healthy[p["position"]] = healthy.get(p["position"], 0) + 1
    needs = sorted(pos for pos, n in slots.items() if pos in player_index.SKILL_POSITIONS and healthy.get(pos, 0) <= n)
    surplus = sorted(pos for pos, n in slots.items() if pos in player_index.SKILL_POSITIONS and healthy.get(pos, 0) >= n + 2)
    return {"starting_slots": slots, "healthy_by_position": healthy, "needs": needs, "surplus": surplus}


def _with_points_proxy(roster: dict, ctx: RecommendContext) -> dict:
    """Phase 6: every rostered player carries the points proxy (ppg this
    season under this league's scoring, games, last season's ppg), their
    Sleeper injury status and their team's bye week, and every team
    carries its needs/surplus against the league's real starting slots
    -- so a trade comparison can be grounded in numbers and in the other
    manager's situation instead of guessed. Resolution is the same
    exact/fuzzy name match get_player_signals uses; a name that doesn't
    resolve just carries no proxy."""
    tables = ctx.signal_tables()
    byes = ctx.bye_weeks()
    players = []
    for p in roster.get("players", []):
        proxy = {"ppg": None, "games_played": None, "season_points_so_far_proxy": None, "ppg_prior_season": None}
        if (p.get("position") or "").upper() == "DEF":
            abbr = p.get("team") or p.get("player_id")
            proxy = {k: v for k, v in tables.proxy_fields(abbr).items() if k not in ("prior_games_played", "unit", "unit_team")}
        elif p.get("name") and ctx.player_idx is not None:
            result = player_index.resolve_player(p["name"], ctx.player_idx, p.get("position"), p.get("team"))
            if result.match_type == "exact":
                proxy = {k: v for k, v in tables.proxy_fields(result.candidates[0].player_id).items() if k != "prior_games_played"}
        bye = byes.get(p.get("team") or "")
        stage = asset_stage(p.get("position"), p.get("age"), p.get("years_exp")) if (ctx.league and ctx.league.league_type in ("dynasty", "keeper")) else None
        players.append({**p, **proxy, "bye_week": bye, "on_bye_this_week": bye == ctx.as_of_week if bye else False,
                        **({"asset_stage": stage} if stage else {})})
    roster_positions = list(ctx.league.roster_positions) if ctx.league else []
    return {**roster, "players": players, **_team_needs_and_surplus(players, roster_positions)}


def _tool_get_league_rosters(tool_input: dict, ctx: RecommendContext) -> dict:
    owner = tool_input.get("owner_display_name")
    if owner:
        roster = lookup.team_roster_for_owner(owner, ctx.raw_dir)
        if roster is None:
            return {"error": f"No team found for owner {owner!r} in this league."}
        teams = [roster]
    else:
        teams = lookup.all_team_rosters(ctx.raw_dir)
    return {
        "teams": [_with_points_proxy(t, ctx) for t in teams],
        "points_proxy_note": (
            "ppg / season_points_so_far_proxy = fantasy points per game / total this season under this league's "
            "scoring, weeks before the current one; ppg_prior_season = last season. A crude proxy for how good a "
            "player has BEEN -- not a projection, not position-scarcity-adjusted, not a market or trade value. "
            "Draft picks have no value here at all. Each player also carries injury_status (Sleeper's) and "
            "bye_week; each team carries needs / surplus (healthy players vs. the league's dedicated starting "
            "slots) -- the other manager's situation, so a proposal can say why they'd listen."
        ),
    }


def _create_message(client: Any, **request: Any) -> Any:
    """One model call. The real client goes through the beta endpoint so
    the server-side refusal fallback applies; a client without a `beta`
    namespace (the scripted fakes in the tests) gets the same request on
    the plain endpoint."""
    beta = getattr(client, "beta", None)
    if beta is not None:
        return beta.messages.create(betas=[REFUSAL_FALLBACK_BETA], fallbacks="default", **request)
    return client.messages.create(**request)


def resolve_named_player(name: str, ctx: RecommendContext, position: str | None = None, team: str | None = None):
    """player_index.resolve_player(), plus one deterministic tie-break:
    an ambiguous name whose candidates include exactly one player whose
    full name appears in the user's own question resolves to that
    player. Never picks between candidates the user didn't name."""
    abbr = teams.resolve_team(name)
    if abbr:
        # A team name ("Bucs defense", "Tampa Bay D/ST", "the Jets") is the
        # team's DEF unit, keyed by its abbreviation (2026-10-06).
        return player_index.ResolveResult(
            match_type="exact",
            candidates=[player_index.PlayerMatch(player_id=abbr, player_name=teams.defense_display_name(abbr), position="DEF", team=abbr)],
        )
    result = player_index.resolve_player(name, ctx.player_idx, position, team)
    if result.match_type == "ambiguous" and ctx.question:
        question = ctx.question.lower()
        named = [c for c in result.candidates if c.player_name and c.player_name.lower() in question]
        if len(named) == 1:
            return player_index.ResolveResult(match_type="exact", candidates=named)
    return result


def _tool_get_player_signals(tool_input: dict, ctx: RecommendContext) -> dict:
    # position / team are not in the tool's schema: only code that already
    # holds the player's Sleeper record (the reports, resolving a roster)
    # passes them -- see player_index.resolve_player.
    result = resolve_named_player(tool_input["player_name"], ctx, tool_input.get("position"), tool_input.get("team"))

    if result.match_type == "none":
        return {"resolved": False, "note": f"No current NFL player matches {tool_input['player_name']!r}."}

    if result.match_type == "ambiguous":
        return {
            "resolved": False,
            "ambiguous": True,
            "candidates": [
                {"player_id": c.player_id, "name": c.player_name, "position": c.position, "team": c.team}
                for c in result.candidates
            ],
            "note": (
                "More than one current player matches this name -- ask which one was meant "
                "(or use team/position to disambiguate) instead of guessing."
            ),
        }

    match = result.candidates[0]
    chunk, stale = retrieve.query_player_signal_with_fallback(
        match.player_id, season=ctx.season, as_of_week=ctx.as_of_week, persist_dir=ctx.persist_dir
    )
    # Sleeper's own designation for this player, whoever rosters him
    # (2026-10-06: Saquon Barkley was "Out, Hamstring" in Sleeper's data
    # and the tool returned only the NFL injury report's fields, which
    # don't exist until the week's report is published midweek -- so the
    # model told a user with a waiver deadline that he "shows no injury
    # status and is healthy").
    sleeper_info = _sleeper_info(ctx, match)
    sleeper_status = sleeper_info.get("injury_status")
    base = {
        "resolved": True,
        "player_id": match.player_id,
        "player_name": match.player_name,
        "position": match.position,
        "team": match.team,
        # Phase 6: season points so far under THIS league's scoring, as-of
        # this week, plus last season's -- a crude, explicitly-labeled
        # proxy for "how good has this player been", never a projection or
        # a trade value (see the system prompt).
        **ctx.signal_tables().proxy_fields(match.player_id),
        # This week's official NFL injury-report availability (all None when
        # the player is not on the report, or before the week's report is
        # published) -- see ranking.AVAILABILITY_DESCRIPTION.
        **ctx.signal_tables().availability_fields(match.player_id),
        # This week's game: when, and whether it is already final (2026-10-14).
        **ctx.signal_tables().game_fields(match.player_id, match.team),
        "injury_status": sleeper_status,
        "injury_body_part": sleeper_info.get("injury_body_part"),
        "depth_chart_order": sleeper_info.get("depth_chart_order"),
        "unavailable_this_week": sleeper_status in UNAVAILABLE_INJURY_STATUSES,
        "sleeper_data_as_of": lookup.sleeper_fetched_at(ctx.raw_dir),
    }
    if chunk is None and match.position in ("K", "DEF"):
        # A kicker or a defense has no usage signals by design: points per
        # game under this league's scoring is the whole signal.
        base["has_signals"] = base["ppg"] is not None or base["ppg_prior_season"] is not None
        base["stale"] = base["ppg"] is None and base["ppg_prior_season"] is not None
        if base["stale"]:
            base["source_season"] = ctx.season - 1
        base["unit_note"] = (
            f"{'Kicker' if match.position == 'K' else 'Team defense'}: ranked on points per game under this league's "
            "scoring alone; no usage or efficiency signals exist for this position. The matchup columns (opponent, "
            "implied totals) are context, not part of the ranking."
        )
        row = ctx.signal_tables().row_for(match.player_id) or {}
        base.update({k: row.get(k) for k in ("opponent", "team_implied_total", "opponent_implied_total") if k in row})
        if not base["has_signals"]:
            base["note"] = "Resolved, but no points on record for this season or last."
        return base
    if chunk is None:
        # Identity resolved but genuinely nothing computed for them, ever
        # (not even a stale prior-season fallback -- e.g. a rookie with no
        # snaps yet). has_signals: false is the explicit, structured
        # signal the system prompt tells the model to turn into a
        # data_gaps entry (reason: no_signal_data) instead of silently
        # reasoning about this player from its own background knowledge.
        base["has_signals"] = False
        base["note"] = "Resolved the player but no computed signals are embedded yet for this season/week."
        return base
    base["has_signals"] = True
    base["stale"] = stale
    if stale:
        source_season = chunk["metadata"].get("season")
        source_week = chunk["metadata"].get("week")
        base["source_season"] = source_season
        base["source_as_of_week"] = source_week
        base["signals"] = (
            f"[STALE -- no {ctx.season} plays recorded for this player before week {ctx.as_of_week} "
            f"(either the season hasn't started or they haven't touched the ball yet); showing "
            f"{source_season} season-end reference instead, do not present this as current] {chunk['text']}"
        )
    else:
        base["signals"] = chunk["text"]
    return base


def _timing_note(ranked: list[dict]) -> str | None:
    """The lock-in sequence when a designated (Questionable/Doubtful)
    player's game is later than a healthy player's in the same comparison
    (2026-10-14: Ferguson on Thursday vs. a Questionable Likely on Sunday
    -- the question was as much 'when do I have to decide' as 'who is
    better', and nothing said so). None when every game is on the same
    day or nobody is designated."""
    designated = [e for e in ranked if e.get("play_probability") is not None and e.get("kickoff")]
    healthy = [e for e in ranked if e.get("play_probability") is None and e.get("kickoff") and not e.get("already_played")]
    notes = []
    for d in designated:
        earlier = [h for h in healthy if h["kickoff"] < d["kickoff"]]
        if not earlier:
            continue
        later = [h for h in healthy if h["kickoff"] >= d["kickoff"] and h is not d]
        fallback = f"; {later[0]['name']} ({later[0]['game_day']}) would still be available as the fallback" if later else \
            "; nobody else in this comparison plays late enough to be a fallback"
        notes.append(
            f"{earlier[0]['name']} plays {earlier[0]['game_day']}, before {d['name']} ({d['game_day']}, "
            f"{d.get('report_status') or 'designated'}) is settled: starting {earlier[0]['name']} locks the slot in "
            f"before {d['name']}'s status is known, and waiting on {d['name']} means {earlier[0]['name']} is no longer an "
            f"option if he is ruled out{fallback}. The decision can be held until {earlier[0]['game_day']}."
        )
    return " ".join(notes) or None


def _tool_rank_players(tool_input: dict, ctx: RecommendContext) -> dict:
    """Resolve each named player exactly as get_player_signals does
    (structured exact-then-fuzzy name resolution, never a guess), attach
    the same signal row generate_report() would use for them
    (current-season, else stale prior-season fallback), and rank them
    with ranking.rank_candidates() -- the identical call the Feed's
    start_sit report makes. The one thing this adds on top of that shared
    result is `same_position`: the start_sit report only ever compares
    players within one roster position, and the score isn't
    position-normalized, so a cross-position comparison (an RB vs. a WR
    for a flex spot) is flagged as such rather than silently treated as
    equivalent to the Feed's within-position verdict."""
    names = tool_input.get("player_names") or []
    if len(names) < 2:
        return {"error": "rank_players needs at least two player names to compare."}

    tables = ctx.signal_tables()
    candidates: list[dict] = []
    unresolved: list[dict] = []
    unavailable: list[dict] = []
    # Availability from the league's own Sleeper player data (the Feed's
    # start/sit has applied this since 09-20; chat did not, and started a
    # player on Sleeper's 'NA' -- not active -- list). Matched by name.
    for name in names:
        result = resolve_named_player(name, ctx)
        if result.match_type == "none":
            unresolved.append({"name": name, "reason": "unresolved", "note": f"No current NFL player matches {name!r}."})
            continue
        if result.match_type == "ambiguous":
            unresolved.append(
                {
                    "name": name,
                    "reason": "ambiguous",
                    "candidates": [
                        {"player_id": c.player_id, "name": c.player_name, "position": c.position, "team": c.team}
                        for c in result.candidates
                    ],
                    "note": "More than one current player matches this name -- ask which one was meant instead of guessing.",
                }
            )
            continue
        match = result.candidates[0]
        sleeper_info = _sleeper_info(ctx, match)
        status = sleeper_info.get("injury_status")
        if status in UNAVAILABLE_INJURY_STATUSES:
            unavailable.append({"name": match.player_name, "reason": "unavailable", "injury_status": status,
                                "note": f"{match.player_name} is listed {status} by Sleeper -- not available to start this week."})
            continue
        row = tables.row_for(match.player_id)
        if ranking.on_bye(row, ctx.season, ctx.as_of_week, match.team, ctx.bye_weeks()):
            unavailable.append({"name": match.player_name, "reason": "bye", "team": match.team,
                                "note": f"{match.player_name}'s team ({match.team}) is on bye in week {ctx.as_of_week} -- no game to start him in."})
            continue
        candidates.append(
            {
                "player_id": match.player_id,
                "name": match.player_name,
                "position": match.position,
                "team": match.team,
                "injury_status": status,
                "depth_chart_order": sleeper_info.get("depth_chart_order"),
                "row": row,
            }
        )

    ranked = ranking.rank_candidates(candidates)
    designated = [e for e in ranked["ranked"] if e.get("play_probability") is not None]
    # A resolved player with no usable signal at all is the has_signals:
    # false case -- the same reason code the system prompt maps to a
    # data_gaps entry, so the model can't mistake "unranked" for "ranked
    # last".
    unranked = [{**entry, "reason": "no_signal_data", "has_signals": False} for entry in ranked["unranked"]]
    positions = {c["position"] for c in candidates if c.get("position")}
    return {
        "season": ctx.season,
        "as_of_week": ctx.as_of_week,
        "verdict": ranked["verdict"],
        "recommended": ranked["recommended"],
        "confidence": ranked["confidence"],
        "confidence_label": ranked["confidence_label"],
        "confidence_description": ranked["confidence_description"],
        "ranked": ranked["ranked"],
        "tied_at_top": ranked["tied_at_top"],
        "backup_qbs": [e["name"] for e in ranked["ranked"] if e.get("backup_qb")],
        "depth_chart_description": ranked["depth_chart_description"],
        "unranked": unranked + unresolved + unavailable,
        "unavailable": unavailable,
        "same_position": len(positions) <= 1,
        "designated": [
            {"name": e["name"], "report_status": e.get("report_status"), "practice_status": e.get("practice_status"),
             "play_probability": e["play_probability"], "played_output_factor": e.get("played_output_factor"),
             "expected_output": e.get("expected_output"), "game_day": e.get("game_day")}
            for e in designated
        ],
        # 2026-10-14: the week's games that are already final, and the sequencing when a designated player plays
        # later than a healthy one -- see the GAME TIMING section of the system prompt.
        "already_played": [
            {"name": e["name"], "game_day": e.get("game_day"), "this_week_points": e.get("this_week_points")}
            for e in ranked["ranked"] if e.get("already_played")
        ],
        "timing_note": _timing_note(ranked["ranked"]),
        "availability_description": ranked["availability_description"],
        "score_description": ranked["score_description"],
        "note": (
            "This is the same deterministic ranking the Feed's start/sit report shows for these players."
            if len(positions) <= 1
            else (
                "These players play different positions. The Feed's start/sit report only compares players "
                "within one position and this score is not position-normalized, so treat this as the same "
                "raw opportunity comparison the Feed's waiver report uses across positions, not as a "
                "within-position start/sit verdict."
            )
        ),
    }


def _tool_get_team_record(tool_input: dict, ctx: RecommendContext) -> dict:
    owner = tool_input.get("owner_display_name")
    try:
        record = (
            lookup.team_record_for_owner(owner, ctx.raw_dir)
            if owner
            else lookup.my_team_record(ctx.raw_dir, roster_id=ctx.roster_id)
        )
    except RuntimeError as e:
        return {"error": str(e)}
    if record is None:
        return {"error": f"No team found for owner {owner!r} in this league."}
    return record


def _tool_get_current_matchup(tool_input: dict, ctx: RecommendContext) -> dict:
    owner = tool_input.get("owner_display_name")
    try:
        matchup = (
            lookup.current_matchup_for_owner(owner, ctx.as_of_week, ctx.raw_dir)
            if owner
            else lookup.my_current_matchup(ctx.as_of_week, ctx.raw_dir, roster_id=ctx.roster_id)
        )
    except RuntimeError as e:
        return {"error": str(e)}
    if matchup is None:
        return {
            "note": (
                f"No matchup data for week {ctx.as_of_week} has been ingested locally yet -- "
                f"run `python -m src.ingest.sleeper --week {ctx.as_of_week}` first."
            )
        }
    return matchup


EARLY_SEASON_WEEKS = 4  # through this week, bids are capped: 14+ weeks of waivers are still to come


def bid_guide(target: dict, waivers: dict, replacement: dict | None, as_of_week: int) -> dict | None:
    """A labeled rule of thumb for a FAAB bid, as a share of the remaining
    budget -- deterministic, so the model never invents a number, and
    built on the only thing that justifies spending: the weekly points
    the pickup would ADD over the starter he displaces (`replacement`:
    {name, ppg} for the roster's weakest current starter at that
    position, or None when there is nobody there). Tiers on that
    marginal gain; capped early in the season, when the budget has to
    last. Not a market model: it doesn't know what other managers will
    bid. (The first version tiered on the pickup's own rank and doubled
    for a need, and told a week-3 user to spend $16-30 of $100 on a 10.8
    ppg tight end -- 2026-09-22.)"""
    if waivers.get("waiver_type") != "faab" or waivers.get("faab_remaining") is None:
        return None
    ks = target.get("key_stats") or {}
    own = ranking.blended_ppg({"ppg": ks.get("ppg"), "games_played": ks.get("games_played"), "ppg_prior_season": ks.get("ppg_prior_season")})
    if own is None:
        return None
    baseline = (replacement or {}).get("ppg") or 0.0
    marginal = round(own - baseline, 1)
    if marginal >= 6:
        low, high, label = 0.20, 0.30, "league-winner: adds 6+ pts a week to your lineup"
    elif marginal >= 3:
        low, high, label = 0.10, 0.18, "clear upgrade: adds 3-6 pts a week"
    elif marginal >= 1:
        low, high, label = 0.04, 0.08, "marginal upgrade: adds 1-3 pts a week"
    else:
        low, high, label = 0.00, 0.02, "not an upgrade over what you start: bid the minimum or pass"
    if as_of_week <= EARLY_SEASON_WEEKS:
        low, high = min(low, 0.10), min(high, 0.15)
        label += f"; capped through week {EARLY_SEASON_WEEKS} because the budget has to last the season"
    remaining = waivers["faab_remaining"]
    return {
        "marginal_ppg": marginal,
        "replaces": replacement,
        "share_of_remaining": [low, high],
        "amount": [int(round(remaining * low)), int(round(remaining * high))],
        "tier": label,
        "basis": "rule of thumb on the points the pickup adds over your weakest current starter at the position, "
                 "as a share of your remaining FAAB; not a market model -- it does not know what other managers will bid",
    }


def _trending_adds_by_name(ctx: RecommendContext) -> dict[str, dict]:
    """{full name: {adds_24h, rank}} for Sleeper's most-added players
    today, names resolved through this league's players.json. Empty on
    any failure (network) -- a bid guide without the demand signal beats
    no bid guide."""
    try:
        trending = sleeper.fetch_trending_adds()
        players = lookup._load(ctx.raw_dir, "players.json")
    except Exception:
        return {}
    out: dict[str, dict] = {}
    for rank, item in enumerate(trending, start=1):
        name = (players.get(item.get("player_id")) or {}).get("full_name")
        if name and name not in out:
            out[name] = {"adds_24h": item.get("count"), "rank": rank}
    return out


def competition_for(position: str, target_name: str, ctx: RecommendContext, trending: dict[str, dict]) -> dict:
    """Who else in THIS league is likely to bid, and how hot the player is
    across Sleeper: teams (other than yours) whose starting slots at the
    position aren't covered by healthy players, the most FAAB any of them
    has left, and the player's rank/count in Sleeper's 24h most-added
    list. level: high = top-25 trending or 3+ needing teams; medium =
    top-100 or any needing team; else low."""
    positions = list(ctx.league.roster_positions) if ctx.league else []
    needing = []
    faab = {t["roster_id"]: t for t in lookup.all_teams_faab(ctx.raw_dir)}
    for roster in lookup.all_team_rosters(ctx.raw_dir):
        if ctx.roster_id is not None and str(roster.get("roster_id")) == str(ctx.roster_id):
            continue
        ns = _team_needs_and_surplus(roster.get("players", []), positions)
        # a HOLE (fewer healthy players than dedicated slots), stricter than the trade helper's "nothing to spare"
        if ns["healthy_by_position"].get(position, 0) < ns["starting_slots"].get(position, 0):
            f = faab.get(roster.get("roster_id"), {})
            needing.append({"owner": roster.get("owner_display_name"), "faab_remaining": f.get("faab_remaining")})
    budgets = [n["faab_remaining"] for n in needing if n["faab_remaining"] is not None]
    hot = trending.get(target_name) or {}
    rank = hot.get("rank")
    level = "high" if (rank is not None and rank <= 25) or len(needing) >= 3 else "medium" if rank is not None or needing else "low"
    return {
        "level": level,
        "teams_needing_position": len(needing),
        "needing_teams": needing[:6],
        "max_competitor_faab": max(budgets) if budgets else None,
        "trending_adds_24h": hot.get("adds_24h"),
        "trending_rank": rank,
    }


def suggested_bid(guide: dict, competition: dict) -> dict:
    """One number inside (or, when contested, above) the guide's range,
    from the competition level -- still a rule of thumb, still labeled."""
    low, high = guide["amount"]
    if competition["level"] == "high":
        amount, why = max(high, int(round(high * 1.5))), (
            "contested: expect competing claims -- bid at or above the top of the range if you want him; the guide's "
            "range is what he is worth to you, not what it will take"
        )
    elif competition["level"] == "medium":
        amount, why = int(round((low + high) / 2)), "some competition likely: aim for the middle of the range"
    else:
        amount, why = low, "little visible competition: the bottom of the range should do"
    return {"amount": amount, "why": why}


def _replacement_starters(ctx: RecommendContext) -> dict[str, dict]:
    """Per position, the weakest player who would currently start there on
    THIS roster (the slots-th best by blended ppg; FLEX-type slots not
    counted): what a pickup at that position has to beat."""
    my = _tool_get_my_roster({}, ctx)
    if "players" not in my or ctx.player_idx is None:
        return {}
    tables = ctx.signal_tables()
    by_pos: dict[str, list[dict]] = {}
    for p in my["players"]:
        if not p.get("name") or p.get("injury_status") in UNAVAILABLE_INJURY_STATUSES:
            continue
        result = player_index.resolve_player(p["name"], ctx.player_idx, p.get("position"), p.get("team"))
        if result.match_type != "exact":
            continue
        row = tables.row_for(result.candidates[0].player_id)
        ppg = ranking.blended_ppg(row) if row else None
        if ppg is None:
            continue
        by_pos.setdefault(p["position"], []).append({"name": p["name"], "ppg": round(ppg, 1)})
    slots: dict[str, int] = {}
    for slot in lookup.starter_slots(list(ctx.league.roster_positions) if ctx.league else []):
        if slot not in lookup.FLEX_ELIGIBILITY:
            slots[slot] = slots.get(slot, 0) + 1
    out = {}
    for pos, players in by_pos.items():
        players.sort(key=lambda x: x["ppg"], reverse=True)
        n = slots.get(pos, 1)
        if len(players) >= n:
            out[pos] = players[n - 1]
    return out


def _tool_get_waiver_targets(tool_input: dict, ctx: RecommendContext) -> dict:
    """The Feed's waiver report, for chat: unrostered players ranked
    within position on the same fitted score, with this roster's needs,
    how waivers work in this league, the FAAB standing, and a labeled bid
    rule of thumb per target."""
    from src.reasoning import report  # lazy: report imports this module

    position = (tool_input.get("position") or "").upper() or None
    top_n = int(tool_input.get("top_n") or 8)
    rep = report._waiver_pickups_report(ctx.raw_dir, ctx, ctx.signal_tables(), top_n=40)
    entries = [e for e in rep["entries"] if not position or e["position"] == position][:top_n]
    waivers = lookup.waiver_status(ctx.roster_id, ctx.raw_dir) if ctx.roster_id is not None else {}
    my = _tool_get_my_roster({}, ctx)
    needs: list[str] = []
    if "players" in my and ctx.league:
        needs = _team_needs_and_surplus(my["players"], list(ctx.league.roster_positions))["needs"]
    replacements = _replacement_starters(ctx)
    trending = _trending_adds_by_name(ctx) if waivers.get("waiver_type") == "faab" else {}
    targets = []
    for e in entries:
        guide = bid_guide(e, waivers, replacements.get(e["position"]), ctx.as_of_week)
        if guide is not None:
            competition = competition_for(e["position"], e["name"], ctx, trending)
            guide = {**guide, "competition": competition, "suggested_bid": suggested_bid(guide, competition)}
        targets.append(
            {k: e.get(k) for k in ("name", "position", "team", "position_rank", "opportunity_score", "key_stats", "stale", "source_season",
                                   "injury_status", "depth_chart_order", "play_probability", "expected_output")}
            | {"bid_guide": guide}
        )
    return {
        "season": ctx.season,
        "as_of_week": ctx.as_of_week,
        "sleeper_data_as_of": lookup.sleeper_fetched_at(ctx.raw_dir),
        "targets": targets,
        "your_needs": needs,
        "your_weakest_starters": replacements,
        "waivers": waivers,
        "notes": rep["notes"],
        "note": (
            "Targets are the same deterministic ranking the Feed's Waiver targets shows (within position). bid_guide is a "
            "labeled rule of thumb on the remaining FAAB (what the player is worth to you); bid_guide.competition is who "
            "else is likely bidding (other teams in this league that need the position, their remaining FAAB, and the "
            "player's rank in Sleeper's 24h most-added list across all leagues); suggested_bid folds the two together. "
            "Neither is a market model. In a non-FAAB league there is no bid, only waiver priority."
        ),
    }


def _tool_search_league_info(tool_input: dict, ctx: RecommendContext) -> dict:
    # League info only -- see retrieve.LEAGUE_INFO_ONLY. This tool's own
    # description already tells the model it is not for player signals.
    results = retrieve.query(
        tool_input["query"], n_results=5, persist_dir=ctx.persist_dir, where=retrieve.LEAGUE_INFO_ONLY
    )
    return {"results": [{"text": r["text"], "type": r["metadata"].get("type")} for r in results]}


_DISPATCH = {
    "get_my_roster": _tool_get_my_roster,
    "find_owner": _tool_find_owner,
    "get_league_rosters": _tool_get_league_rosters,
    "get_player_signals": _tool_get_player_signals,
    "rank_players": _tool_rank_players,
    "get_team_record": _tool_get_team_record,
    "get_current_matchup": _tool_get_current_matchup,
    "search_league_info": _tool_search_league_info,
    "get_waiver_targets": _tool_get_waiver_targets,
}


def dispatch_tool(name: str, tool_input: dict, ctx: RecommendContext) -> dict:
    """Run one tool call and return its structured result. submit_recommendation
    is handled by the orchestration loop directly, never here -- it ends
    the conversation rather than producing a tool_result to feed back."""
    handler = _DISPATCH.get(name)
    if handler is None:
        return {"error": f"Unknown tool: {name}"}
    return handler(tool_input, ctx)


def _verdict_contradiction(submit_input: dict, tool_calls: list[dict]) -> str | None:
    """The code-checkable half of the "ground your verdict in rank_players"
    rule: given what the model is about to submit and every tool call
    made so far in this recommend() call, return a message describing the
    contradiction if the submitted player_id is one of the players a
    rank_players call compared but is NOT what that ranking supports --
    a different player than its `recommended`, or any pick at all when
    its verdict was 'tied' or 'insufficient_data'. None when there's
    nothing to object to (no rank_players call, no player_id, or a
    player_id outside the compared set -- e.g. a compound question whose
    recommendation is about someone else entirely). This can't catch a
    prose-only contradiction (a recommendation string naming the wrong
    player with player_id unset) -- that part stays with the system
    prompt and real-model validation, same as Phase 3.7."""
    player_id = submit_input.get("player_id")
    if not player_id:
        return None
    for call in tool_calls:
        if call.get("name") != "rank_players":
            continue
        result = call.get("result") or {}
        if "verdict" not in result:
            continue
        compared = {e.get("player_id") for e in result.get("ranked", []) + result.get("unranked", [])}
        if player_id not in compared:
            continue
        verdict = result["verdict"]
        recommended = result.get("recommended") or {}
        if verdict == "clear" and recommended.get("player_id") != player_id:
            return (
                f"Your player_id ({player_id}) contradicts rank_players, which ranked "
                f"{recommended.get('name')} ({recommended.get('player_id')}) first among the players you "
                "compared. The start/sit verdict must be rank_players' recommended player -- resubmit with "
                "that player (you may explain the ranking's numbers, but not override it)."
            )
        if verdict == "tied":
            names = ", ".join(e.get("name") or "?" for e in result.get("tied_at_top", []))
            return (
                f"Your player_id ({player_id}) picks one of the players rank_players reported as tied "
                f"({names}). Resubmit without a player_id, saying the ranking cannot separate them."
            )
        if verdict == "insufficient_data":
            return (
                f"Your player_id ({player_id}) picks one of the compared players even though rank_players "
                "reported insufficient_data (fewer than two of them had any usable signal). Resubmit without "
                "a player_id, saying the comparison can't be grounded and recording a data_gaps entry for "
                "each player with no signal data."
            )
    return None


def recommend(
    question: str,
    league_id: str,
    messages: list[dict] | None = None,
    raw_dir: Path = RAW_DIR,
    persist_dir: Path = CHROMA_DIR,
    season: int | None = None,
    as_of_week: int | None = None,
    client: "anthropic.Anthropic | None" = None,
    model: str = DEFAULT_MODEL,
    max_turns: int = MAX_TOOL_TURNS,
    roster_id: str | None = None,
    signals_dir: Path = SIGNALS_DIR,
    player_stats_dir: Path | None = None,
    count_games_played_this_week: bool = False,
) -> dict:
    """Answer question using retrieved facts + computed signals via a
    Claude tool-use agent, returning
    {"recommendation", "reasoning", "player_id", "data_gaps", "tool_calls",
    "messages", "error", "league_id", "roster_id"}.

    roster_id: which roster in league_id is "mine" for the my-flavored
    tools (Phase 5.2). None falls back to the MY_ROSTER_ID environment
    variable inside src/rag/lookup.py -- the single-league CLI/.env
    convention, unchanged. The API server always passes the session's
    roster_id explicitly and never relies on the fallback.

    league_id: the Sleeper league to answer for -- required (Phase 5.1).
    Resolved via src/reasoning/league.py's load_league(): the league's
    real scoring_settings come from the ingested league.json in raw_dir,
    and a raw_dir that holds a *different* league raises
    LeagueMismatchError before any model call rather than silently
    answering from the wrong roster/scoring. raw_dir/persist_dir remain
    the on-disk location of that league's data (per-league storage
    layout is Phase 5.2's job, not this parameter's).

    messages: prior conversation history (as previously returned in a
    result's "messages"), for a multi-turn conversation -- e.g. the
    model asks a clarifying question, the caller answers it in the next
    recommend() call. Leave this None (the default) for a single
    independent question; this is what evals/run_eval.py and
    evals/run_decision_eval.py must do, since carrying state across
    supposedly-independent eval questions would leak context between
    them -- neither passes messages, so neither is affected by this
    parameter existing.

    signals_dir: where the computed signals parquet tables live -- what
    the rank_players tool ranks from. Defaults to the same directory
    generate_report() reads, so a Chat verdict and a Feed verdict are
    computed from the same files.

    client defaults to a real anthropic.Anthropic() (reads
    ANTHROPIC_API_KEY from the environment) but can be injected -- tests
    pass a fake client so the orchestration loop is verified without
    hitting the network.

    Never raises on a question the tools couldn't resolve (e.g. no
    matching data, or the model can't converge within max_turns) --
    returns a result explaining that instead, with error set to a short
    code identifying why, so a caller (the CLI, an eval harness) always
    gets a well-formed response to work with rather than an unhandled
    exception.

    Loads .env itself (see the comment just below) so this works whether
    called via the CLI or imported directly -- e.g.
    `from src.reasoning.recommend import recommend`, the same way Phase
    5's API layer will call it.
    """
    # load_dotenv() only sets a variable if it isn't already in the
    # environment, so this is safe/correct in production too: real env
    # vars (Phase 5.2's deployment target) always win, and this is a
    # cheap no-op if no .env file exists (the normal production case).
    # This used to only happen in main() (this module's CLI entry
    # point), which meant recommend() silently depended on being called
    # via `python -m src.reasoning.recommend` -- calling it directly
    # (e.g. `from src.reasoning.recommend import recommend`, the same
    # way Phase 5's API layer will) skipped it entirely and failed with
    # an Anthropic auth error instead of a clear "ANTHROPIC_API_KEY not
    # set" message, since ANTHROPIC_API_KEY was never loaded from .env.
    # Phase 5.2: once per process, not once per call -- see load_dotenv_once().
    load_dotenv_once()

    # Phase 5.1: the league is an explicit, verified input. This is the
    # single read of the league's real Sleeper scoring_settings -- they
    # go into the system prompt below, verbatim, exactly as Phase 3
    # already did; the only difference is that the league they belong
    # to is now named by the caller and checked against what's on disk.
    league = load_league(league_id, raw_dir=raw_dir, persist_dir=persist_dir)
    scoring_settings = league.scoring_settings

    if season is None or as_of_week is None:
        inferred_season, inferred_week = _infer_season_and_week(raw_dir)
        season = season if season is not None else inferred_season
        as_of_week = as_of_week if as_of_week is not None else inferred_week

    ctx = RecommendContext(
        raw_dir=raw_dir,
        persist_dir=persist_dir,
        season=season,
        as_of_week=as_of_week,
        player_idx=player_index.build_player_index(season),
        league=league,
        roster_id=str(roster_id) if roster_id is not None else None,
        signals_dir=signals_dir,
        player_stats_dir=player_stats_dir,
        # The live product counts this week's finished games in points per
        # game (see report.generate_report's parameter of the same name);
        # an eval never does, so a dilemma stays strictly as-of its week.
        points_through_week=as_of_week + 1 if count_games_played_this_week else None,
        question=question,
    )

    client = client or anthropic.Anthropic()
    system_prompt = _build_system_prompt(
        {"name": league.name}, scoring_settings, season, as_of_week, league_type=league.league_type
    )
    messages = list(messages) if messages else []
    history_len = len(messages)  # the conversation before this question, to fall back to if the turn fails
    messages.append({"role": "user", "content": question})
    tool_calls: list[dict] = []

    # Prompt caching: the system prompt (per league/week) and the tool
    # definitions (~8KB, static) are the same for every turn of every chat
    # in a league, and together they are most of each call's input. Marking
    # them cacheable makes repeat reads ~10% of the normal input price. The
    # first real eval run showed cache_read_input_tokens == 0 on every call
    # -- nothing was being cached -- so this is the single biggest lever on
    # per-chat cost (2026-09-20).
    cached_system = [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}]
    cached_tools = [*TOOLS[:-1], {**TOOLS[-1], "cache_control": {"type": "ephemeral"}}]
    for _ in range(max_turns):
        response = _create_message(
            client,
            model=model,
            max_tokens=MAX_OUTPUT_TOKENS,
            output_config={"effort": DEFAULT_EFFORT},
            system=cached_system,
            tools=cached_tools,
            messages=messages,
        )
        stop_reason = getattr(response, "stop_reason", None)
        if stop_reason in ("refusal", "max_tokens"):
            # Neither is an answer. A refusal has nothing usable in it; a
            # turn cut off at the token ceiling may hold half a tool call.
            # The conversation is handed back as it was before this
            # question, so it stays valid to continue from.
            messages = messages[:history_len]
            return RecommendResult(
                recommendation=(
                    "I can't answer that one." if stop_reason == "refusal"
                    else "That answer ran too long to finish. Try asking about fewer players at once."
                ),
                reasoning=None,
                player_id=None,
                tool_calls=tool_calls,
                messages=messages,
                error="refusal" if stop_reason == "refusal" else "max_tokens",
                league_id=league.league_id,
                roster_id=ctx.roster_id,
            ).to_dict()
        messages.append({"role": "assistant", "content": response.content})

        tool_uses = [block for block in response.content if block.type == "tool_use"]
        if not tool_uses:
            # The model answered without calling submit_recommendation --
            # e.g. a clarifying question. Fall back to whatever text it
            # gave rather than looping forever waiting for a tool call
            # that will never come; messages is still valid to continue
            # from (the last turn is a plain assistant text turn, no
            # pending tool_use to resolve).
            text = "".join(block.text for block in response.content if block.type == "text")
            return RecommendResult(
                text, None, None, tool_calls, messages, league_id=league.league_id, roster_id=ctx.roster_id
            ).to_dict()

        submit = next((b for b in tool_uses if b.name == "submit_recommendation"), None)
        if submit is not None:
            # Resolve every tool_use in this turn -- including
            # submit_recommendation itself, with a synthetic result --
            # so `messages` stays API-valid if the caller continues the
            # conversation with another question afterward (the API
            # rejects a new user turn while a prior tool_use is
            # unresolved).
            #
            # Any other tools in the same turn run first, so a
            # rank_players call made alongside the submit still counts
            # when checking the submitted verdict against it below.
            tool_results = []
            for block in tool_uses:
                if block is submit:
                    continue
                result = dispatch_tool(block.name, block.input, ctx)
                tool_calls.append({"name": block.name, "input": block.input, "result": result})
                tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(result)})

            contradiction = _verdict_contradiction(submit.input, tool_calls)
            if contradiction is not None:
                # The submitted verdict contradicts the deterministic
                # ranking the model itself retrieved. Don't pass it
                # through: hand the contradiction back as the
                # submit_recommendation tool's result (is_error) and let
                # the model resubmit. Recorded in tool_calls so a caller
                # can see it happened. Bounded by max_turns like every
                # other turn -- a model that keeps contradicting the
                # ranking ends in the graceful max_turns_exceeded result,
                # never in a wrong verdict presented as grounded.
                tool_calls.append(
                    {"name": "submit_recommendation", "input": submit.input, "result": {"error": contradiction}}
                )
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": submit.id, "content": contradiction, "is_error": True}
                )
                messages.append({"role": "user", "content": tool_results})
                continue

            tool_results.append(
                {"type": "tool_result", "tool_use_id": submit.id, "content": "Recommendation recorded."}
            )
            messages.append({"role": "user", "content": tool_results})

            return RecommendResult(
                recommendation=submit.input["recommendation"],
                reasoning=submit.input.get("reasoning"),
                player_id=submit.input.get("player_id"),
                data_gaps=submit.input.get("data_gaps") or [],
                tool_calls=tool_calls,
                messages=messages,
                league_id=league.league_id,
                roster_id=ctx.roster_id,
            ).to_dict()

        tool_results = []
        for block in tool_uses:
            result = dispatch_tool(block.name, block.input, ctx)
            tool_calls.append({"name": block.name, "input": block.input, "result": result})
            tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(result)})
        messages.append({"role": "user", "content": tool_results})

    return RecommendResult(
        recommendation="I don't have enough information to answer that.",
        reasoning=(
            f"Tried {max_turns} tool-use turns without reaching a final answer -- the "
            "available tools didn't have enough data to resolve this question."
        ),
        player_id=None,
        tool_calls=tool_calls,
        messages=messages,
        error="max_turns_exceeded",
        league_id=league.league_id,
        roster_id=ctx.roster_id,
    ).to_dict()


def _print_result(result: dict) -> None:
    print(result["recommendation"])
    if result["reasoning"]:
        print(f"\nReasoning: {result['reasoning']}")
    if result.get("data_gaps"):
        print("\nData gaps:")
        for gap in result["data_gaps"]:
            who = f" ({gap['player_name']})" if gap.get("player_name") else ""
            print(f"  - [{gap.get('reason', 'unknown')}]{who} {gap.get('detail', '')}")


def _run_repl(league_id: str, season: int | None, as_of_week: int | None, roster_id: str | None = None) -> None:
    """Multi-turn REPL: each turn's response feeds the next call's
    `messages`, so a clarifying question the agent asks can be answered
    in the same conversation instead of starting over."""
    print("Ask Madden -- interactive mode (type 'exit' to quit)")
    messages: list[dict] | None = None
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question or question.lower() in {"exit", "quit"}:
            break
        result = recommend(
            question, league_id, messages=messages, season=season, as_of_week=as_of_week, roster_id=roster_id,
            count_games_played_this_week=True,
        )
        messages = result["messages"]
        _print_result(result)
        print()


def main() -> None:
    # recommend()/generate_report() load .env themselves (so a direct
    # import gets the same behavior as this CLI), but the CLI's own
    # --league-id default below reads SLEEPER_LEAGUE_ID at argparse time,
    # before either of them runs -- so load it here too. load_dotenv()
    # never overrides a real environment variable, so calling it in both
    # places is harmless (and, since Phase 5.2, a no-op the second time).
    load_dotenv_once()
    parser = argparse.ArgumentParser(description="Ask Madden: retrieval + signals -> Claude recommendation")
    parser.add_argument("question", nargs="?", help="a single question; omit this and pass --interactive instead")
    parser.add_argument(
        "--league-id",
        default=os.environ.get("SLEEPER_LEAGUE_ID"),
        help=(
            "the Sleeper league to answer for (Phase 5.1: required -- defaults to SLEEPER_LEAGUE_ID from "
            "the environment/.env, the same variable `python -m src.ingest.sleeper` uses)"
        ),
    )
    parser.add_argument(
        "--roster-id",
        default=None,
        help=(
            "which roster in that league is yours (Phase 5.2) -- defaults to MY_ROSTER_ID from the "
            "environment/.env, exactly as before"
        ),
    )
    parser.add_argument("--season", type=int, default=None)
    parser.add_argument("--as-of-week", type=int, default=None)
    parser.add_argument(
        "--interactive", action="store_true", help="start a multi-turn REPL instead of asking one question"
    )
    parser.add_argument(
        "--report",
        choices=["start_sit", "drop", "waiver_pickups"],
        default=None,
        help=(
            "generate a structured report (start/sit, drop, or waiver-wire pickups) instead of "
            "answering a single question or starting a REPL -- see src/reasoning/report.py"
        ),
    )
    args = parser.parse_args()

    if not args.league_id:
        raise SystemExit(
            "a Sleeper league ID is required: pass --league-id <id>, or set SLEEPER_LEAGUE_ID in .env "
            "(see .env.example)"
        )

    if args.report:
        # Imported here, not at module level: report.py imports this
        # module (to reuse dispatch_tool/RecommendContext), so importing
        # it back at the top of this file would be a circular import.
        from src.reasoning.report import generate_report, _print_report

        _print_report(
            generate_report(
                args.report, args.league_id, season=args.season, as_of_week=args.as_of_week, roster_id=args.roster_id,
                count_games_played_this_week=True,
            )
        )
        return

    if args.interactive:
        _run_repl(args.league_id, season=args.season, as_of_week=args.as_of_week, roster_id=args.roster_id)
        return

    if not args.question:
        raise SystemExit("a question is required unless --interactive or --report is given")

    result = recommend(
        args.question, args.league_id, season=args.season, as_of_week=args.as_of_week, roster_id=args.roster_id,
        count_games_played_this_week=True,
    )
    _print_result(result)


if __name__ == "__main__":
    main()
