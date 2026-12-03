"""Player identity resolution: maps a natural-language player name
mention to a specific nflverse gsis_id via structured (exact/fuzzy)
lookup against nflverse's own player reference table -- never via
embedding proximity.

Why this lives here, not in src/reasoning/: it's a league-agnostic fix.
"Which real NFL player does this name refer to" has nothing to do with
any one fantasy league's roster or scoring settings (that per-league
join still happens in src/reasoning/recommend.py, per CLAUDE.md's key
architectural principle) -- it's the same class of problem cli.py
already solved for "my"-flavored identity questions (routed to
structured lookup instead of semantic search), generalized here to any
named-player mention and made available to every src/rag/retrieve.py
caller, not just recommend.py.

Bug this fixes: retrieve.py's query() is pure semantic embedding search
over chunk sentences. Two real NFL players who share a surname (e.g.
Christian McCaffrey vs. his brother Luke McCaffrey; the several dozen
active NFL players surnamed Williams) can outrank each other in
embedding space, so asking about one by name can silently return
signals for the wrong person, or fail to surface the intended player's
chunk at all. Exact name matching against the real player list, with
fuzzy matches returned as explicit candidates (never silently guessed)
when there's no exact match, closes that gap.
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass

import polars as pl

from src.ingest import nflverse

SKILL_POSITIONS = ("QB", "RB", "WR", "TE")
# What the name index resolves: the skill positions plus kickers
# (2026-10-06 -- a kicker's points per game is now computed, see
# src/signals/unit_stats.py). Team defenses resolve by team name instead
# (src/rag/teams.py), not through this index.
INDEX_POSITIONS = SKILL_POSITIONS + ("K",)
# Tuned against the real 2024 player list during development: 0.75 let
# "McCaffrey" fuzzy-match an unrelated "Nate McCrary" (token ratio
# exactly 0.75) alongside the two real McCaffreys. 0.8 excludes that
# false positive while still catching real typos (e.g. "Willaims" ->
# "Williams" is 0.875). This is a simple heuristic, not a tuned model --
# revisit if real usage turns up more false positives or false negatives.
FUZZY_CUTOFF = 0.8


@dataclass
class PlayerMatch:
    player_id: str
    player_name: str
    position: str
    team: str | None


@dataclass
class ResolveResult:
    """match_type is "exact" (exactly one plausible player), "ambiguous"
    (more than one real, recent player matches -- either they share the
    literal full name, or several distinct players are similarly close
    fuzzy matches), or "none" (no plausible match at all). Only "exact"
    should ever be used without confirming with whoever asked --
    "ambiguous" must be surfaced as a question, never silently resolved
    to whichever candidate sorts first."""

    match_type: str
    candidates: list[PlayerMatch]


def build_player_index(season: int, players: pl.DataFrame | None = None) -> pl.DataFrame:
    """The name-resolution reference table: skill-position players
    (QB/RB/WR/TE -- the fantasy-relevant positions, matching
    evals/build_ground_truth.py's scope) whose nflverse gsis_id is in the
    modern "00-XXXXXXX" format (the ID space pbp/matchup_signals.py
    uses) and who were active in `season` or the season before it.

    That recency filter matters: nflverse's player database goes back to
    1999, and its "status" field doesn't reliably mean "currently
    rostered" (e.g. Ed McCaffrey, retired since 2003, is still recorded
    as "ACT") -- without filtering by last_season, the index would carry
    decades of retired namesakes as false ambiguity for every common
    surname.
    """
    if players is None:
        players = nflverse.fetch_players()
    return players.filter(
        pl.col("gsis_id").str.starts_with("00-")
        & pl.col("position").is_in(INDEX_POSITIONS)
        & pl.col("last_season").is_not_null()
        & (pl.col("last_season") >= season - 1)
    ).select(
        pl.col("gsis_id").alias("player_id"),
        pl.col("display_name").alias("player_name"),
        pl.col("position"),
        pl.col("latest_team").alias("team"),
    )


def _normalize(name: str) -> str:
    return " ".join(name.strip().lower().split())


# nflverse and Sleeper write the same player differently: nflverse keeps
# generational suffixes ("Marvin Harrison Jr.", "Kenneth Walker III"),
# Sleeper drops them; apostrophes and periods vary too ("Tre' Harris",
# "A.J. Brown"). Measured 2026-12-02 on a real week's signals table: 34 of
# 423 players had no exact (name, position) match in Sleeper's data, 30 of
# them for a suffix alone. name_key() is the form both sides agree on.
NAME_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv", "v"})
_TEAM_ALIASES = {"LAR": "LA", "JAC": "JAX", "WSH": "WAS", "LVR": "LV"}


def name_key(name: str) -> str:
    """A name with case, periods, apostrophes and a trailing generational
    suffix removed: 'Marvin Harrison Jr.' and 'Marvin Harrison' share a key."""
    cleaned = name.lower().replace(".", "").replace("'", "").replace("\u2019", "").replace("`", "")
    tokens = cleaned.split()
    while len(tokens) > 1 and tokens[-1] in NAME_SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


def last_name_key(name: str) -> str:
    key = name_key(name)
    return key.split()[-1] if key else ""


def team_key(team: str | None) -> str:
    team = (team or "").strip().upper()
    return _TEAM_ALIASES.get(team, team)


def _tokens(name: str) -> list[str]:
    return _normalize(name).split()


def _to_match(row: dict) -> PlayerMatch:
    return PlayerMatch(
        player_id=row["player_id"], player_name=row["player_name"], position=row["position"], team=row["team"]
    )


def _tokens_match(query_tokens: list[str], candidate_tokens: list[str]) -> bool:
    """True if every query token corresponds to some candidate token,
    exactly or as a close (typo-tolerant) match -- compared token-to-
    token, not as whole strings. Whole-string ratio matching has a real
    length bias that reproduces the exact bug this module exists to fix:
    a bare surname like "McCaffrey" scores *higher* by difflib's ratio
    against the shorter "Luke McCaffrey" than the longer "Christian
    McCaffrey", so it would silently "resolve" to the wrong brother
    instead of coming back ambiguous. Comparing token-to-token removes
    that bias -- "mccaffrey" matches the surname token in both names
    equally, correctly leaving it ambiguous."""
    for query_token in query_tokens:
        if not any(
            query_token == candidate_token
            or difflib.SequenceMatcher(None, query_token, candidate_token).ratio() >= FUZZY_CUTOFF
            for candidate_token in candidate_tokens
        ):
            return False
    return True


def _narrow(rows: list[dict], position: str | None, team: str | None) -> list[dict]:
    """Candidates narrowed by what the caller already knows about the
    player (his position, then his team). A hint that matches nobody is
    ignored rather than emptying the list -- nflverse's latest_team can
    trail a trade by a few days."""
    if position:
        same = [r for r in rows if (r.get("position") or "").upper() == position.upper()]
        rows = same or rows
    if team and len(rows) > 1:
        same = [r for r in rows if team_key(r.get("team")) == team_key(team)]
        rows = same or rows
    return rows


def _result(rows: list[dict], position: str | None, team: str | None) -> ResolveResult:
    if len(rows) > 1 and (position or team):
        rows = _narrow(rows, position, team)
    if len(rows) == 1:
        return ResolveResult("exact", [_to_match(rows[0])])
    return ResolveResult("ambiguous", [_to_match(r) for r in rows])


# The lookup tables for an index, built once per index object rather than
# once per name: a waiver report resolves every rostered player in the
# league (170+ names) against the same index, and rebuilding these from
# the DataFrame each time was most of that report's time.
_TABLES_KEPT = 4
_tables_cache: list[tuple[pl.DataFrame, tuple]] = []


def _tables(index: pl.DataFrame) -> tuple[list[dict], dict[str, list[dict]], dict[str, list[dict]], list[list[str]]]:
    for cached_index, tables in _tables_cache:
        if cached_index is index:
            return tables
    rows = index.to_dicts()
    by_normalized: dict[str, list[dict]] = {}
    by_key: dict[str, list[dict]] = {}
    for row in rows:
        by_normalized.setdefault(_normalize(row["player_name"]), []).append(row)
        by_key.setdefault(name_key(row["player_name"]), []).append(row)
    tables = (rows, by_normalized, by_key, [_tokens(row["player_name"]) for row in rows])
    _tables_cache.append((index, tables))
    del _tables_cache[:-_TABLES_KEPT]
    return tables


def resolve_player(
    name_query: str, index: pl.DataFrame, position: str | None = None, team: str | None = None
) -> ResolveResult:
    """Resolve name_query to a player via structured lookup: exact
    full-name match first, then the same name without suffix/punctuation
    (name_key), then token-level fuzzy matching as a fallback -- never
    embedding similarity. Ambiguity (an exact name shared by more than
    one real player, a bare surname shared by several, or several
    plausible fuzzy candidates) is returned explicitly rather than
    picking one; callers (recommend.py's tool dispatch) must surface that
    to the model/user instead of guessing.

    `position` / `team` are facts the caller already holds about the
    player -- a roster entry from Sleeper carries both -- never a guess.
    They settle a name shared by two players, and they are the only way a
    nickname resolves: Sleeper's "Zonovan Knight" is nflverse's "Bam
    Knight", which no name comparison finds, but one Knight plays running
    back for that team. Without hints nothing changes for a typed name.
    """
    rows, by_normalized, by_key, row_tokens = _tables(index)

    needle = _normalize(name_query)
    exact = by_normalized.get(needle, [])
    if exact:
        return _result(exact, position, team)
    same_key = by_key.get(name_key(name_query), [])
    if same_key:
        return _result(same_key, position, team)

    query_tokens = needle.split()
    matches = [row for row, tokens in zip(rows, row_tokens) if _tokens_match(query_tokens, tokens)]
    if matches:
        return _result(matches, position, team)
    if position and team and len(query_tokens) > 1:
        surname = last_name_key(name_query)
        same_spot = [
            r for r in rows
            if last_name_key(r["player_name"]) == surname
            and (r.get("position") or "").upper() == position.upper()
            and team_key(r.get("team")) == team_key(team)
        ]
        if len(same_spot) == 1:
            return ResolveResult("exact", [_to_match(same_spot[0])])
    return ResolveResult("none", [])
