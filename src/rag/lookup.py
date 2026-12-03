"""Structured (exact) lookups over the raw Sleeper pull.

retrieve.query() does semantic similarity search over embedded text
chunks — good for open-ended natural-language questions, but unreliable
for exact filters, joins, or counts (e.g. "which team has the most
players from NFL team X" isn't a "most similar chunk" question, it's an
aggregation). These functions answer that class of question directly
against teams.json/players.json instead of going through embeddings.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from src.rag import player_index
from src.rag.embed import RAW_DIR


# players.json is by far the largest file in a league's pull (every NFL
# player Sleeper knows), and one report used to parse it over a hundred
# times: profiled 2026-12-02, a start/sit report spent 6.7 of its 8.5
# seconds in json.loads on this one file (once per roster player per
# Sleeper field). Parsed payloads are kept per path and reused until the
# file changes on disk (mtime + size), so a refresh cycle's new pull is
# picked up by the very next read. Callers treat the result as read-only
# (every function here copies what it returns). Only players.json is
# cached: the other files are small, and several callers hand their rows
# straight back to code that is free to modify them.
_CACHED_FILENAMES = {"players.json"}
_PAYLOAD_CACHE_MAX = 16  # leagues; the oldest entry is dropped beyond this
_payload_cache: dict[str, tuple[tuple[int, int], Any]] = {}
_payload_cache_lock = threading.Lock()


def _read_payload(path: Path) -> Any:
    """The whole {"fetched_at", "source", "data"} envelope of one raw file."""
    if path.name not in _CACHED_FILENAMES:
        return json.loads(path.read_text())
    stat = path.stat()
    stamp = (stat.st_mtime_ns, stat.st_size)
    key = str(path)
    with _payload_cache_lock:
        hit = _payload_cache.get(key)
        if hit is not None and hit[0] == stamp:
            return hit[1]
    payload = json.loads(path.read_text())
    with _payload_cache_lock:
        _payload_cache.pop(key, None)
        _payload_cache[key] = (stamp, payload)
        while len(_payload_cache) > _PAYLOAD_CACHE_MAX:
            _payload_cache.pop(next(iter(_payload_cache)))
    return payload


def _load(raw_dir: Path, filename: str) -> Any:
    return _read_payload(Path(raw_dir) / filename)["data"]


def _load_teams_and_players(raw_dir: Path) -> tuple[list[dict], dict]:
    return _load(raw_dir, "teams.json"), _load(raw_dir, "players.json")


def find_team_by_player(player_name: str, raw_dir: Path = RAW_DIR) -> dict | None:
    """Return the team whose roster contains a player matching player_name
    (case-insensitive substring match on full_name), or None."""
    teams, players = _load_teams_and_players(raw_dir)
    needle = player_name.lower()
    for team in teams:
        for pid in team.get("players") or []:
            full_name = (players.get(pid) or {}).get("full_name", "")
            if needle in full_name.lower():
                return team
    return None


def _players_at_position(team: dict, players: dict, position: str) -> list[dict]:
    return [
        {"player_id": pid, **(players.get(pid) or {})}
        for pid in (team.get("players") or [])
        if (players.get(pid) or {}).get("position", "").upper() == position.upper()
    ]


def _team_by_owner(owner_display_name: str, teams: list[dict]) -> dict | None:
    needle = owner_display_name.lower()
    for team in teams:
        if (team.get("display_name") or "").lower() == needle:
            return team
    return None


def _team_by_roster_id(roster_id: Any, teams: list[dict]) -> dict | None:
    for team in teams:
        if str(team.get("roster_id")) == str(roster_id):
            return team
    return None


def players_by_position_for_owner(owner_display_name: str, position: str, raw_dir: Path = RAW_DIR) -> list[dict]:
    """Return the rostered players at `position` (e.g. "QB") for the team
    owned by owner_display_name (case-insensitive exact match)."""
    teams, players = _load_teams_and_players(raw_dir)
    team = _team_by_owner(owner_display_name, teams)
    return _players_at_position(team, players, position) if team else []


def current_roster(raw_dir: Path = RAW_DIR, roster_id: Any | None = None) -> dict:
    """Resolve the team that is "mine".

    Single source of truth for "my"-flavored questions (my roster, my
    quarterbacks, etc.) -- callers read this instead of each hardcoding
    or re-parsing which roster_id belongs to the current user.

    roster_id: which roster in this league is mine, passed explicitly
    (Phase 5.2 -- an API server answering for many users can't hold
    "whose roster" in one process-wide environment variable; the
    session's roster_id is threaded down to here instead, the same way
    Phase 5.1 made league_id an explicit input). None (the default)
    falls back to the MY_ROSTER_ID environment variable, which keeps the
    single-league CLI/.env convention working exactly as before; an
    explicit roster_id always wins over the environment.
    """
    if roster_id is None or str(roster_id).strip() == "":
        roster_id = os.environ.get("MY_ROSTER_ID")
    if not roster_id:
        raise RuntimeError(
            "MY_ROSTER_ID is not set. Copy .env.example to .env and set it to "
            "your roster_id from data/raw/sleeper/teams.json."
        )
    teams, _ = _load_teams_and_players(raw_dir)
    team = _team_by_roster_id(roster_id, teams)
    if team is None:
        raise RuntimeError(f"No team found with roster_id={str(roster_id)!r} in teams.json.")
    return team


def my_players_by_position(position: str, raw_dir: Path = RAW_DIR, roster_id: Any | None = None) -> list[dict]:
    """Rostered players at `position` for the team that is "mine"
    (see current_roster() for how roster_id/MY_ROSTER_ID resolve)."""
    team = current_roster(raw_dir, roster_id=roster_id)
    _, players = _load_teams_and_players(raw_dir)
    return _players_at_position(team, players, position)


def my_players(raw_dir: Path = RAW_DIR, roster_id: Any | None = None) -> list[dict]:
    """All rostered players for the team that is "mine" (see
    current_roster()), unfiltered by position."""
    team = current_roster(raw_dir, roster_id=roster_id)
    _, players = _load_teams_and_players(raw_dir)
    return [{"player_id": pid, **(players.get(pid) or {})} for pid in (team.get("players") or [])]


def team_record(roster_id: Any, raw_dir: Path = RAW_DIR) -> dict:
    """This team's win/loss/tie record, read directly from Sleeper's own
    roster settings (already present in teams.json's "settings" field --
    Sleeper's API computes wins/losses/ties itself from completed
    matchups, so there's no need to recompute it here from matchup
    history)."""
    teams, _ = _load_teams_and_players(raw_dir)
    team = _team_by_roster_id(roster_id, teams)
    if team is None:
        raise RuntimeError(f"No team found with roster_id={roster_id!r} in teams.json.")
    settings = team.get("settings") or {}
    return {
        "roster_id": team.get("roster_id"),
        "team_name": team.get("team_name"),
        "wins": settings.get("wins", 0),
        "losses": settings.get("losses", 0),
        "ties": settings.get("ties", 0),
    }


def team_record_for_owner(owner_display_name: str, raw_dir: Path = RAW_DIR) -> dict | None:
    """team_record() for the team owned by owner_display_name
    (case-insensitive exact match), or None if no team matches."""
    teams, _ = _load_teams_and_players(raw_dir)
    team = _team_by_owner(owner_display_name, teams)
    return team_record(team["roster_id"], raw_dir) if team else None


def my_team_record(raw_dir: Path = RAW_DIR, roster_id: Any | None = None) -> dict:
    """team_record() for the team that is "mine" (see current_roster())."""
    team = current_roster(raw_dir, roster_id=roster_id)
    return team_record(team["roster_id"], raw_dir)


def current_matchup(roster_id: Any, week: int, raw_dir: Path = RAW_DIR) -> dict | None:
    """This roster's opponent for `week`, from that week's locally-
    ingested matchups_week_{week}.json (see src/ingest/sleeper.py --
    `--week N` fetches a specific week). Returns None if that week
    hasn't been ingested locally yet, or if this roster isn't in any
    matchup that week (e.g. a bye)."""
    path = raw_dir / f"matchups_week_{week}.json"
    if not path.exists():
        return None
    sides = json.loads(path.read_text())["data"]
    by_matchup: dict[Any, list[dict]] = {}
    for side in sides:
        by_matchup.setdefault(side.get("matchup_id"), []).append(side)

    teams, _ = _load_teams_and_players(raw_dir)
    for pair in by_matchup.values():
        if not any(str(s.get("roster_id")) == str(roster_id) for s in pair):
            continue
        others = [s for s in pair if str(s.get("roster_id")) != str(roster_id)]
        if not others:
            return {
                "week": week,
                "opponent_roster_id": None,
                "note": "No opponent found in this matchup -- possible bye week.",
            }
        opponent_team = _team_by_roster_id(others[0].get("roster_id"), teams)
        return {
            "week": week,
            "opponent_roster_id": others[0].get("roster_id"),
            "opponent_team_name": opponent_team.get("team_name") if opponent_team else None,
            "opponent_display_name": opponent_team.get("display_name") if opponent_team else None,
        }
    return None


def current_matchup_for_owner(owner_display_name: str, week: int, raw_dir: Path = RAW_DIR) -> dict | None:
    """current_matchup() for the team owned by owner_display_name
    (case-insensitive exact match), or None if no team matches."""
    teams, _ = _load_teams_and_players(raw_dir)
    team = _team_by_owner(owner_display_name, teams)
    return current_matchup(team["roster_id"], week, raw_dir) if team else None


def my_current_matchup(week: int, raw_dir: Path = RAW_DIR, roster_id: Any | None = None) -> dict | None:
    """current_matchup() for the team that is "mine" (see current_roster())."""
    team = current_roster(raw_dir, roster_id=roster_id)
    return current_matchup(team["roster_id"], week, raw_dir)


def all_rostered_players(raw_dir: Path = RAW_DIR) -> list[dict]:
    """Every player (deduped by Sleeper player_id) rostered by ANY team in
    this league, across the whole league -- not just "mine". Used by
    src/reasoning/report.py's waiver_pickups report as the set to subtract
    from the full NFL player pool to find who's actually unrostered."""
    teams, players = _load_teams_and_players(raw_dir)
    seen: dict[str, dict] = {}
    for team in teams:
        for pid in team.get("players") or []:
            if pid not in seen:
                seen[pid] = {"player_id": pid, **(players.get(pid) or {})}
    return list(seen.values())


def all_team_rosters(raw_dir: Path = RAW_DIR) -> list[dict]:
    """Every team's full roster, across the whole league -- the
    league-wide, per-team-grouped counterpart to my_players(). Reads the
    same already-ingested teams.json/players.json all_rostered_players()
    already proves is accessible league-wide; this returns it grouped
    per team (with a per-position count) instead of flattened into one
    league-wide set, since "which teams are deep/shallow at position X"
    needs per-team grouping, not a flat list.

    Used by src/reasoning/recommend.py's get_league_rosters tool for
    roster-COMPOSITION questions only (what a team has) -- this has
    nothing to do with trade value, and callers must not treat it as
    one; see recommend.py's docstring for that boundary.
    """
    teams, players = _load_teams_and_players(raw_dir)
    rosters = []
    for team in teams:
        roster_players = [
            {
                "player_id": pid,
                "name": (players.get(pid) or {}).get("full_name"),
                "position": (players.get(pid) or {}).get("position"),
                "team": (players.get(pid) or {}).get("team"),
                "injury_status": (players.get(pid) or {}).get("injury_status"),
                "age": (players.get(pid) or {}).get("age"),
                "years_exp": (players.get(pid) or {}).get("years_exp"),
                "depth_chart_order": (players.get(pid) or {}).get("depth_chart_order"),
            }
            for pid in (team.get("players") or [])
        ]
        counts_by_position: dict[str, int] = {}
        for p in roster_players:
            position = p.get("position") or "UNKNOWN"
            counts_by_position[position] = counts_by_position.get(position, 0) + 1
        rosters.append(
            {
                "roster_id": team.get("roster_id"),
                "team_name": team.get("team_name"),
                "owner_display_name": team.get("display_name"),
                "players": roster_players,
                "counts_by_position": counts_by_position,
            }
        )
    return rosters


# Sleeper's slot vocabulary. `starters` on a roster is aligned index-for-
# index with the league's roster_positions minus the bench-type slots, an
# empty slot is the string "0". FLEX-type slots accept the positions
# listed; anything else (K, DEF, IDP labels...) is a dedicated slot for
# exactly that position.
BENCH_SLOTS = {"BN", "IR", "TAXI"}
FLEX_ELIGIBILITY: dict[str, tuple[str, ...]] = {
    "FLEX": ("RB", "WR", "TE"),
    "SUPER_FLEX": ("QB", "RB", "WR", "TE"),
    "REC_FLEX": ("WR", "TE"),
    "WRRB_FLEX": ("RB", "WR"),
    "IDP_FLEX": ("DL", "LB", "DB"),
}


def starter_slots(roster_positions: list[str]) -> list[str]:
    """The starting slots, in Sleeper's order -- what a roster's
    `starters` array lines up against."""
    return [slot for slot in roster_positions if slot not in BENCH_SLOTS]


def _player_entry(pid: Any, players: dict) -> dict:
    info = players.get(pid) or {}
    return {
        "player_id": pid,
        "name": info.get("full_name") or (pid if isinstance(pid, str) and pid.isalpha() else None),  # "JAX" = a team DEF
        "position": info.get("position") or ("DEF" if isinstance(pid, str) and pid.isalpha() else None),
        "team": info.get("team") or (pid if isinstance(pid, str) and pid.isalpha() else None),
        "injury_status": info.get("injury_status"),
        "number": info.get("number"),
    }


def starting_lineup(team: dict, players: dict, roster_positions: list[str]) -> dict:
    """A roster the way Sleeper's own roster screen shows it: the
    starting slots in league order with whoever is in each, then the
    bench, then reserve (IR) -- built from the team's `starters` array
    and the league's roster_positions. Pure: takes already-loaded data.
    A league whose roster_positions aren't known labels each starter
    generically rather than guessing."""
    slots = starter_slots(roster_positions)
    starters = [pid for pid in (team.get("starters") or [])]
    if not slots:
        slots = ["START"] * len(starters)
    lineup = []
    for i, slot in enumerate(slots):
        pid = starters[i] if i < len(starters) else None
        filled = pid not in (None, "", "0")
        lineup.append({"slot": slot, "player": _player_entry(pid, players) if filled else None})
    starter_ids = {pid for pid in starters if pid not in (None, "", "0")}
    reserve_ids = [pid for pid in (team.get("reserve") or [])]
    bench = [_player_entry(pid, players) for pid in (team.get("players") or []) if pid not in starter_ids and pid not in reserve_ids]
    reserve = [_player_entry(pid, players) for pid in reserve_ids]
    return {"lineup": lineup, "bench": bench, "reserve": reserve}


def lineup_for_roster_id(roster_id: Any, roster_positions: list[str], raw_dir: Path = RAW_DIR) -> dict | None:
    """starting_lineup() for one roster_id from the ingested
    teams.json/players.json, or None if no team has that id."""
    teams, players = _load_teams_and_players(raw_dir)
    for team in teams:
        if str(team.get("roster_id")) == str(roster_id):
            return starting_lineup(team, players, roster_positions)
    return None


WAIVER_TYPES = {0: "rolling", 1: "reverse_standings", 2: "faab"}


def waiver_status(roster_id: Any, raw_dir: Path = RAW_DIR) -> dict:
    """How waivers work in this league and where this roster stands:
    Sleeper's waiver_type (0 rolling priority, 1 reverse standings,
    2 FAAB), the FAAB budget and this team's used/remaining, waiver
    position, minimum bid, and the day waivers run (0 = Sunday)."""
    league = _load(raw_dir, "league.json")
    settings = league.get("settings") or {}
    teams, _ = _load_teams_and_players(raw_dir)
    team = _team_by_roster_id(roster_id, teams) or {}
    ts = team.get("settings") or {}
    waiver_type = WAIVER_TYPES.get(settings.get("waiver_type"))
    budget = settings.get("waiver_budget") if waiver_type == "faab" else None
    used = ts.get("waiver_budget_used") if waiver_type == "faab" else None
    return {
        "waiver_type": waiver_type,
        "faab_budget": budget,
        "faab_used": used,
        "faab_remaining": (budget - (used or 0)) if budget is not None else None,
        "bid_min": settings.get("waiver_bid_min"),
        "waiver_position": ts.get("waiver_position"),
        "waiver_day_of_week": settings.get("waiver_day_of_week"),
        "waiver_clear_days": settings.get("waiver_clear_days"),
    }


class SleeperDirectory:
    """Sleeper's record for a player known by his nflverse name, position
    and team. The two sources spell names differently (suffixes,
    apostrophes, nicknames -- see player_index.name_key), and a bare
    full-name dict also let one "Josh Allen" answer for another, so the
    match is: same name key, then the candidate at the same position,
    then on the same team, then one who is on a team at all. Only when no
    name matches does it fall back to the one player with that surname at
    that position on that team (Sleeper's "Zonovan Knight" for nflverse's
    "Bam Knight"). None when Sleeper's data has nobody who fits.

    Why it exists at all (2026-10-05): a real waiver list led with De'Von
    Achane (Sleeper: IR, "Knee - ACL") and Case Keenum (QB2 behind Tyson
    Bagent) -- both facts were in players.json the whole time and nothing
    read them. It replaced an exact (full name, position) dict on
    2026-12-02, which missed every "Jr." / "III"."""

    FIELDS = ("full_name", "position", "team", "injury_status", "injury_body_part", "depth_chart_order")

    def __init__(self, players: dict):
        self.players = players
        self._by_key: dict[str, list[tuple[str, dict]]] = {}
        self._by_spot: dict[tuple[str, str, str], list[tuple[str, dict]]] = {}
        for pid, p in players.items():
            name = p.get("full_name")
            if not name:
                continue
            self._by_key.setdefault(player_index.name_key(name), []).append((pid, p))
            if p.get("team") and p.get("position"):
                spot = (player_index.last_name_key(name), p["position"].upper(), player_index.team_key(p["team"]))
                self._by_spot.setdefault(spot, []).append((pid, p))

    def find(self, name: str | None, position: str | None = None, team: str | None = None) -> dict | None:
        if not name:
            return None
        candidates = self._by_key.get(player_index.name_key(name), [])
        if candidates:
            def rank(item: tuple[str, dict]) -> tuple:
                p = item[1]
                return (
                    bool(position) and (p.get("position") or "").upper() == position.upper(),
                    bool(team) and player_index.team_key(p.get("team")) == player_index.team_key(team),
                    p.get("team") is not None,
                    p.get("full_name") == name,
                )
            pid, p = max(candidates, key=rank)  # max() keeps the first of equals: file order, as before
            if position and (p.get("position") or "").upper() != position.upper() and not (
                team and player_index.team_key(p.get("team")) == player_index.team_key(team)
            ):
                return None  # a namesake at another position on another team is a different person
        elif position and team:
            spot = self._by_spot.get((player_index.last_name_key(name), position.upper(), player_index.team_key(team)), [])
            if len(spot) != 1:
                return None
            pid, p = spot[0]
        else:
            return None
        return {"sleeper_id": pid, **{f: p.get(f) for f in self.FIELDS}}


_directory_cache: dict[str, SleeperDirectory] = {}


def sleeper_directory(raw_dir: Path = RAW_DIR) -> SleeperDirectory:
    """The league's SleeperDirectory, rebuilt only when players.json changes."""
    players = _load(raw_dir, "players.json")
    key = str(Path(raw_dir))
    with _payload_cache_lock:
        cached = _directory_cache.get(key)
    if cached is not None and cached.players is players:
        return cached
    directory = SleeperDirectory(players)
    with _payload_cache_lock:
        _directory_cache[key] = directory
        while len(_directory_cache) > _PAYLOAD_CACHE_MAX:
            _directory_cache.pop(next(iter(_directory_cache)))
    return directory


def sleeper_fetched_at(raw_dir: Path = RAW_DIR) -> str | None:
    """When the league's players.json was pulled from Sleeper (ISO 8601,
    UTC) -- the age of every injury designation and depth-chart fact the
    tools report. None if it can't be read."""
    try:
        return _read_payload(Path(raw_dir) / "players.json").get("fetched_at")
    except Exception:
        return None


def all_teams_faab(raw_dir: Path = RAW_DIR) -> list[dict]:
    """Every team's remaining FAAB (None in a non-FAAB league):
    [{roster_id, owner_display_name, faab_remaining, waiver_position}]."""
    league = _load(raw_dir, "league.json")
    settings = league.get("settings") or {}
    faab = WAIVER_TYPES.get(settings.get("waiver_type")) == "faab"
    budget = settings.get("waiver_budget")
    teams, _ = _load_teams_and_players(raw_dir)
    out = []
    for team in teams:
        ts = team.get("settings") or {}
        out.append({
            "roster_id": team.get("roster_id"),
            "owner_display_name": team.get("display_name"),
            "faab_remaining": (budget - (ts.get("waiver_budget_used") or 0)) if (faab and budget is not None) else None,
            "waiver_position": ts.get("waiver_position"),
        })
    return out


def team_roster_for_roster_id(roster_id: Any, raw_dir: Path = RAW_DIR) -> dict | None:
    """all_team_rosters()'s entry (players grouped with a per-position
    count) for one roster_id, or None if no team has it. The API's
    roster endpoint (Phase 5.2) uses this for the session's own roster."""
    for roster in all_team_rosters(raw_dir):
        if str(roster.get("roster_id")) == str(roster_id):
            return roster
    return None


def team_roster_for_owner(owner_display_name: str, raw_dir: Path = RAW_DIR) -> dict | None:
    """all_team_rosters()'s entry for the team owned by owner_display_name
    (case-insensitive exact match, same matching rule as
    team_record_for_owner/current_matchup_for_owner), or None if no team
    matches."""
    needle = owner_display_name.lower()
    for roster in all_team_rosters(raw_dir):
        if (roster.get("owner_display_name") or "").lower() == needle:
            return roster
    return None


def teams_by_nfl_team_count(nfl_team: str, raw_dir: Path = RAW_DIR) -> list[tuple[dict, int]]:
    """Return (team, count) pairs — how many of each fantasy team's
    rostered players currently play for the given real NFL team (e.g.
    "SF") — sorted descending, excluding teams with zero such players."""
    teams, players = _load_teams_and_players(raw_dir)
    needle = nfl_team.upper()
    counts = []
    for team in teams:
        count = sum(
            1
            for pid in (team.get("players") or [])
            if (players.get(pid) or {}).get("team", "").upper() == needle
        )
        if count:
            counts.append((team, count))
    return sorted(counts, key=lambda pair: pair[1], reverse=True)
