"""2026-12-02: two findings from the open items in TODO.md.

1. Reports were slow because one report parsed the league's players.json
   over a hundred times (profiled: 6.7 of a start/sit report's 8.5 seconds
   locally; 130-150 seconds in production during a refresh cycle).
   lookup._read_payload keeps the parsed file until it changes on disk.

2. nflverse writes "Brian Thomas Jr.", Sleeper writes "Brian Thomas". Every
   Sleeper fact joined by exact full name (injury designation, depth chart,
   headshot id) was silently missing for 34 of 423 players with signals in
   a real week -- so an Out designation never reached the waiver pool or
   the chat tools for those players. The join is now on a name key,
   position and team, in both directions.
"""
import json
from pathlib import Path

import numpy as np
import polars as pl

from evals import fit_ranking_weights as fit
from src.rag import lookup, player_index
from src.reasoning import recommend, report
from tests.test_report import (
    _LEAGUE_ID,
    _SEASON,
    _WEAK_WR_ROW,
    _WEAK_WR_SIGNAL_ROW,
    _WEEK,
    _setup,
)

THOMAS_ROW = {"gsis_id": "00-0039893", "display_name": "Brian Thomas Jr.", "position": "WR", "latest_team": "JAX", "last_season": 2026}
THOMAS_SIGNAL = {
    "player_id": "00-0039893", "player_name": "B.Thomas", "team": "JAX", "season": _SEASON, "as_of_week": _WEEK,
    "season_plays": 30, "epa_trend": 0.05, "red_zone_share": 0.2, "target_share": 0.25, "target_share_adjusted": 0.25,
    "opponent": "IND", "run_funnel_rate_vs_avg": 0.0, "implied_total": 24.0,
}
KNIGHT_ROW = {"gsis_id": "00-0037157", "display_name": "Bam Knight", "position": "RB", "latest_team": "ARI", "last_season": 2026}
MY_ROSTER = {"sleeper_wilson": {"full_name": "Jaylen Wilson", "position": "WR", "team": "MIA"}}


def _add_to_players_json(raw_dir: Path, extra: dict) -> None:
    path = raw_dir / "players.json"
    payload = json.loads(path.read_text())
    payload["data"].update(extra)
    path.write_text(json.dumps(payload))


def _index(*rows: dict) -> pl.DataFrame:
    return player_index.build_player_index(2026, pl.DataFrame(list(rows)))


# ---- the players.json cache ----


def test_players_json_is_parsed_once_and_again_only_after_it_changes(tmp_path, monkeypatch):
    raw_dir, _, _ = _setup(tmp_path, monkeypatch, MY_ROSTER, [_WEAK_WR_SIGNAL_ROW], pl.DataFrame([_WEAK_WR_ROW]))
    parsed = []
    real_loads = json.loads
    monkeypatch.setattr(lookup.json, "loads", lambda text, *a, **kw: parsed.append(len(text)) or real_loads(text, *a, **kw))
    lookup._payload_cache.clear()

    first = lookup._load(raw_dir, "players.json")
    for _ in range(5):
        assert lookup._load(raw_dir, "players.json") is first
    assert lookup.sleeper_fetched_at(raw_dir) == "2026-01-01T00:00:00Z"
    assert len(parsed) == 1, "six reads and the fetched_at stamp cost one parse"

    _add_to_players_json(raw_dir, {"new_guy": {"full_name": "New Guy", "position": "WR", "team": "DAL"}})
    before = len(parsed)  # the helper above parses the file itself
    assert "new_guy" in lookup._load(raw_dir, "players.json"), "a rewritten file is re-read on the next call"
    assert "new_guy" in lookup._load(raw_dir, "players.json")
    assert len(parsed) == before + 1


def test_only_players_json_is_cached_so_callers_may_modify_the_small_files_rows(tmp_path, monkeypatch):
    raw_dir, _, _ = _setup(tmp_path, monkeypatch, MY_ROSTER, [_WEAK_WR_SIGNAL_ROW], pl.DataFrame([_WEAK_WR_ROW]))
    teams = lookup._load(raw_dir, "teams.json")
    teams[0]["display_name"] = "scribbled on"
    assert lookup._load(raw_dir, "teams.json")[0]["display_name"] != "scribbled on"


def test_the_cache_holds_a_bounded_number_of_leagues(tmp_path):
    lookup._payload_cache.clear()
    for i in range(lookup._PAYLOAD_CACHE_MAX + 3):
        d = tmp_path / str(i)
        d.mkdir()
        (d / "players.json").write_text(json.dumps({"fetched_at": "t", "data": {}}))
        lookup._load(d, "players.json")
    assert len(lookup._payload_cache) == lookup._PAYLOAD_CACHE_MAX


# ---- names ----


def test_name_key_drops_suffixes_and_punctuation_but_keeps_the_name():
    assert player_index.name_key("Marvin Harrison Jr.") == player_index.name_key("Marvin Harrison") == "marvin harrison"
    assert player_index.name_key("Kenneth Walker III") == "kenneth walker"
    assert player_index.name_key("Tre' Harris") == player_index.name_key("Tre Harris")
    assert player_index.name_key("A.J. Brown") == player_index.name_key("AJ Brown")
    assert player_index.name_key("V") == "v", "a lone token is never treated as a suffix"
    assert player_index.last_name_key("Deebo Samuel Sr.") == "samuel"


def test_a_suffix_free_name_resolves_to_the_suffixed_player():
    index = _index(THOMAS_ROW, _WEAK_WR_ROW)
    result = player_index.resolve_player("Brian Thomas", index)
    assert result.match_type == "exact" and result.candidates[0].player_id == "00-0039893"


def test_a_shared_name_stays_ambiguous_without_hints_and_resolves_with_them():
    lb_turned_te = {"gsis_id": "00-0030001", "display_name": "Josh Allen", "position": "TE", "latest_team": "JAX", "last_season": 2026}
    qb = {"gsis_id": "00-0034857", "display_name": "Josh Allen", "position": "QB", "latest_team": "BUF", "last_season": 2026}
    index = _index(lb_turned_te, qb)
    assert player_index.resolve_player("Josh Allen", index).match_type == "ambiguous"
    hinted = player_index.resolve_player("Josh Allen", index, position="QB", team="BUF")
    assert hinted.match_type == "exact" and hinted.candidates[0].player_id == "00-0034857"
    # A hint that fits nobody narrows nothing: still ambiguous, never a guess.
    assert player_index.resolve_player("Josh Allen", index, position="K").match_type == "ambiguous"


def test_a_nickname_resolves_only_through_position_and_team():
    index = _index(KNIGHT_ROW, _WEAK_WR_ROW)
    assert player_index.resolve_player("Zonovan Knight", index).match_type == "none"
    hinted = player_index.resolve_player("Zonovan Knight", index, position="RB", team="ARI")
    assert hinted.match_type == "exact" and hinted.candidates[0].player_name == "Bam Knight"
    assert player_index.resolve_player("Zonovan Knight", index, position="RB", team="SEA").match_type == "none"
    assert player_index.resolve_player("Knight", index, position="RB", team="ARI").match_type == "exact"  # the fuzzy tier, as before


def test_two_same_surname_backs_on_one_team_are_not_guessed_between():
    other = {"gsis_id": "00-0037999", "display_name": "Trey Knight", "position": "RB", "latest_team": "ARI", "last_season": 2026}
    index = _index(KNIGHT_ROW, other)
    assert player_index.resolve_player("Zonovan Knight", index, position="RB", team="ARI").match_type == "none"


# ---- Sleeper's record for an nflverse player ----


def _directory() -> lookup.SleeperDirectory:
    return lookup.SleeperDirectory({
        "1": {"full_name": "Brian Thomas", "position": "WR", "team": "JAX", "injury_status": "Out", "injury_body_part": "Ankle", "depth_chart_order": 1},
        "2": {"full_name": "Brian Thomas", "position": "LB", "team": None},
        "3": {"full_name": "Josh Allen", "position": "LB", "team": "JAX", "injury_status": "Out"},
        "4": {"full_name": "Josh Allen", "position": "QB", "team": "BUF", "depth_chart_order": 1},
        "5": {"full_name": "Zonovan Knight", "position": "RB", "team": "ARI", "depth_chart_order": 3},
        "6": {"full_name": "Patrick Ricard", "position": "FB", "team": "NYG"},
        "7": {"position": "DEF", "team": "TB"},
    })


def test_sleeper_directory_matches_across_spellings_and_never_to_a_namesake():
    d = _directory()
    thomas = d.find("Brian Thomas Jr.", "WR", "JAX")
    assert thomas["sleeper_id"] == "1" and thomas["injury_status"] == "Out" and thomas["injury_body_part"] == "Ankle"
    # The quarterback does not inherit the linebacker's Out designation (a bare full-name dict let the last one win).
    allen = d.find("Josh Allen", "QB", "BUF")
    assert allen["sleeper_id"] == "4" and allen["injury_status"] is None
    assert d.find("Bam Knight", "RB", "ARI")["sleeper_id"] == "5"
    assert d.find("Bam Knight", "RB", "SEA") is None
    assert d.find("Patrick Ricard", "RB", "NYG")["sleeper_id"] == "6", "same name and team: Sleeper's FB is nflverse's RB"
    assert d.find("Josh Allen", "WR", "DAL") is None, "a namesake at another position on another team is nobody"
    assert d.find("Nobody Here", "WR", "DAL") is None and d.find(None) is None


def test_sleeper_directory_is_rebuilt_when_players_json_changes(tmp_path, monkeypatch):
    raw_dir, _, _ = _setup(tmp_path, monkeypatch, MY_ROSTER, [_WEAK_WR_SIGNAL_ROW], pl.DataFrame([_WEAK_WR_ROW]))
    first = lookup.sleeper_directory(raw_dir)
    assert lookup.sleeper_directory(raw_dir) is first
    assert first.find("Brian Thomas Jr.", "WR", "JAX") is None
    _add_to_players_json(raw_dir, {"s_thomas": {"full_name": "Brian Thomas", "position": "WR", "team": "JAX", "injury_status": "Out"}})
    assert lookup.sleeper_directory(raw_dir).find("Brian Thomas Jr.", "WR", "JAX")["injury_status"] == "Out"


# ---- end to end: the designation reaches the tools and the waiver pool ----


def test_an_out_designation_reaches_chat_for_a_player_whose_name_carries_a_suffix(tmp_path, monkeypatch):
    raw_dir, persist_dir, signals_dir = _setup(tmp_path, monkeypatch, MY_ROSTER, [_WEAK_WR_SIGNAL_ROW, THOMAS_SIGNAL],
                                               pl.DataFrame([_WEAK_WR_ROW, THOMAS_ROW]))
    _add_to_players_json(raw_dir, {"s_thomas": {"full_name": "Brian Thomas", "position": "WR", "team": "JAX",
                                                "injury_status": "Out", "injury_body_part": "Ankle", "depth_chart_order": 1}})
    ctx = recommend.RecommendContext(raw_dir=raw_dir, persist_dir=persist_dir, season=_SEASON, as_of_week=_WEEK,
                                     player_idx=player_index.build_player_index(_SEASON), signals_dir=signals_dir)

    out = recommend.dispatch_tool("get_player_signals", {"player_name": "Brian Thomas Jr."}, ctx)
    assert out["resolved"] and out["injury_status"] == "Out" and out["injury_body_part"] == "Ankle"
    assert out["unavailable_this_week"] is True and out["depth_chart_order"] == 1

    ranked = recommend.dispatch_tool("rank_players", {"player_names": ["Brian Thomas Jr.", "Jaylen Wilson"]}, ctx)
    assert [u["name"] for u in ranked["unavailable"]] == ["Brian Thomas Jr."]
    assert ranked["unavailable"][0]["injury_status"] == "Out"


def test_the_waiver_pool_leaves_out_an_out_player_whose_name_carries_a_suffix(tmp_path, monkeypatch):
    raw_dir, persist_dir, signals_dir = _setup(tmp_path, monkeypatch, MY_ROSTER, [_WEAK_WR_SIGNAL_ROW, THOMAS_SIGNAL],
                                               pl.DataFrame([_WEAK_WR_ROW, THOMAS_ROW]))
    _add_to_players_json(raw_dir, {"s_thomas": {"full_name": "Brian Thomas", "position": "WR", "team": "JAX", "injury_status": "IR"}})

    result = report.generate_report("waiver_pickups", _LEAGUE_ID, raw_dir=raw_dir, persist_dir=persist_dir, season=_SEASON,
                                    as_of_week=_WEEK, signals_dir=signals_dir)
    assert "Brian Thomas Jr." not in [e["name"] for e in result["entries"]]
    assert any("Brian Thomas Jr. (IR)" in n for n in result["notes"])

    # Healthy, he is a pickup and carries Sleeper's id (the headshot) although the two names differ.
    _add_to_players_json(raw_dir, {"s_thomas": {"full_name": "Brian Thomas", "position": "WR", "team": "JAX", "injury_status": None}})
    result = report.generate_report("waiver_pickups", _LEAGUE_ID, raw_dir=raw_dir, persist_dir=persist_dir, season=_SEASON,
                                    as_of_week=_WEEK, signals_dir=signals_dir)
    entry = next(e for e in result["entries"] if e["name"] == "Brian Thomas Jr.")
    assert entry["sleeper_id"] == "s_thomas"


def test_a_rostered_player_sleeper_names_differently_is_not_offered_as_a_pickup(tmp_path, monkeypatch):
    knight_signal = {**THOMAS_SIGNAL, "player_id": KNIGHT_ROW["gsis_id"], "player_name": "B.Knight", "team": "ARI"}
    roster = {**MY_ROSTER, "s_knight": {"full_name": "Zonovan Knight", "position": "RB", "team": "ARI"}}
    raw_dir, persist_dir, signals_dir = _setup(tmp_path, monkeypatch, roster, [_WEAK_WR_SIGNAL_ROW, knight_signal],
                                               pl.DataFrame([_WEAK_WR_ROW, KNIGHT_ROW]))
    result = report.generate_report("waiver_pickups", _LEAGUE_ID, raw_dir=raw_dir, persist_dir=persist_dir, season=_SEASON,
                                    as_of_week=_WEEK, signals_dir=signals_dir)
    assert "Bam Knight" not in [e["name"] for e in result["entries"]]
    drop = report.generate_report("drop", _LEAGUE_ID, raw_dir=raw_dir, persist_dir=persist_dir, season=_SEASON,
                                  as_of_week=_WEEK, signals_dir=signals_dir)
    assert not any("identity-resolve" in n for n in drop["notes"]), "he resolves through his position and team"


# ---- the harness: Step 3's team-level candidates and Step 4's boosted trees ----


def test_team_level_candidates_use_only_the_weeks_own_inputs():
    rows = {
        "a": {"team": "DAL", "opponent": "NYG", "implied_total": 28.0, "target_share": 0.30},
        "b": {"team": "DAL", "opponent": "NYG", "implied_total": 28.0, "target_share": 0.20},
        "c": {"team": "DAL", "opponent": "NYG", "implied_total": 28.0, "target_share": 0.10},
        "g": {"team": "NYG", "opponent": "DAL", "implied_total": 20.0, "target_share": 0.25},
    }
    proxy = {"a": {"team": "DAL", "season_points_so_far_proxy": 60.0}, "b": {"team": "DAL", "season_points_so_far_proxy": 30.0},
             "c": {"team": "DAL", "season_points_so_far_proxy": 10.0}, "g": {"team": "NYG", "season_points_so_far_proxy": 40.0}}
    out_ids, recent = {"b", "c"}, {"b"}
    ctx = fit.team_context(rows, proxy, out_ids, recent)
    a = fit.team_features("a", "WR", rows["a"], proxy["a"], ctx, out_ids)
    assert a["spread"] == 8.0 and a["team_point_share"] == 0.6 and round(a["implied_share"], 2) == 16.8
    assert round(a["teammate_out_share"], 2) == 0.30 and a["teammate_new_out_share"] == 0.20
    g = fit.team_features("g", "WR", rows["g"], proxy["g"], ctx, out_ids)
    assert g["spread"] == -8.0 and g["teammate_out_share"] == 0.0
    assert fit.team_features("b", "WR", rows["b"], proxy["b"], ctx, out_ids)["teammate_out_share"] is None  # he is the one who is out
    assert fit.team_features("q", "QB", rows["a"], None, ctx, out_ids)["teammate_out_share"] is None
    assert set(a) <= set(fit.CANDIDATE_FEATURES)


def test_boosted_trees_learn_a_rule_no_linear_score_can():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(4000, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(float)  # XOR: a linear model is at chance
    model = fit.BoostedTrees(trees=60, depth=3, shrink=0.2, min_leaf=20).fit(X[:3000], y[:3000])
    accuracy = float(((model.decision(X[3000:]) > 0) == (y[3000:] == 1)).mean())
    assert accuracy > 0.95
    w = fit.fit_logistic(np.vstack([X[:3000], -X[:3000]]), np.concatenate([y[:3000], 1 - y[:3000]]), iters=200)
    assert abs(float(((X[3000:] @ w > 0) == (y[3000:] == 1)).mean()) - 0.5) < 0.1


# ---- the retrospective: who could not play that week, as-of ----


def test_the_retrospective_reads_roster_status_per_player_week_and_names_its_rules(tmp_path):
    from evals import retrospective_lineups as retro

    d = tmp_path / "rosters_weekly"
    d.mkdir()
    pl.DataFrame([
        {"season": 2026, "week": 3, "game_type": "REG", "gsis_id": "a", "status": "ACT"},
        {"season": 2026, "week": 4, "game_type": "REG", "gsis_id": "a", "status": "RES"},
        {"season": 2026, "week": 4, "game_type": "REG", "gsis_id": "b", "status": "INA"},
        {"season": 2026, "week": 1, "game_type": "POST", "gsis_id": "a", "status": "CUT"},
    ]).write_parquet(d / "rosters_weekly_2026.parquet")
    statuses = retro.load_roster_statuses(tmp_path, 2026)
    assert statuses == {("a", 3): "ACT", ("a", 4): "RES", ("b", 4): "INA"}
    assert retro.load_roster_statuses(tmp_path, 2025) == {}
    # reserve: a reserve-list player is out, a gameday inactive is still a candidate; gameday rules both out.
    assert "RES" not in retro.ROSTER_STATUS_RULES["reserve"] and "INA" in retro.ROSTER_STATUS_RULES["reserve"]
    assert retro.ROSTER_STATUS_RULES["gameday"] == {"ACT"} and retro.ROSTER_STATUS_RULES["none"] is None


def test_the_retrospective_leaves_a_slot_open_when_nobody_eligible_is_left():
    from evals import retrospective_lineups as retro

    kicker = {"player_id": "k1", "name": "Some Kicker", "position": "K", "team": "DAL", "injury_status": None,
              "depth_chart_order": None, "actual": 9.0,
              "row": {"player_id": "k1", "ppg": 8.0, "games_played": 3, "ppg_prior_season": None, "stale": False,
                      "source_season": 2026, "source_as_of_week": 4, "unit": True}}
    started, decisions, open_slots = retro.fill_by_ranking([kicker], {"K": 1, "FLEX": 1})
    assert [c["name"] for c in started] == ["Some Kicker"] and decisions == [] and open_slots == 1


# ---- the harness: expert consensus is only ever read from before kickoff ----


def test_a_consensus_scrape_is_used_only_for_games_that_kick_off_after_it():
    from datetime import date

    schedules = pl.DataFrame([
        {"season": 2024, "week": 4, "game_type": "REG", "gameday": "2024-09-30", "home_team": "DET", "away_team": "SEA"},  # last game of week 4 (Monday)
        {"season": 2024, "week": 5, "game_type": "REG", "gameday": "2024-10-03", "home_team": "ATL", "away_team": "TB"},   # Thursday
        {"season": 2024, "week": 5, "game_type": "REG", "gameday": "2024-10-06", "home_team": "DAL", "away_team": "PIT"},  # Sunday
    ])
    scrapes = pl.DataFrame([
        {"scrape_date": date(2024, 9, 27), "player_id": "a", "page_type": "weekly-rb", "rank": 9},   # last week's scrape
        {"scrape_date": date(2024, 10, 4), "player_id": "a", "page_type": "weekly-rb", "rank": 2},   # Friday of week 5
        {"scrape_date": date(2024, 10, 4), "player_id": "b", "page_type": "weekly-rb", "rank": 30},
        {"scrape_date": date(2024, 10, 6), "player_id": "a", "page_type": "weekly-rb", "rank": 1},   # game day itself: too late
    ])
    by_date, team_scrape = fit.ecr_for_week(scrapes, schedules, 2024, 5)
    assert team_scrape == {"DAL": "2024-10-04", "PIT": "2024-10-04"}, "the Thursday teams have no scrape that predates their game"
    assert set(by_date) == {"2024-10-04"}, "last week's scrape and the game-day one are never read"

    a = fit.ecr_features("a", "DAL", by_date, team_scrape)
    assert a["_ecr_covered"] and a["ecr_inv_sqrt"] == 1 / 2 ** 0.5 and a["ecr_log"] > fit.ecr_features("b", "PIT", by_date, team_scrape)["ecr_log"]
    unranked = fit.ecr_features("nobody", "DAL", by_date, team_scrape)
    assert unranked == {"ecr_inv_sqrt": 0.0, "ecr_log": 0.0, "_ecr_covered": True}, "covered but unranked is the bottom, not missing"
    assert fit.ecr_features("a", "ATL", by_date, team_scrape)["_ecr_covered"] is False
