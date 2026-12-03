"""Fit the ranking score's weights on real history instead of guessing them.

Phase 6 / strategy 2 (2026-09-21). src/reasoning/ranking.py's opportunity
score was a hand-set linear combination ("simple, documented, not
fitted"), and the first real decision eval scored 52% on 400 dilemmas.
This script builds the same features the product has at query time --
strictly as-of each week -- for every regular-season week of the train
seasons, forms same-position pairs of players who both played that week,
labels each pair by who actually scored more (nflverse box scores under
one fixed scoring format), and fits a logistic model on the feature
DIFFERENCES with no intercept. A no-intercept pairwise logistic model IS
a linear score: P(a > b) = sigmoid(w . (f_a - f_b)), so the fitted w are
directly the weights for score(x) = w . f(x). It is then scored on
held-out seasons against baselines (the old hand weights, points-per-game
alone, last season's points-per-game alone).

Features per player (missing -> 0, exactly as the product treats a
signal that isn't computed):
  ppg                      points per game this season, weeks < as-of  (Phase 6 proxy)
  ppg_prior                points per game over all of last season
  target_share             opponent-adjusted when available, else raw
  red_zone_share
  epa_trend                only when trustworthy (>= MIN_TREND_PLAYS plays), else 0
  implied_total            team's implied total this week
  cpoe                     passers only (NGS completion % over expected)
  run_funnel_rate_vs_avg   this week's opponent defense lean

Usage:
    python -m evals.fit_ranking_weights                 # train 2023, test 2024
    python -m evals.fit_ranking_weights --train 2022 2023 --test 2024

Writes evals/results/<date>_ranking_fit.json (weights, metrics, config)
and prints the weights to paste into ranking.py. No model call, no cost.
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from src.ingest import nflverse, ngs
from src.reasoning import ranking
from src.signals import matchup_signals
from src.reasoning import points_proxy as pp
from src.signals import player_stats as ps

RESULTS_DIR = Path(__file__).resolve().parent / "results"
# One fixed format for fitting. Weights are unit-free multipliers on
# per-game points etc.; each league still computes its own ppg from its
# own scoring at query time.
FIT_SCORING = {"rec": 0.5, "pass_td": 4, "pass_yd": 0.04, "pass_int": -1, "pass_2pt": 2, "rush_yd": 0.1, "rush_td": 6,
               "rush_2pt": 2, "rec_yd": 0.1, "rec_td": 6, "rec_2pt": 2, "fum_lost": -2}
BASE_FEATURES = ["ppg", "ppg_prior", "target_share", "red_zone_share", "epa_trend", "implied_total", "cpoe", "run_funnel_rate_vs_avg"]
# Step 3 candidates (2026-09-22), each accepted only if held-out accuracy moves on BOTH test seasons:
#   opp_pos_allowed_rel  this week's opponent's fantasy points allowed per game to the player's position, as-of,
#                        relative to the league average for that position (allowed/avg - 1); 0 when unknown
#   ppg_last3            points per game over the previous 3 weeks (recency), as-of
#   opp_epa_allowed_rel  this week's opponent defense's EPA allowed per play on the plays that matter for the
#                        position (rush plays for RBs, pass plays for QB/WR/TE), as-of, minus the league mean --
#                        the in-season-available cousin of a coverage/scheme signal (positive = softer defense)
#   snap_pct             the player's offensive snap share, mean over his games before the as-of week (nflverse
#                        snap counts, PFR ids mapped to GSIS through the players table) -- volume that leads targets
#   snap_pct_last        his snap share in his most recent game before the as-of week (a role change shows here first)
# Step 3, the rest of the list (2026-12-02):
#   spread               the team's implied total minus its opponent's (Vegas spread; positive = favored)
#   team_point_share     the player's share of his team's skill-position fantasy points before the as-of week
#   implied_share        implied_total x team_point_share -- the "share-scaled implied total" the Ferguson/Likely RCA
#                        asked for (the plain term pays every player on a high-total team the same)
#   teammate_out_share   the summed as-of target share of same-team players the final NFL injury report lists Out
#                        this week (the "target vacuum"); 0 for quarterbacks
#   teammate_new_out_share  the same, counting only teammates who had a stat line in one of the previous two weeks
#                        (a long-absent player's targets are already in everyone's numbers)
# Expert consensus (2026-12-03). nflverse/dynastyprocess publish FantasyPros' weekly expert-consensus rankings
# (ECR) per position, scraped about once a week (Fridays) back to 2020, with an id map to GSIS. This is the
# "what a user would otherwise do" comparison the accuracy write-up said could not be measured without a paid
# feed, and a candidate feature:
#   ecr_inv_sqrt         1/sqrt(positional rank) in the latest scrape strictly BEFORE the player's game day and
#                        after the previous week's last game; 0 when he is not ranked that week
#   ecr_log              log(100 / rank), floored at 0 -- the same information on a flatter curve
# A pair is `ecr_covered` when both players' teams have such a scrape (a Thursday game usually has none: the
# scrape is the day after). --covered-only restricts train and test to those pairs, so every variant in a sweep
# is scored on the same pairs.
CANDIDATE_FEATURES = ["opp_pos_allowed_rel", "ppg_last3", "opp_epa_allowed_rel", "snap_pct", "snap_pct_last",
                      "spread", "team_point_share", "implied_share", "teammate_out_share", "teammate_new_out_share",
                      "ecr_inv_sqrt", "ecr_log"]
ECR_PAGES = {"weekly-qb": "QB", "weekly-rb": "RB", "weekly-wr": "WR", "weekly-te": "TE"}
FEATURES = list(BASE_FEATURES)
# --blend K replaces ppg/ppg_prior with one shrunk estimate: (games*ppg + K*ppg_prior)/(games+K) -- K prior-season
# "pseudo-games", so one big week early in the season doesn't read like a season's average. With no prior season the
# raw ppg is used; with no games yet, the prior alone.
BLEND_K: float | None = None
MIN_POINTS_BOTH = 5.0     # both players fantasy-relevant that week -- same spirit as build_decision_questions' 8
PAIRS_PER_GROUP = 300     # per (season, week, position), seeded


# --no-prior-zero (2026-10-05): a player with NO stat line last season (didn't play, or a rookie) is shrunk toward
# zero with the same K pseudo-games instead of taking his raw average -- the Case Keenum case: one 24-point start
# and no 2025 line ranked him the #1 waiver QB and over Mahomes in a superflex league.
NO_PRIOR_ZERO = False
# --no-prior-position-mean: the same, but toward the position's average prior-season ppg (set per build_pairs season).
NO_PRIOR_POSITION_MEAN = False
POSITION_PRIOR_MEAN: dict[str, float] = {}
# --team-change-k K2 (2026-10-14): a player whose team this season differs from his team at the end of last season
# is shrunk toward last season with K2 pseudo-games instead of K. The Ferguson-over-Likely RCA: Likely's 4.0 ppg as
# Baltimore's TE2 in 2025 outweighed four 2026 games as the Giants' TE1 (10.5 ppg, 31% target share) under K=4.
TEAM_CHANGE_K: float | None = None


def blended_ppg(proxy: dict | None, prior: dict | None, k: float, position: str | None = None) -> float | None:
    ppg, games = (proxy or {}).get("ppg"), (proxy or {}).get("games_played") or 0
    prior_ppg = (prior or {}).get("ppg")
    if TEAM_CHANGE_K is not None and (proxy or {}).get("team") and (prior or {}).get("team") \
            and proxy["team"] != prior["team"] and ppg is not None and games:
        k = TEAM_CHANGE_K
    if ppg is None and prior_ppg is None:
        return None
    if prior_ppg is None:
        if NO_PRIOR_POSITION_MEAN and position in POSITION_PRIOR_MEAN:
            prior_ppg = POSITION_PRIOR_MEAN[position]
        else:
            return (games * ppg) / (games + k) if NO_PRIOR_ZERO else ppg
    if ppg is None:
        return prior_ppg
    return (games * ppg + k * prior_ppg) / (games + k)


def features_for(row: dict | None, proxy: dict | None, prior: dict | None, extra: dict | None = None, position: str | None = None) -> list[float]:
    row = row or {}
    extra = extra or {}
    if BLEND_K is not None:
        proxy = {"ppg": blended_ppg(proxy, prior, BLEND_K, position)}
        prior = {"ppg": None}
    share = row.get("target_share_adjusted")
    share = share if share is not None else row.get("target_share")
    trend = row.get("epa_trend") if (row.get("epa_trend") is not None and ranking.trend_is_trustworthy(row)) else None
    vals = {
        "ppg": (proxy or {}).get("ppg"),
        "ppg_prior": (prior or {}).get("ppg"),
        "target_share": share,
        "red_zone_share": row.get("red_zone_share"),
        "epa_trend": trend,
        "implied_total": row.get("implied_total"),
        "cpoe": row.get("cpoe"),
        "run_funnel_rate_vs_avg": row.get("run_funnel_rate_vs_avg"),
        "opp_pos_allowed_rel": extra.get("opp_pos_allowed_rel"),
        "ppg_last3": extra.get("ppg_last3"),
        "opp_epa_allowed_rel": extra.get("opp_epa_allowed_rel"),
        "snap_pct": extra.get("snap_pct"),
        "snap_pct_last": extra.get("snap_pct_last"),
        "spread": extra.get("spread"),
        "team_point_share": extra.get("team_point_share"),
        "implied_share": extra.get("implied_share"),
        "teammate_out_share": extra.get("teammate_out_share"),
        "teammate_new_out_share": extra.get("teammate_new_out_share"),
        "ecr_inv_sqrt": extra.get("ecr_inv_sqrt"),
        "ecr_log": extra.get("ecr_log"),
    }
    return [float(vals[f]) if vals[f] is not None else 0.0 for f in FEATURES]


def defense_epa_allowed(pbp: pl.DataFrame, season: int, as_of_week: int) -> dict[tuple[str, str], float]:
    """Per (defense, "rush"|"pass"): mean EPA allowed per play on regular-
    season plays before as_of_week, plus the league mean keyed ("*", kind)."""
    plays = pbp.filter((pl.col("season") == season) & (pl.col("week") < as_of_week) & (pl.col("season_type") == "REG")
                       & pl.col("epa").is_not_null() & pl.col("defteam").is_not_null())
    out: dict[tuple[str, str], float] = {}
    for kind, col in (("rush", "rush_attempt"), ("pass", "pass_attempt")):
        sub = plays.filter(pl.col(col) == 1)
        if sub.is_empty():
            continue
        for row in sub.group_by("defteam").agg(pl.col("epa").mean().alias("epa")).to_dicts():
            out[(row["defteam"], kind)] = float(row["epa"])
        out[("*", kind)] = float(sub["epa"].mean())
    return out


def snap_shares(season: int) -> pl.DataFrame:
    """player_id (GSIS), week, offense_pct for regular-season games, from
    nflverse snap counts joined to the players table on PFR id."""
    import nflreadpy as nfl

    snaps = nfl.load_snap_counts([season]).filter(pl.col("game_type") == "REG").select("pfr_player_id", "week", "offense_pct")
    ids = nfl.load_players().select(pl.col("pfr_id").alias("pfr_player_id"), pl.col("gsis_id").alias("player_id")).drop_nulls()
    return snaps.join(ids, on="pfr_player_id", how="inner").select("player_id", "week", "offense_pct")


def snap_features(snaps: pl.DataFrame, as_of_week: int) -> dict[str, dict]:
    before = snaps.filter(pl.col("week") < as_of_week)
    if before.is_empty():
        return {}
    mean = before.group_by("player_id").agg(pl.col("offense_pct").mean().alias("snap_pct"))
    last = before.sort("week").group_by("player_id").agg(pl.col("offense_pct").last().alias("snap_pct_last"))
    return {r["player_id"]: {"snap_pct": r["snap_pct"], "snap_pct_last": r["snap_pct_last"]}
            for r in mean.join(last, on="player_id").to_dicts()}


def team_context(rows: dict[str, dict], proxy: dict[str, dict], out_ids: set[str], recent_ids: set[str]) -> dict:
    """Per-team numbers the Step 3 team-level candidates need, all from
    data available before the as-of week's kickoff: each team's implied
    total (from this week's signals rows), its skill-position fantasy
    points so far (by each player's latest team), and the summed as-of
    target share of its players listed Out this week (all of them, and
    only those active in the last two weeks)."""
    implied: dict[str, float] = {}
    for r in rows.values():
        if r.get("team") and r.get("implied_total") is not None:
            implied[r["team"]] = float(r["implied_total"])
    team_points: dict[str, float] = {}
    for pr in proxy.values():
        if pr.get("team"):
            team_points[pr["team"]] = team_points.get(pr["team"], 0.0) + float(pr.get("season_points_so_far_proxy") or 0.0)
    out_share: dict[str, float] = {}
    new_out_share: dict[str, float] = {}
    for pid in out_ids:
        r = rows.get(pid)
        if not r or not r.get("team") or r.get("target_share") is None:
            continue
        out_share[r["team"]] = out_share.get(r["team"], 0.0) + float(r["target_share"])
        if pid in recent_ids:
            new_out_share[r["team"]] = new_out_share.get(r["team"], 0.0) + float(r["target_share"])
    return {"implied": implied, "team_points": team_points, "out_share": out_share, "new_out_share": new_out_share}


def team_features(pid: str, position: str | None, row: dict, proxy: dict | None, ctx: dict, out_ids: set[str]) -> dict:
    team, opp = row.get("team"), row.get("opponent")
    implied = ctx["implied"]
    spread = implied[team] - implied[opp] if team in implied and opp in implied else None
    share = None
    pts, own_team = (proxy or {}).get("season_points_so_far_proxy"), (proxy or {}).get("team") or team
    if pts is not None and (ctx["team_points"].get(own_team) or 0) > 0:
        share = max(0.0, float(pts)) / ctx["team_points"][own_team]
    implied_share = float(row["implied_total"]) * share if (share is not None and row.get("implied_total") is not None) else None
    vacuum = position != "QB" and pid not in out_ids and team is not None
    return {"spread": spread, "team_point_share": share, "implied_share": implied_share,
            "teammate_out_share": ctx["out_share"].get(team, 0.0) if vacuum else None,
            "teammate_new_out_share": ctx["new_out_share"].get(team, 0.0) if vacuum else None}


_ECR: pl.DataFrame | None = None


def ecr_scrapes() -> pl.DataFrame:
    """Every weekly positional ECR scrape: scrape_date (date), player_id
    (GSIS), position, rank (1 = the consensus top player at the position in
    that scrape). Network, once per process."""
    global _ECR
    if _ECR is None:
        import nflreadpy as nfl

        ids = nfl.load_ff_playerids().select(pl.col("fantasypros_id").cast(pl.Utf8).alias("id"), pl.col("gsis_id").alias("player_id")).drop_nulls()
        raw = nfl.load_ff_rankings("all").filter(pl.col("page_type").is_in(list(ECR_PAGES)))
        _ECR = (
            raw.select(pl.col("scrape_date").cast(pl.Utf8).str.to_date().alias("scrape_date"), pl.col("page_type"),
                       pl.col("id").cast(pl.Utf8), pl.col("ecr").cast(pl.Float64))
            .drop_nulls()
            .with_columns(pl.col("ecr").rank("ordinal").over("scrape_date", "page_type").alias("rank"))
            .join(ids, on="id", how="inner")
            .select("scrape_date", "player_id", "page_type", "rank")
        )
    return _ECR


def ecr_for_week(scrapes: pl.DataFrame, schedules: pl.DataFrame, season: int, week: int) -> tuple[dict[str, dict[str, int]], dict[str, str]]:
    """({scrape date: {player_id: rank}}, {team: the scrape date to use}) for
    one week. A team's scrape is the latest one strictly before its game day
    and strictly after the previous week's last game day, so nothing in it
    postdates the kickoff it is used for; a team with no such scrape is
    absent from the second dict."""
    from datetime import date as _date

    reg = schedules.filter((pl.col("season") == season) & (pl.col("game_type") == "REG"))
    this = reg.filter(pl.col("week") == week)
    if this.is_empty():
        return {}, {}
    day = lambda v: v if isinstance(v, _date) else _date.fromisoformat(str(v)[:10])  # noqa: E731
    game_day: dict[str, _date] = {}
    for g in this.select("gameday", "home_team", "away_team").to_dicts():
        game_day[g["home_team"]] = game_day[g["away_team"]] = day(g["gameday"])
    prev = reg.filter(pl.col("week") == week - 1)
    floor = max((day(v) for v in prev["gameday"].to_list()), default=_date(season, 8, 1))
    dates = sorted(d for d in scrapes["scrape_date"].unique().to_list() if floor < d < max(game_day.values()))
    by_date = {str(d): {r["player_id"]: int(r["rank"]) for r in scrapes.filter(pl.col("scrape_date") == d).to_dicts()} for d in dates}
    team_scrape = {}
    for team, g in game_day.items():
        usable = [d for d in dates if d < g]
        if usable:
            team_scrape[team] = str(usable[-1])
    return by_date, team_scrape


def ecr_features(pid: str, team: str | None, by_date: dict, team_scrape: dict) -> dict:
    import math

    scrape = team_scrape.get(team or "")
    if scrape is None:
        return {"ecr_inv_sqrt": None, "ecr_log": None, "_ecr_covered": False}
    rank = by_date[scrape].get(pid)
    if rank is None:
        return {"ecr_inv_sqrt": 0.0, "ecr_log": 0.0, "_ecr_covered": True}
    return {"ecr_inv_sqrt": 1 / math.sqrt(rank), "ecr_log": max(0.0, math.log(100 / rank)), "_ecr_covered": True}


def build_pairs(season: int, weeks: range, seed: int = 0) -> list[dict]:
    """All the as-of features + outcomes for one season, as pairs."""
    pbp = nflverse.fetch_pbp(season)
    scrapes = ecr_scrapes() if any(f.startswith("ecr") for f in FEATURES) else None
    injuries = None
    if any(f.startswith("teammate") for f in FEATURES):
        from src.signals import availability
        injuries = availability.fetch_injury_reports(season)
    snaps = snap_shares(season) if any(f.startswith("snap") for f in FEATURES) else None
    schedules = nflverse.fetch_schedules(season)
    rec, ru, pa = (ngs.fetch_ngs(season, k) for k in ("receiving", "rushing", "passing"))
    stats = ps.fetch_weekly_stats(season)
    stats_prev = ps.fetch_weekly_stats(season - 1)
    prior = pp.season_points_proxy(stats_prev, FIT_SCORING)
    positions = {r["player_id"]: r["position"] for r in stats.select("player_id", "position").unique().to_dicts()}
    global POSITION_PRIOR_MEAN
    prev_positions = {r["player_id"]: r["position"] for r in stats_prev.select("player_id", "position").unique().to_dicts()}
    _sums: dict[str, list[float]] = {}
    for pid, pr in prior.items():
        if pr.get("ppg") is not None and prev_positions.get(pid):
            _sums.setdefault(prev_positions[pid], []).append(float(pr["ppg"]))
    POSITION_PRIOR_MEAN = {pos: sum(v) / len(v) for pos, v in _sums.items()}
    weekly = pp.points_by_week(stats, FIT_SCORING)
    rng = random.Random(seed)
    pairs = []
    for week in weeks:
        rows = {r["player_id"]: r for r in matchup_signals.build_signals_table(
            season, week, pbp, schedules, ngs_receiving=rec, ngs_rushing=ru, ngs_passing=pa)}
        proxy = pp.season_points_proxy(stats, FIT_SCORING, as_of_week=week)
        allowed = pp.points_allowed_by_position(stats, FIT_SCORING, as_of_week=week)
        last3 = pp.trailing_ppg(stats, FIT_SCORING, as_of_week=week)
        epa_allowed = defense_epa_allowed(pbp, season, week)
        snap = snap_features(snaps, week) if snaps is not None else {}
        out_ids = set(injuries.filter((pl.col("week") == week) & (pl.col("report_status") == "Out"))["gsis_id"].drop_nulls().to_list()) \
            if injuries is not None else set()
        recent_ids = set(weekly.filter(pl.col("week").is_in([week - 1, week - 2]))["player_id"].to_list())
        tctx = team_context(rows, proxy, out_ids, recent_ids)
        ecr_by_date, ecr_team_scrape = ecr_for_week(scrapes, schedules, season, week) if scrapes is not None else ({}, {})
        team_this_week = {r["player_id"]: r["team"] for r in stats.filter(pl.col("week") == week).select("player_id", "team").to_dicts()}

        def extra_for(pid: str) -> dict:
            row = rows.get(pid) or {}
            pos = positions.get(pid)
            opp = row.get("opponent")
            rel = None
            if opp and pos and (opp, pos) in allowed and ("*", pos) in allowed and allowed[("*", pos)]["allowed_pg"]:
                rel = allowed[(opp, pos)]["allowed_pg"] / allowed[("*", pos)]["allowed_pg"] - 1.0
            epa_rel = None
            if opp and pos:
                kind = "rush" if pos == "RB" else "pass"
                d = epa_allowed.get((opp, kind)); m = epa_allowed.get(("*", kind))
                if d is not None and m is not None:
                    epa_rel = d - m
            return {"opp_pos_allowed_rel": rel, "ppg_last3": (last3.get(pid) or {}).get("ppg_last"), "opp_epa_allowed_rel": epa_rel,
                    **(snap.get(pid) or {}), **team_features(pid, pos, row, proxy.get(pid), tctx, out_ids),
                    # The team he actually played for this week decides which scrape predates his kickoff.
                    **(ecr_features(pid, team_this_week.get(pid) or row.get("team"), ecr_by_date, ecr_team_scrape) if scrapes is not None else {})}
        actual = {r["player_id"]: r["points"] for r in weekly.filter(pl.col("week") == week).to_dicts()}
        by_pos: dict[str, list[str]] = {}
        for pid, pts in actual.items():
            if pts >= MIN_POINTS_BOTH and (pid in rows or pid in proxy or pid in prior):
                by_pos.setdefault(positions.get(pid, "?"), []).append(pid)
        for pos, pids in by_pos.items():
            if pos not in ps.SKILL_POSITIONS or len(pids) < 2:
                continue
            all_pairs = [(a, b) for i, a in enumerate(pids) for b in pids[i + 1:] if actual[a] != actual[b]]
            rng.shuffle(all_pairs)
            for a, b in all_pairs[:PAIRS_PER_GROUP]:
                ea, eb = extra_for(a), extra_for(b)
                fa = features_for(rows.get(a), proxy.get(a), prior.get(a), ea, positions.get(a))
                fb = features_for(rows.get(b), proxy.get(b), prior.get(b), eb, positions.get(b))
                changed = any((proxy.get(p) or {}).get("team") and (prior.get(p) or {}).get("team")
                              and proxy[p]["team"] != prior[p]["team"] for p in (a, b))
                pairs.append({"season": season, "week": week, "position": pos, "x": [p - q for p, q in zip(fa, fb)],
                              "y": 1 if actual[a] > actual[b] else 0, "gap": abs(actual[a] - actual[b]),
                              "fa": fa, "fb": fb, "team_change": changed,
                              "ecr_covered": bool(ea.get("_ecr_covered") and eb.get("_ecr_covered"))})
    return pairs


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 3000, lr: float = 0.5) -> np.ndarray:
    """No-intercept logistic regression on standardized features (plain
    gradient descent -- numpy only, no sklearn dependency)."""
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Xs = X / sd
    w = np.zeros(X.shape[1])
    n = len(y)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Xs @ w)))
        grad = Xs.T @ (p - y) / n + l2 * w
        w -= lr * grad
    return w / sd  # back to raw units: score = w_raw . f


def accuracy(pairs: list[dict], score) -> dict:
    """score(f) -> float; a pair is right when score(fa) > score(fb) iff a won."""
    total = correct = 0
    by_pos: dict[str, list[int]] = {}
    by_gap: dict[str, list[int]] = {}
    by_week: dict[str, list[int]] = {}
    by_season: dict[str, list[int]] = {}
    for p in pairs:
        sa, sb = score(p["fa"]), score(p["fb"])
        if sa == sb:
            continue  # a tie is not a call either way
        ok = int((sa > sb) == (p["y"] == 1))
        total += 1; correct += ok
        by_pos.setdefault(p["position"], [0, 0]); by_pos[p["position"]][0] += ok; by_pos[p["position"]][1] += 1
        bucket = "<5" if p["gap"] < 5 else "5-10" if p["gap"] < 10 else "10+"
        by_gap.setdefault(bucket, [0, 0]); by_gap[bucket][0] += ok; by_gap[bucket][1] += 1
        wb = "weeks 2-5" if p["week"] <= 5 else "weeks 6-10" if p["week"] <= 10 else "weeks 11-18"
        by_week.setdefault(wb, [0, 0]); by_week[wb][0] += ok; by_week[wb][1] += 1
        # 2026-10-14: pairs where at least one player changed teams since last season (where --team-change-k bites)
        tc = "team changed" if p.get("team_change") else "same team"
        by_season.setdefault(tc, [0, 0]); by_season[tc][0] += ok; by_season[tc][1] += 1
        by_season.setdefault(str(p["season"]), [0, 0]); by_season[str(p["season"])][0] += ok; by_season[str(p["season"])][1] += 1
    return {"accuracy": round(correct / total, 4) if total else None, "scored": total, "undecided": len(pairs) - total,
            "by_position": {k: {"correct": v[0], "scored": v[1], "accuracy": round(v[0] / v[1], 3)} for k, v in sorted(by_pos.items())},
            "by_gap": {k: {"correct": v[0], "scored": v[1], "accuracy": round(v[0] / v[1], 3)} for k, v in by_gap.items()},
            "by_week": {k: {"correct": v[0], "scored": v[1], "accuracy": round(v[0] / v[1], 3)} for k, v in sorted(by_week.items())},
            "by_season_and_team_change": {k: {"correct": v[0], "scored": v[1], "accuracy": round(v[0] / v[1], 3)} for k, v in sorted(by_season.items())}}


# The hand-set weights ranking.py used until 2026-09-21 ("simple, documented, not fitted"), frozen here so the
# baseline stays the baseline after ranking.py adopts the fit.
HAND_WEIGHTS_PRE_FIT = {"epa_trend": 2.0, "red_zone_share": 3.0, "target_share": 2.0, "cpoe": 0.05, "implied_total_passers_only": 0.04}


def hand_weight_score(f: list[float]) -> float:
    """The pre-fit ranking.py score, on the same features (ppg terms absent)."""
    d = dict(zip(FEATURES, f)); w = HAND_WEIGHTS_PRE_FIT
    return (w["epa_trend"] * d["epa_trend"] + w["red_zone_share"] * d["red_zone_share"] + w["target_share"] * d["target_share"]
            + (w["cpoe"] * d["cpoe"] + w["implied_total_passers_only"] * d["implied_total"] if d["cpoe"] else 0.0))


def _columns(pairs: list[dict], built: list[str], use: list[str]) -> list[dict]:
    """The same pairs restricted to the `use` features (a subset of `built`)."""
    idx = [built.index(f) for f in use]
    return [{**p, "fa": [p["fa"][i] for i in idx], "fb": [p["fb"][i] for i in idx], "x": [p["x"][i] for i in idx]} for p in pairs]


def _fit_and_score(train: list[dict], test: list[dict]) -> tuple[np.ndarray, dict]:
    X = np.array([p["x"] for p in train]); y = np.array([p["y"] for p in train], dtype=float)
    w = fit_logistic(np.vstack([X, -X]), np.concatenate([y, 1 - y]))
    return w, accuracy(test, lambda f: float(np.dot(w, f)))


class BoostedTrees:
    """Gradient-boosted regression trees for a binary label (log loss),
    numpy only -- the harness has no scikit-learn and Step 4 is a one-off
    question ("does a nonlinear model beat the linear score?"), not a
    dependency worth adding. Features are quantile-binned once; each tree
    is grown depth-first to `depth` with the usual second-order gain and a
    minimum leaf size; `shrink` is the learning rate."""

    def __init__(self, trees: int = 300, depth: int = 3, shrink: float = 0.05, min_leaf: int = 100, l2: float = 1.0, bins: int = 32):
        self.trees, self.depth, self.shrink, self.min_leaf, self.l2, self.bins = trees, depth, shrink, min_leaf, l2, bins
        self.edges: list[np.ndarray] = []
        self.forest: list = []

    def _bin(self, X: np.ndarray) -> np.ndarray:
        return np.stack([np.searchsorted(e, X[:, j], side="right") for j, e in enumerate(self.edges)], axis=1).astype(np.int32)

    def _grow(self, Xb: np.ndarray, g: np.ndarray, h: np.ndarray, idx: np.ndarray, depth: int):
        G, H = g[idx].sum(), h[idx].sum()
        leaf = float(-G / (H + self.l2))
        if depth == 0 or len(idx) < 2 * self.min_leaf:
            return leaf
        best = (1e-9, None, None)
        parent = G * G / (H + self.l2)
        for j in range(Xb.shape[1]):
            col = Xb[idx, j]
            n = np.bincount(col, minlength=self.bins + 1).cumsum()[:-1]
            gl = np.bincount(col, weights=g[idx], minlength=self.bins + 1).cumsum()[:-1]
            hl = np.bincount(col, weights=h[idx], minlength=self.bins + 1).cumsum()[:-1]
            ok = (n >= self.min_leaf) & (len(idx) - n >= self.min_leaf)
            if not ok.any():
                continue
            gain = np.where(ok, gl * gl / (hl + self.l2) + (G - gl) ** 2 / (H - hl + self.l2) - parent, -np.inf)
            b = int(gain.argmax())
            if gain[b] > best[0]:
                best = (float(gain[b]), j, b)
        if best[1] is None:
            return leaf
        _, j, b = best
        left = Xb[idx, j] <= b
        return (j, b, self._grow(Xb, g, h, idx[left], depth - 1), self._grow(Xb, g, h, idx[~left], depth - 1))

    def _apply(self, tree, Xb: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
        if not isinstance(tree, tuple):
            out[idx] += self.shrink * tree
            return
        j, b, lo, hi = tree
        left = Xb[idx, j] <= b
        self._apply(lo, Xb, idx[left], out)
        self._apply(hi, Xb, idx[~left], out)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BoostedTrees":
        qs = np.linspace(0, 1, self.bins + 1)[1:-1]
        self.edges = [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]
        Xb = self._bin(X)
        raw = np.zeros(len(y))
        everyone = np.arange(len(y))
        for _ in range(self.trees):
            p = 1 / (1 + np.exp(-raw))
            tree = self._grow(Xb, p - y, p * (1 - p), everyone, self.depth)
            self.forest.append(tree)
            self._apply(tree, Xb, everyone, raw)
        return self

    def decision(self, X: np.ndarray) -> np.ndarray:
        Xb = self._bin(X)
        raw = np.zeros(len(X))
        for tree in self.forest:
            self._apply(tree, Xb, np.arange(len(X)), raw)
        return raw


def gbm_accuracy(train: list[dict], test: list[dict]) -> dict:
    """Step 4: boosted trees on the same features and the same pairs. The
    model sees both players' raw features and their difference (a tree can
    then use thresholds and interactions the linear score cannot) and is
    trained on both orderings; a pair is called for a when the two
    orderings' margins, differenced, favor him (so the call is symmetric
    by construction)."""
    def ab(pairs):
        return np.array([p["fa"] for p in pairs]), np.array([p["fb"] for p in pairs]), np.array([p["y"] for p in pairs], dtype=float)
    A, B, y = ab(train)
    model = BoostedTrees().fit(np.vstack([np.hstack([A, B, A - B]), np.hstack([B, A, B - A])]), np.concatenate([y, 1 - y]))
    A, B, _ = ab(test)
    margin = model.decision(np.hstack([A, B, A - B])) - model.decision(np.hstack([B, A, B - A]))
    # Reuse accuracy()'s breakdowns: give each pair a one-number "feature" whose sign is the model's call.
    scored = [{**p, "fa": [float(m)], "fb": [0.0]} for p, m in zip(test, margin)]
    return accuracy(scored, lambda f: f[0])


def sweep(args) -> None:
    """Build the pairs once with every requested candidate, then score the
    base features, base + each candidate alone, base + all of them, and
    (--gbm) boosted trees on the base and on everything. One results file,
    one table: the form every Step 3/4 decision has been made in."""
    import pickle

    global FEATURES
    built = list(BASE_FEATURES) + list(args.extra)
    FEATURES = built
    weeks = range(args.weeks[0], args.weeks[1] + 1)

    def pairs_for(season: int) -> list[dict]:
        cache = Path(args.cache_dir) / f"pairs_{season}_w{args.weeks[0]}-{args.weeks[1]}_blend{BLEND_K}_tc{TEAM_CHANGE_K}_{'-'.join(args.extra)}.pkl" \
            if args.cache_dir else None
        if cache is not None and cache.exists():
            return pickle.loads(cache.read_bytes())
        pairs = build_pairs(season, weeks)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(pickle.dumps(pairs))
        return pairs

    train = [p for s in args.train for p in pairs_for(s)]
    test = [p for s in args.test for p in pairs_for(s)]
    all_test = len(test)
    if args.covered_only:
        train = [p for p in train if p.get("ecr_covered")]
        test = [p for p in test if p.get("ecr_covered")]
    variants: dict[str, list[str]] = {"base": list(BASE_FEATURES)}
    for f in args.extra:
        variants[f"+{f}"] = list(BASE_FEATURES) + [f]
    if len(args.extra) > 1:
        variants["+all"] = built
    results: dict[str, dict] = {}
    for name, use in variants.items():
        w, acc = _fit_and_score(_columns(train, built, use), _columns(test, built, use))
        results[name] = {"features": use, "weights": {f: round(float(v), 4) for f, v in zip(use, w)}, "test": acc}
    if "ecr_inv_sqrt" in built:
        # The consensus on its own, no fit: whoever the experts rank higher at the position. A pair they do not
        # separate (both unranked) is undecided, as everywhere in accuracy().
        i = built.index("ecr_inv_sqrt")
        results["expert consensus alone"] = {"features": ["ecr_inv_sqrt"], "test": accuracy(test, lambda f: f[i])}
        j = built.index("ppg")
        results["points per game alone"] = {"features": ["ppg"], "test": accuracy(test, lambda f: f[j])}
    if args.gbm:
        results["boosted trees, base"] = {"features": list(BASE_FEATURES),
                                          "test": gbm_accuracy(_columns(train, built, BASE_FEATURES), _columns(test, built, BASE_FEATURES))}
        if args.extra:
            results["boosted trees, +all"] = {"features": built, "test": gbm_accuracy(train, test)}
    base_acc = results["base"]["test"]["accuracy"]
    n = results["base"]["test"]["scored"]
    report = {"date": date.today().isoformat(), "train_seasons": args.train, "test_seasons": args.test, "weeks": list(args.weeks),
              "blend_k": BLEND_K, "team_change_k": TEAM_CHANGE_K, "train_pairs": len(train), "test_pairs": len(test),
              "covered_only": bool(args.covered_only), "test_pairs_before_coverage_filter": all_test,
              "standard_error_points": round(100 * (0.25 / n) ** 0.5, 2) if n else None, "variants": results}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{report['date']}_ranking_sweep{('_' + args.tag) if args.tag else ''}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"{'variant':<30}{'held-out':>10}{'delta':>8}   by season")
    for name, r in results.items():
        t = r["test"]
        seasons = {k: v["accuracy"] for k, v in (t.get("by_season_and_team_change") or {}).items() if k.isdigit()}
        print(f"{name:<30}{100 * t['accuracy']:>9.2f}%{100 * (t['accuracy'] - base_acc):>+8.2f}   {seasons}")
    print(f"standard error ~{report['standard_error_points']} points on {n} pairs; wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="fit ranking weights on real history")
    parser.add_argument("--sweep", action="store_true", help="score base, base + each --with candidate, and base + all, from one build of the pairs")
    parser.add_argument("--gbm", action="store_true", help="with --sweep: also score gradient-boosted trees (Step 4)")
    parser.add_argument("--cache-dir", default=None, help="with --sweep: keep each season's built pairs here so a rerun is free")
    parser.add_argument("--tag", default="", help="with --sweep: suffix for the results file name")
    parser.add_argument("--covered-only", action="store_true",
                        help="with --sweep and an ecr_* candidate: keep only pairs where both players have a consensus scrape before kickoff")
    parser.add_argument("--train", type=int, nargs="+", default=[2023])
    parser.add_argument("--test", type=int, nargs="+", default=[2024])
    parser.add_argument("--weeks", type=int, nargs=2, default=[2, 18], help="as-of weeks to use (inclusive)")
    parser.add_argument("--blend", type=float, default=None, help="shrink ppg toward last season with this many pseudo-games (see BLEND_K)")
    parser.add_argument("--with", dest="extra", nargs="*", default=[], choices=CANDIDATE_FEATURES, help="candidate features to add (Step 3)")
    parser.add_argument("--per-position", action="store_true", help="fit one weight vector per position instead of one shared")
    parser.add_argument("--no-prior-zero", action="store_true", help="with --blend: shrink a player with no prior-season line toward 0 (see NO_PRIOR_ZERO)")
    parser.add_argument("--no-prior-position-mean", action="store_true", help="with --blend: shrink a player with no prior-season line toward his position's mean prior ppg")
    parser.add_argument("--team-change-k", type=float, default=None, help="with --blend: pseudo-games for a player whose team changed since last season (see TEAM_CHANGE_K)")
    args = parser.parse_args()
    global BLEND_K, FEATURES, NO_PRIOR_ZERO, NO_PRIOR_POSITION_MEAN, TEAM_CHANGE_K
    BLEND_K = args.blend
    TEAM_CHANGE_K = args.team_change_k
    NO_PRIOR_ZERO = args.no_prior_zero
    NO_PRIOR_POSITION_MEAN = args.no_prior_position_mean
    FEATURES = list(BASE_FEATURES) + list(args.extra)
    weeks = range(args.weeks[0], args.weeks[1] + 1)
    if args.sweep:
        sweep(args)
        return

    train = [p for s in args.train for p in build_pairs(s, weeks)]
    test = [p for s in args.test for p in build_pairs(s, weeks)]
    X = np.array([p["x"] for p in train]); y = np.array([p["y"] for p in train], dtype=float)
    # symmetrize so the no-intercept model sees both orderings
    X = np.vstack([X, -X]); y = np.concatenate([y, 1 - y])
    w = fit_logistic(X, y)
    weights = {f: round(float(v), 4) for f, v in zip(FEATURES, w)}

    if args.per_position:
        # one vector per position; a pair is always same-position, so score() can key off it
        by_pos: dict[str, np.ndarray] = {}
        for pos in sorted({p["position"] for p in train}):
            sub = [p for p in train if p["position"] == pos]
            Xp = np.array([p["x"] for p in sub]); yp = np.array([p["y"] for p in sub], dtype=float)
            by_pos[pos] = fit_logistic(np.vstack([Xp, -Xp]), np.concatenate([yp, 1 - yp]))
        weights = {pos: {f: round(float(v), 4) for f, v in zip(FEATURES, vec)} for pos, vec in by_pos.items()}
        for p in train + test:
            p["_w"] = by_pos.get(p["position"], w)
        # accuracy() scores fa/fb through one function; stash the pair's vector on the features via a closure per pair
        def acc_per_pos(pairs):
            total = correct = 0; by_gap = {}; by_week = {}; by_p = {}
            for p in pairs:
                sa, sb = float(np.dot(p["_w"], p["fa"])), float(np.dot(p["_w"], p["fb"]))
                if sa == sb: continue
                ok = int((sa > sb) == (p["y"] == 1)); total += 1; correct += ok
                by_p.setdefault(p["position"], [0, 0]); by_p[p["position"]][0] += ok; by_p[p["position"]][1] += 1
                g = "<5" if p["gap"] < 5 else "5-10" if p["gap"] < 10 else "10+"; by_gap.setdefault(g, [0, 0]); by_gap[g][0] += ok; by_gap[g][1] += 1
                wb = "weeks 2-5" if p["week"] <= 5 else "weeks 6-10" if p["week"] <= 10 else "weeks 11-18"; by_week.setdefault(wb, [0, 0]); by_week[wb][0] += ok; by_week[wb][1] += 1
            fmt = lambda d: {k: {"correct": v[0], "scored": v[1], "accuracy": round(v[0] / v[1], 3)} for k, v in d.items()}  # noqa: E731
            return {"accuracy": round(correct / total, 4) if total else None, "scored": total, "undecided": len(pairs) - total,
                    "by_position": fmt(by_p), "by_gap": fmt(by_gap), "by_week": fmt(by_week)}
        report = {"date": date.today().isoformat(), "train_seasons": args.train, "test_seasons": args.test, "per_position": True,
                  "weeks": [args.weeks[0], args.weeks[1]], "features": FEATURES, "blend_k": BLEND_K, "train_pairs": len(train), "test_pairs": len(test),
                  "weights": weights, "test": {"fitted_per_position": acc_per_pos(test), "fitted_shared": accuracy(test, lambda f: float(np.dot(w, f)))},
                  "train_fit": {"fitted_per_position": acc_per_pos(train)}}
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out = RESULTS_DIR / f"{report['date']}_ranking_fit_per_position.json"
        out.write_text(json.dumps(report, indent=2)); print(json.dumps({k: v for k, v in report.items() if k != "features"}, indent=2)); print(f"wrote {out}")
        return

    fitted = lambda f: float(np.dot(w, f))  # noqa: E731
    ppg_only = lambda f: f[FEATURES.index("ppg")]  # noqa: E731
    prior_only = lambda f: f[FEATURES.index("ppg_prior")]  # noqa: E731
    report = {
        "date": date.today().isoformat(), "train_seasons": args.train, "test_seasons": args.test,
        "weeks": [args.weeks[0], args.weeks[1]], "features": FEATURES, "fit_scoring": FIT_SCORING,
        "min_points_both": MIN_POINTS_BOTH, "pairs_per_group": PAIRS_PER_GROUP, "blend_k": BLEND_K, "no_prior_zero": NO_PRIOR_ZERO, "no_prior_position_mean": NO_PRIOR_POSITION_MEAN,
        "team_change_k": TEAM_CHANGE_K,
        "train_pairs": len(train), "test_pairs": len(test), "weights": weights,
        "test": {"fitted": accuracy(test, fitted), "hand_weights_pre_fit": accuracy(test, hand_weight_score),
                 "ppg_only": accuracy(test, ppg_only), "prior_season_ppg_only": accuracy(test, prior_only)},
        "train_fit": {"fitted": accuracy(train, fitted)},
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = ('' if BLEND_K is None else f'_blend{BLEND_K:g}') + ('_noprior0' if NO_PRIOR_ZERO else '') + ('_nopriorposmean' if NO_PRIOR_POSITION_MEAN else '') \
        + ('' if TEAM_CHANGE_K is None else f'_teamchange{TEAM_CHANGE_K:g}') + (('_with_' + '_'.join(args.extra)) if args.extra else '')
    out = RESULTS_DIR / f"{report['date']}_ranking_fit{tag}.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "features"}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
