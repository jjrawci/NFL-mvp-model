"""
publish.py
----------
Builds docs/odds.json: the current-season MVP odds shown on the published page.

Designed to run anywhere, including a GitHub Action, with NO local dataset. It
needs only the trained model in the repo plus two public nflverse downloads:
  - weekly player stats for the current season
  - the game schedule (for team records)
Every model feature is relative to the current season's pool, so no history is
needed. The ingest runs in memory and never touches data/raw/.

The file is only rewritten when the odds or the week of data actually change,
so a scheduled job does not create empty commits.

Usage:
  python run.py publish                 # current season
  python run.py publish --season 2026
"""

import io
import sys
import json
import hashlib
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).parent.parent
OUT_PATH = ROOT / "docs" / "odds.json"
TOP_N = 12
SEASON_WEEKS = 18          # regular-season weeks (17 games + bye)


def current_season(today: dt.date = None) -> int:
    """NFL seasons are named for the year they start; Jan-Jul belong to last year's."""
    today = today or dt.date.today()
    return today.year if today.month >= 8 else today.year - 1


def download_weekly(season: int):
    """Regular-season weekly player stats from nflverse, or None if not published yet."""
    import pyarrow.parquet as pq
    import ingest_local as il
    url = il.NFLVERSE_WEEKLY_URL.format(season=season)
    resp = requests.get(url, headers={"User-Agent": "research python-requests"}, timeout=120)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    df = pq.read_table(io.BytesIO(resp.content)).to_pandas()
    return df[df["season_type"] == "REG"].copy()


def build_pool(raw: pd.DataFrame, season: int):
    """
    Turn the raw nflverse weekly rows into the same season pool the training
    pipeline produces (season totals + team record), mirroring run._season_pool.
    Returns (pool, weekly_for_season).
    """
    import ingest_local as il
    from features import has_production

    il.INGEST_END = max(il.INGEST_END, season)     # build_weekly filters on this
    raw = raw.copy()
    raw["data_source"] = "nflverse_weekly_player_stats"
    if "game_won" not in raw.columns:
        raw["game_won"] = np.nan

    weekly = il.build_weekly(raw)
    totals = il.aggregate_season(weekly)
    pool = totals[totals["season"] == season].rename(columns={"games_played": "games"})

    teams = il._nflverse_team_records(season, season)
    if teams.empty:
        raise RuntimeError("Could not load team records from nflverse; refusing to "
                           "publish odds without them.")
    pool = pool.merge(teams[["team", "wins", "win_pct"]], on="team", how="left")
    pool = pool[has_production(pool)].copy()
    return pool, weekly[weekly["season"] == season]


def _num(x, nd=0):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return round(float(x), nd) if nd else int(round(float(x)))


def build_payload(season: int):
    """Return the odds payload dict, or None if the season has no data yet."""
    from predict import add_derived_features, predict_from_df, load_model

    raw = download_weekly(season)
    if raw is None or raw.empty:
        print(f"No nflverse weekly data for {season} yet.")
        return None

    pool, weekly = build_pool(raw, season)
    through_week = int(weekly["week"].max())
    df = add_derived_features(pool, use_weekly=True, weekly=weekly)
    res = predict_from_df(df).head(TOP_N)

    _, meta = load_model()
    cv = meta.get("cv_ensemble", {})

    players = []
    for rank, (_, r) in enumerate(res.iterrows(), start=1):
        players.append({
            "rank": rank,
            "name": r["player"],
            "team": r.get("team"),
            "position": r.get("position"),
            "prob": round(float(r["mvp_prob"]), 4),
            "games": _num(r.get("games")),
            "team_wins": _num(r.get("wins")),
            "team_win_pct": _num(r.get("win_pct"), 3),
            "pass_yds": _num(r.get("pass_yds")),
            "pass_td": _num(r.get("pass_td")),
            "pass_int": _num(r.get("pass_int")),
            "rush_yds": _num(r.get("rush_yds")),
            "rush_td": _num(r.get("rush_td")),
            "rec": _num(r.get("rec")),
            "rec_yds": _num(r.get("rec_yds")),
            "rec_td": _num(r.get("rec_td")),
        })

    return {
        "season": season,
        "through_week": through_week,
        "season_weeks": SEASON_WEEKS,
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": {
            "type": meta.get("model_type"),
            "trained_through": meta.get("end_season"),
            "cv_top1": cv.get("top_1_acc"),
            "cv_top3": cv.get("top_3_acc"),
            "cv_mrr": cv.get("mrr"),
            "seasons_tested": 27,
        },
        "players": players,
    }


def _fingerprint(p: dict) -> str:
    core = {"season": p["season"], "week": p["through_week"],
            "players": [(x["name"], x["prob"]) for x in p["players"]]}
    return hashlib.sha1(json.dumps(core, sort_keys=True).encode()).hexdigest()


def publish(season: int = None, out_path: Path = OUT_PATH) -> bool:
    """Write the odds file if anything changed. Returns True if it was written."""
    season = season or current_season()
    payload = build_payload(season)
    if payload is None:
        return False

    if out_path.exists():
        try:
            old = json.loads(out_path.read_text())
            if _fingerprint(old) == _fingerprint(payload):
                print(f"No change: {season} week {payload['through_week']} odds are identical.")
                return False
        except (ValueError, KeyError):
            pass

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    top = payload["players"][0]
    print(f"Wrote {out_path} ({season}, through week {payload['through_week']}); "
          f"favourite {top['name']} {top['prob']:.1%}")
    return True


if __name__ == "__main__":
    publish()
