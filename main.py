"""Rebuilds every number and figure in the README.

    python main.py                  # all 88 corners (streams the 20 matches from SkillCorner's GitHub)
    python main.py --quick          # every 8th corner, just to check it runs
    python main.py --cache c.pkl    # keep the extracted tables between runs
    python main.py --search-check   # also plan every corner with CMA-ES, for the comparison with annealing

One corner on its own: python -m cornerplan --match 2007448 --corner 1
"""
from __future__ import annotations

import os

# corners are planned in parallel, one process each, so numpy shouldn't start its own threads too
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import pickle
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from cornerplan import corners, data, models as M, validate, viz  # noqa: E402
from cornerplan.planner import FITTED, LOOSE, Planner, fit_taker, own_gaps, own_split, split, targets  # noqa: E402

EXAMPLE = (2007448, 13836)   # the corner in the GIF (match id, kick frame): Perth Glory v Brisbane, ended in a shot

# the same planner without the two coaching rules. this is what plain optimising does: it happily pulls a marker
# off his man if the numbers improve, which is how the rules came about
NO_RULES = dict(keep_pairs=False, cover_runs=False)

# the simple answer to free attackers: give every one of them a marker. is the planner any better than that?
MARK_EVERYONE = "mark everyone"


def read_matches(cache: str | None = None):
    """Everything the rest needs from the 20 matches, as one dict of tables."""
    if cache and os.path.exists(cache):
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    tables = {k: [] for k in ("corners", "players", "ball", "touches", "at_touch", "high", "shots")}
    possessions = {}
    for match_id in data.match_ids():
        corner_list, players, ball = corners.extract_match(match_id)
        touches = corners.first_touches(corner_list, ball)
        events = data.load_events(match_id)
        # players at the first touch need the tracking file again, so it's done here while it's downloaded
        for k, v in dict(corners=corner_list, players=players, ball=ball, touches=touches,
                         at_touch=corners.at_touch(match_id, corner_list, touches),
                         shots=M.shots_table(events).assign(match_id=match_id)).items():
            tables[k].append(v)
        tables["high"] += validate.high_balls(match_id)
        possessions[match_id] = M.possessions(events)
        print(f"  match {match_id}: {len(corner_list)} corners", flush=True)
    tables = {k: v if k == "high" else pd.concat(v, ignore_index=True) for k, v in tables.items()} | dict(poss=possessions)
    if cache:
        with open(cache, "wb") as fh:
            pickle.dump(tables, fh)
    return tables


def corners_with_first_touch(tables: dict) -> list[tuple]:
    # (attacker positions, attacker velocities, where the first touch was) for every corner we found a touch for
    out = []
    for touch in tables["touches"].itertuples():
        attackers = targets(tables["players"][tables["players"].corner_id == touch.corner_id])
        out.append((attackers[["x", "y"]].values.astype(float), attackers[["vx", "vy"]].values.astype(float),
                    np.array([touch.touch_x, touch.touch_y])))
    return out


def fit_models(tables: dict) -> tuple[Planner, pd.DataFrame]:
    """Shot model -> value of winning the ball -> first-touch map -> planner. Also returns the possessions table."""
    shot_model = M.ShotModel().fit(tables["shots"].x, tables["shots"].y, tables["shots"].goal)
    receptions = pd.concat([M.receptions_table(pp, shot_model).assign(match_id=match_id)
                            for match_id, pp in tables["poss"].items()], ignore_index=True)
    value_model = M.ValueModel().fit(receptions.x, receptions.y, receptions.xg10)
    habit = M.DeliveryMap(2.5).fit(tables["touches"][["touch_x", "touch_y"]].values)
    touch_map = M.TouchMap(habit).fit(corners_with_first_touch(tables))
    return Planner(touch_map, value_model), receptions


def plan_corner(job: tuple) -> dict:
    """Plan one corner with the team's own split of markers and zonal players, and compare it with what they did."""
    planner, corner_id, setup, rules, landing = job
    plan = planner.mark_everyone(setup) if rules == MARK_EVERYONE else planner.plan(setup, replace(own_split(setup), **rules))
    outside = validate.outside_check(setup, plan.defenders, landing, seed=zlib.crc32(corner_id.encode()))
    d, before, after = plan.defenders, plan.goals_actual, plan.goals_plan
    moving = d[d.role.isin(["man", "zonal", "cover"])]
    moved = np.hypot(moving.x - moving.x0, moving.y - moving.y0)
    gaps_team, gaps_plan = own_gaps(setup), own_gaps(setup, plan)
    attackers, defenders = split(setup)
    # the men who were tightly marked at the kick: the plan must not let any of them go
    held = planner.pairs(defenders[~defenders.is_gk], attackers[attackers.player_id.isin(gaps_team.index)]).values()
    return dict(corner_id=corner_id, danger0=before["danger"], danger1=after["danger"],
                control0=before["control"], control1=after["control"], free0=before["free"], free1=after["free"],
                runners=len(gaps_team), loose0=int((gaps_team > LOOSE).sum()), loose1=int((gaps_plan > LOOSE).sum()),
                held=len(held), let_go=int((gaps_plan[list(held)] > LOOSE).sum()), moved=list(moved),
                longest=float(moved.max()), man=int((d.role == "man").sum()), zonal=int((d.role == "zonal").sum()),
                cover=int((d.role == "cover").sum()), outside=outside, objective=plan.objective)


def plan_corner_with_cmaes(job: tuple) -> float:
    # same corner, same goals, same number of tries, only the search is different
    planner, setup = job
    return planner.plan(setup, own_split(setup), method="cmaes").objective


def summarise(rows: list[dict]) -> dict:
    pc = pd.DataFrame(rows).drop(columns=["outside", "objective"])   # one row per corner
    danger_cut = 1 - pc.danger1 / pc.danger0
    # "no worse" allows a hair of numerical slack on each goal
    no_worse = (pc.danger1 <= pc.danger0 * 1.0001) & (pc.control1 <= pc.control0 * 1.0001) & (pc.free1 <= pc.free0 + 1e-3)
    median_iqr = lambda s: [round(float(v), 3) for v in np.percentile(s, [50, 25, 75])]
    return dict(corners=len(pc), runners=int(pc.runners.sum()), loose_team=int(pc.loose0.sum()), loose_plan=int(pc.loose1.sum()),
                corners_with_loose_team=float((pc.loose0 > 0).mean()), corners_with_loose_plan=float((pc.loose1 > 0).mean()),
                tightly_marked=int(pc.held.sum()), let_go=int(pc.let_go.sum()), corners_with_let_go=float((pc.let_go > 0).mean()),
                danger_cut=median_iqr(danger_cut), control_team=median_iqr(pc.control0), control_plan=median_iqr(pc.control1),
                free_team=median_iqr(pc.free0), free_plan=median_iqr(pc.free1), no_worse=float(no_worse.mean()),
                worst_danger=float((pc.danger1 / pc.danger0 - 1).max()),
                worst_control=float((pc.control1 / pc.control0 - 1).max()), worst_free=float((pc.free1 - pc.free0).max()),
                move=median_iqr(np.concatenate(pc.moved.values)), longest_move=median_iqr(pc.longest),
                split=[float(pc[c].median()) for c in ("man", "zonal", "cover")])


def readme_table(with_rules: dict, no_rules: dict, everyone: dict) -> str:
    """Table 1 of the README."""
    n_of = lambda n, k: f"{n} of {k} (1 in {k / n:.0f})" if n else f"0 of {k}"
    pct = lambda v: f"{v:.0%}"
    shaw = lambda r, zone: f"{r['outside_check'][zone]['plan_change']:+.1%}".replace("-", "−")
    w, b, e = with_rules, no_rules, everyone
    return "\n".join([
        f"| Over {w['corners']} corners | Real set-up | Optimiser alone | A marker for everyone | Planner |", "|---|---|---|---|---|",
        f"| Attackers left free* | {n_of(w['loose_team'], w['runners'])} | {n_of(b['loose_plan'], b['runners'])} | {n_of(e['loose_plan'], e['runners'])} | **{n_of(w['loose_plan'], w['runners'])}** |",
        f"| Corners where a marked man is let go | – | {pct(b['corners_with_let_go'])} | {pct(e['corners_with_let_go'])} | **{pct(w['corners_with_let_go'])}** |",
        f"| Danger index (median) | 100% | {pct(1 - b['danger_cut'][0])} | {pct(1 - e['danger_cut'][0])} | **{pct(1 - w['danger_cut'][0])}** |",
        f"| Attack's control of the box† | – | {shaw(b, 'penalty_box')} | {shaw(e, 'penalty_box')} | **{shaw(w, 'penalty_box')}** |",
        f"| Attack's control of the six-yard box† | – | {shaw(b, 'six_yard_box')} | {shaw(e, 'six_yard_box')} | **{shaw(w, 'six_yard_box')}** |", "",
        f"*Of the attackers within 20 m of goal: no outfield defender of his own within {LOOSE:.0f} m. "
        "†Laurie Shaw's pitch control, change against the real set-up.", ""])


def setup_measures_at_kick(planner: Planner, tables: dict) -> pd.DataFrame:
    # our measures for the real set-ups, to see whether any of them tells us which corners end in a shot
    rows = []
    for c in tables["corners"][tables["corners"].usable].itertuples():
        setup = tables["players"][tables["players"].corner_id == c.corner_id]
        g = planner.goals(setup)
        rows.append(dict(corner_id=c.corner_id, match_id=c.match_id, shot=c.shot, danger=g["danger"], control=g["control"],
                         free=g["free"], left_free=int((own_gaps(setup) > LOOSE).sum())))
    return pd.DataFrame(rows)


def run_checks(planner: Planner, receptions: pd.DataFrame, tables: dict, quick: bool = False) -> dict:
    """The checks quoted in the README. Everything held out by match where something is fitted."""
    corner_list, players, touches, at_touch = tables["corners"], tables["players"], tables["touches"], tables["at_touch"]
    usable, out = corner_list[corner_list.usable], {}

    with_touch = corners_with_first_touch(tables)
    habit_ll, setup_ll = validate.touch_map_lomo(with_touch, touches.match_id.tolist())
    out["touch_map"] = dict(gain_over_uniform=validate.delivery_lomo(touches), habit=habit_ll, with_attackers=setup_ll,
                            fitted={k: np.round(v, 2).tolist() for k, v in planner.touch.describe().items()})
    print(f"  first-touch map, held out by match: {out['touch_map']['gain_over_uniform']:+.2f} nats per corner over a "
          f"uniform spread; following the attackers {setup_ll:.2f} against {habit_ll:.2f} for the league habit alone")

    # does the taker aim at the spots his team would win? if it doesn't help held out, the dial stays at 0
    usable_touches = touches[touches.corner_id.isin(usable.corner_id)]
    setups = [players[players.corner_id == c] for c in usable_touches.corner_id]
    out["taker"] = dict(strength=fit_taker(planner, setups, usable_touches[["touch_x", "touch_y"]].values))
    print(f"  does the taker aim where his men would win it? fitted strength {out['taker']['strength']:.2f} (0 = not at all)")
    if not quick:
        refit = lambda tr: Planner(M.TouchMap(M.DeliveryMap(2.5).fit(np.array([c[2] for c in tr]))).fit(tr), planner.value)
        held_out = validate.taker_lomo(refit, setups, [c for c, k in zip(with_touch, touches.corner_id.isin(usable_touches.corner_id)) if k],
                                       usable_touches.match_id.tolist())
        out["taker"] |= dict(gain=held_out["gain"], se=held_out["se"])
        print(f"    held out by match it adds {held_out['gain']:+.3f} (standard error {held_out['se']:.3f}) nats per corner: "
              f"switched off in the planner")

    flights = validate.flight_medians(touches)
    out["flight_medians"] = {str(i): [int(r["size"]), round(float(r["median"]), 2)] for i, r in flights.iterrows()}
    print(f"  ball flight, median s to the first touch by distance from the flag: {out['flight_medians']}")

    deviance, rank_corr = validate.value_lomo(receptions)
    dist = np.hypot(corners.GOAL_X - receptions.x, receptions.y)
    by_dist = pd.DataFrame(dict(d=pd.cut(dist, [0, 6, 9, 12, 16, 20, 25, 35]), obs=receptions.xg10,
                                fit=planner.value.predict(receptions.x, receptions.y)))
    by_dist = by_dist.groupby("d", observed=True).agg(n=("obs", "size"), observed=("obs", "mean"), model=("fit", "mean"))
    out["value"] = dict(possessions=len(receptions), deviance=deviance, rank_corr=rank_corr,
                        by_distance={str(i): [int(r.n), round(r.observed, 3), round(r.model, 3)] for i, r in by_dist.iterrows()})
    print(f"  value model ({len(receptions)} possessions): xG in the 10 s after winning the ball, observed vs model, by distance (m):")
    print(by_dist.round(3).to_string())

    out["shot_model_auc"] = validate.shot_model_lomo(tables["shots"])
    print(f"  shot model ({len(tables['shots'])} shots, {int(tables['shots'].goal.sum())} goals), held out by match: "
          f"AUC {out['shot_model_auc']:.2f}")

    # is the race any good? open-play high balls first (lots of them), then the first touch of our corners
    race = out["race_open_play"] = validate.race_check(tables["high"])
    print(f"  race on {race['n']} open-play high balls: AUC {race['auc_race']:.2f} (nearest player {race['auc_nearest']:.2f})")
    race = out["race_corners"] = validate.first_touch_race(corner_list, players, touches, at_touch)
    print(f"  race on the first touch of {race['n']} corners: AUC {race['auc_race']:.2f} (nearest player {race['auc_nearest']:.2f}); "
          f"log-likelihood by attackers' head start (s): { {k: round(v, 3) for k, v in race['head_start_loglik'].items()} }")

    # where does the 20 m line come from: who actually gets into heading range before the first touch
    runs = validate.runs_into_box(corner_list, players, touches, at_touch)
    out["runs_into_box"] = {f"{k[0]}-{k[1]} m": v for k, v in runs.items()}
    print("  attackers within 11 m of goal at the first touch, by where they started: "
          + ", ".join(f"{k} {v['share']:.0%} (n={v['n']})" for k, v in out["runs_into_box"].items()))

    shape = validate.zonal_shape(corner_list, players)
    out["real_setups"] = dict(line=shape["n_line"], line_depth=shape["depth"], tight_markers=shape["n_tight"],
                              settled=float(usable.def_settled.mean()))
    print(f"  real set-ups: median {shape['n_line']:.0f} on the front line, {shape['depth']:.1f} m from the goal line, "
          f"{shape['n_tight']:.0f} tight markers in the box; {usable.def_settled.mean():.0%} of the defenders in the box "
          f"move slower than 2 m/s at the kick")

    shots = validate.shot_check(setup_measures_at_kick(planner, tables), cols=("danger", "control", "free", "left_free"),
                                signs=(1, 1, 1, 1))
    out["shots_auc"] = {r.measure: [round(r.auc, 3), round(r.lo, 3), round(r.hi, 3)] for r in shots.itertuples()}
    for r in shots.itertuples():
        print(f"  {r.measure} at the kick -> corner ends in a shot: AUC {r.auc:.2f} (95% CI {r.lo:.2f}-{r.hi:.2f})")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--cache")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--search-check", action="store_true", help="also search every corner with CMA-ES (adds about 15 min)")
    args = parser.parse_args()
    start = time.time()
    fig_dir, res_dir = (os.path.join(HERE, p) for p in (("out", "out") if args.quick else ("figures", "results")))
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    print("Reading the 20 matches ...", flush=True)
    tables = read_matches(args.cache)
    corner_list, players, touches = tables["corners"], tables["players"], tables["touches"]
    usable = corner_list[corner_list.usable]
    print(f"Corners found {len(corner_list)}; usable {len(usable)}, of which {int(usable.shot.sum())} ended in a shot; "
          f"first touch in the box {(touches.zone == 'box').sum()}, at the edge or beyond {(touches.zone == 'edge').sum()}, "
          f"short {(touches.zone == 'short').sum()}")
    results = dict(data=data.REV, corners=len(corner_list), usable=len(usable), shots_from_usable=int(usable.shot.sum()),
                   first_touch=touches.zone.value_counts().to_dict())
    planner, receptions = fit_models(tables)
    if not args.quick:
        planner.save()
        planner = Planner.load(FITTED)   # plan with the saved numbers so the one-corner demo gives the same plans

    print("\nChecks", flush=True)
    results["checks"] = run_checks(planner, receptions, tables, args.quick)

    corner_ids = usable.corner_id.tolist()[:: 8 if args.quick else 1]
    print(f"\nPlanning {len(corner_ids)} corners, each with the team's own man-markers and front line ...", flush=True)
    # for the outside check: where the first touches of all the *other* corners landed
    cells = M.TouchMap._cells(touches[["touch_x", "touch_y"]].values)
    landing = {c: np.bincount(cells[(touches.corner_id != c).values], minlength=len(M.GRID)) for c in corner_ids}
    for name, rules in (("planner", {}), ("optimiser_alone", NO_RULES), ("mark_everyone", MARK_EVERYONE)):
        with ProcessPoolExecutor(args.workers) as ex:
            rows = list(ex.map(plan_corner, [(planner, c, players[players.corner_id == c], rules, landing[c]) for c in corner_ids]))
        results[name] = summarise(rows)
        results[name]["outside_check"] = outside = validate.outside_summary([r["outside"] for r in rows], [r["corner_id"] for r in rows])
        s = results[name]
        print(f"  {name}: attackers left free {s['loose_team']} -> {s['loose_plan']} of {s['runners']}; a marked man let go in "
              f"{s['corners_with_let_go']:.0%} of corners; attack first to {s['control_team'][0]:.0%} -> {s['control_plan'][0]:.0%} "
              f"of the area; danger cut {s['danger_cut'][0]:.0%} (IQR {s['danger_cut'][1]:.0%} to {s['danger_cut'][2]:.0%}); "
              f"free seconds {s['free_team'][0]:.1f} -> {s['free_plan'][0]:.1f}; no worse on any goal {s['no_worse']:.0%}; "
              f"typical move {s['move'][0]:.1f} m, longest move in a corner {s['longest_move'][0]:.1f} m", flush=True)
        for zone, z in outside.items():
            print(f"    Shaw's pitch control, {zone.replace('_', ' ')}: attack's control {z['plan_change']:+.1%} "
                  f"(95% CI {z['plan_ci'][0]:+.1%} to {z['plan_ci'][1]:+.1%}); random moves of the same lengths "
                  f"{z['placebo_change']:+.1%}; plan beats them in {z['beats_placebo']:.0%} of corners", flush=True)
        if name == "planner":
            annealing_scores = np.array([r["objective"] for r in rows])

    if args.search_check:
        print("\nSearch check: the same goals searched with CMA-ES instead of simulated annealing ...", flush=True)
        with ProcessPoolExecutor(args.workers) as ex:
            cmaes_scores = np.array(list(ex.map(plan_corner_with_cmaes, [(planner, players[players.corner_id == c]) for c in corner_ids])))
        gap = cmaes_scores - annealing_scores   # lower is better, so > 0 means annealing found the better plan
        search = dict(corners=len(gap), annealing_better=int((gap > 1e-4).sum()), tie=int((np.abs(gap) <= 1e-4).sum()),
                      cmaes_better=int((gap < -1e-4).sum()), median_gap=round(float(np.median(gap)), 4))
        with open(os.path.join(res_dir, "search_check.json"), "w") as fh:
            json.dump(search, fh, indent=1)
        print(f"  annealing finds the better plan in {search['annealing_better']} of {len(gap)} corners, CMA-ES in "
              f"{search['cmaes_better']}, tie {search['tie']}", flush=True)

    with open(os.path.join(res_dir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1, default=float)
    with open(os.path.join(res_dir, "table.md"), "w") as fh:
        fh.write(readme_table(results["planner"], results["optimiser_alone"], results["mark_everyone"]))
    print("\n" + readme_table(results["planner"], results["optimiser_alone"], results["mark_everyone"]))

    example = corner_list[(corner_list.match_id == EXAMPLE[0]) & (corner_list.kick_frame == EXAMPLE[1])].iloc[0]
    setup = players[players.corner_id == example.corner_id]
    viz.corner_animation(setup, planner.plan(setup, own_split(setup)), os.path.join(fig_dir, "corner.gif"), planner.mark_everyone(setup))
    print(f"Done in {(time.time() - start) / 60:.0f} min: {os.path.relpath(fig_dir)}/corner.gif, "
          f"{os.path.relpath(res_dir)}/results.json, table.md")


if __name__ == "__main__":
    main()
