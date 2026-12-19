"""The checks quoted in the README, each on the 20 provided matches only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import data, models as M
from .corners import GOAL_X
from .planner import FLAG, split


def delivery_lomo(touches: pd.DataFrame, bandwidth: float = 2.5) -> float:
    # held out by match: how much better the first-touch map does than a flat spread (nats per corner)
    xy = ["touch_x", "touch_y"]
    ll = [M.DeliveryMap(bandwidth).fit(touches[touches.match_id != m][xy].values).loglik(t[xy].values) * len(t)
          for m, t in touches.groupby("match_id")]
    return float(np.sum(ll) / len(touches) - np.log(1 / len(M.GRID)))


def touch_map_lomo(touch_corners: list[tuple], match_ids: list, bandwidth: float = 2.5) -> tuple[float, float]:
    # held out by match: the league-habit map against the map that also follows the attackers
    mids = np.asarray(match_ids)
    habit, setup = [], []
    for m in np.unique(mids):
        tr = [c for c, k in zip(touch_corners, mids) if k != m]
        te = [c for c, k in zip(touch_corners, mids) if k == m]
        h = M.DeliveryMap(bandwidth).fit(np.array([c[2] for c in tr]))
        tm = M.TouchMap(h).fit(tr)
        hp = h.density()
        habit += [np.log(hp[i]) for i in M.TouchMap._cells([c[2] for c in te])]
        setup += [tm.loglik([c]) for c in te]
    return float(np.mean(habit)), float(np.mean(setup))


def taker_lomo(planner_for, setups: list[pd.DataFrame], touch_corners: list[tuple], match_ids: list) -> dict:
    # held out by match: does leaning deliveries towards cells the attack would win help? (it didn't, so it's off)
    from .planner import Dials, fit_taker
    mids = np.asarray(match_ids)
    plain, tilted, betas = [], [], []
    for m in np.unique(mids):
        tr, te = np.where(mids != m)[0], np.where(mids == m)[0]
        pl = planner_for([touch_corners[i] for i in tr])
        beta = fit_taker(pl, [setups[i] for i in tr], np.array([touch_corners[i][2] for i in tr]))
        betas.append(beta)
        for i in te:
            b, pa = pl.base(Dials(), setups[i]), pl.score(setups[i], Dials(taker=0.0))[1]
            c = int(M.TouchMap._cells([touch_corners[i][2]])[0])
            plain.append(np.log(b[c]))
            lp = np.log(b + 1e-12) + beta * pa
            tilted.append(lp[c] - lp.max() - np.log(np.exp(lp - lp.max()).sum()))
    d = np.array(tilted) - np.array(plain)
    return dict(plain=float(np.mean(plain)), tilted=float(np.mean(tilted)), gain=float(d.mean()), se=float(d.std() / np.sqrt(len(d))),
                beta_folds=np.percentile(betas, [10, 50, 90]))


def first_touch_race(corners: pd.DataFrame, players: pd.DataFrame, touches: pd.DataFrame, at_touch: pd.DataFrame,
                     near: float = 2.0, heads=(0.0, 0.1, 0.2, 0.3, 0.5)) -> dict:
    # does the race, run from the kick, pick the team that touches the corner first? (closest player within `near` m)
    from .planner import split
    rows = []
    for r in touches.itertuples():
        S = players[players.corner_id == r.corner_id]
        q = at_touch[at_touch.corner_id == r.corner_id].merge(S[["player_id", "side"]], on="player_id")
        dist = np.hypot(q.x - r.touch_x, q.y - r.touch_y)
        if not len(q) or dist.min() > near:
            continue
        a, d = split(S)
        spot = np.array([[r.touch_x, r.touch_y]])
        A, D = a[["x", "y"]].values.astype(float), d[["x", "y"]].values.astype(float)
        ta = M.reach_times(A, a[["vx", "vy"]].values.astype(float), grid=spot, blockers=D)[0]
        td = M.reach_times(D, d[["vx", "vy"]].values.astype(float), grid=spot, is_gk=d.is_gk.values.astype(bool), blockers=A)[0]
        rows.append((q.side[dist.idxmin()] == "att", ta, td, np.hypot(*(A - spot).T).min() < np.hypot(*(D - spot).T).min()))
    y = np.array([r[0] for r in rows], float)

    def p_att(h):
        out = [np.exp(-(ta - h) / M.TAU).sum() / (np.exp(-(ta - h) / M.TAU).sum() + np.exp(-td / M.TAU).sum()) for _, ta, td, _ in rows]
        return np.clip(out, 1e-4, 1 - 1e-4)
    ll = {h: float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))) for h in heads for p in [p_att(h)]}
    return dict(n=len(rows), attack=float(y.mean()), auc_race=float(roc_auc_score(y, p_att(0.0))),
                auc_nearest=float(roc_auc_score(y, [float(r[3]) for r in rows])), head_start_loglik=ll)


def flight_medians(touches: pd.DataFrame, bins=(0, 10, 20, 25, 30, 35, 45)) -> pd.DataFrame:
    # median time from the kick to the first touch, by distance from the flag (the planner's flight times)
    g = touches.groupby(pd.cut(touches.flight, list(bins)), observed=True).touch_t
    return g.agg(["size", "median"])


def runs_into_box(corners: pd.DataFrame, players: pd.DataFrame, touches: pd.DataFrame, at_touch: pd.DataFrame,
                  bands=((14, 20), (20, 26)), reach: float = 11.0) -> dict:
    # share of attackers in each starting band who got within `reach` m of goal by the first touch: the 20 m line
    from .planner import split
    ids = set(corners[corners.usable].corner_id) & set(touches[touches.zone == "box"].corner_id)
    rows = []
    for c in ids:
        a, _ = split(players[players.corner_id == c])
        m = a[~a.is_gk].merge(at_touch[at_touch.corner_id == c], on=["corner_id", "player_id"], suffixes=("", "1"))
        rows += list(zip(np.hypot(m.x - 52.5, m.y), np.hypot(m.x1 - 52.5, m.y1)))
    g0, g1 = np.array(rows).T
    return {b: dict(n=int(k.sum()), share=float((g1[k] <= reach).mean())) for b in bands for k in [(g0 > b[0]) & (g0 <= b[1])]}


def value_lomo(recs: pd.DataFrame) -> tuple[float, float]:
    # held out by match: deviance the value model explains, and its rank correlation with the real 10 s xG
    from scipy.stats import spearmanr
    pred, const = np.empty(len(recs)), np.empty(len(recs))
    for m in recs.match_id.unique():
        tr, te = (recs.match_id != m).values, (recs.match_id == m).values
        pred[te] = M.ValueModel().fit(recs.x[tr], recs.y[tr], recs.xg10[tr]).predict(recs.x[te], recs.y[te])
        const[te] = recs.xg10[tr].mean()
    v = recs.xg10.values
    dev = lambda mu: 2 * np.sum(np.where(v > 0, v * np.log(np.where(v > 0, v, 1) / mu), 0) - (v - mu))
    return float(1 - dev(pred) / dev(const)), float(spearmanr(pred, v).statistic)


def shot_model_lomo(shots: pd.DataFrame) -> float:
    """Leave-one-match-out AUC of the shot model."""
    p = np.empty(len(shots))
    for m in shots.match_id.unique():
        tr, te = shots.match_id != m, shots.match_id == m
        p[te.values] = M.ShotModel().fit(shots.x[tr], shots.y[tr], shots.goal[tr]).predict(shots.x[te], shots.y[te])
    return float(roc_auc_score(shots.goal, p))


def high_balls(mid: int) -> list[dict]:
    # open-play high balls: where each one comes back down (through 2.6 m after its peak) and who gets it next
    ev, meta = data.load_events(mid), data.load_meta(mid)
    team = {q["id"]: q["team_id"] for q in meta["players"]}
    pp = ev[ev.event_type == "player_possession"].sort_values("frame_start").reset_index(drop=True)
    cand = []
    for i in range(len(pp) - 1):
        r, n = pp.iloc[i], pp.iloc[i + 1]
        if r.end_type != "pass" or r.high_pass is not True and r.high_pass != True or r.pass_outcome not in ("successful", "unsuccessful"):
            continue
        if n.frame_start - r.frame_end > 50 or n.start_type not in ("pass_reception", "pass_interception", "recovery"):
            continue
        cand.append((int(r.frame_end), int(n.frame_start), r.team_id, team.get(n.player_id) == r.team_id))
    need = set()
    for f0, f1, _, _ in cand:
        need |= set(range(f0 - 5, f1 + 3))
    fr = data.load_tracking(mid, need)
    out = []
    for f0, f1, tm, won in cand:
        if f0 not in fr or f0 - 5 not in fr:
            continue
        peaked, spot = False, None
        for f in range(f0 + 1, f1 + 3):
            q = (fr.get(f) or {}).get("ball_data") or {}
            if q.get("x") is None or q.get("z") is None:
                continue
            if q["z"] > 2.6:
                peaked = True
            elif peaked and q.get("is_detected"):
                spot = np.array([[q["x"], q["y"]]])
                break
        if spot is None:
            continue
        prev = {q["player_id"]: q for q in fr[f0 - 5]["player_data"]}
        ps = fr[f0]["player_data"]
        pos = np.array([[q["x"], q["y"]] for q in ps])
        vel = np.array([[(q["x"] - prev[q["player_id"]]["x"]) / .5, (q["y"] - prev[q["player_id"]]["y"]) / .5] if q["player_id"] in prev else [0, 0] for q in ps])
        side = np.array([team.get(q["player_id"]) == tm for q in ps])
        out.append(dict(match_id=mid, pos=pos, vel=vel, side=side, spot=spot, won=won))
    return out


def _race_times(b: dict) -> np.ndarray:
    """Every player's reach time to the landing spot, each team blocked by the other."""
    sd, t = b["side"], np.empty(len(b["side"]))
    t[sd] = M.reach_times(b["pos"][sd], b["vel"][sd], grid=b["spot"], blockers=b["pos"][~sd])[0]
    t[~sd] = M.reach_times(b["pos"][~sd], b["vel"][~sd], grid=b["spot"], blockers=b["pos"][sd])[0]
    return t


def race_check(balls: list[dict]) -> dict:
    # AUC of the race (standard constants) and of 'nearest player' for who wins a high ball
    y = np.array([b["won"] for b in balls])
    pr, near = [], []
    for b in balls:
        t = _race_times(b)
        w = np.exp(-(t - t.min()) / M.TAU)
        pr.append(w[b["side"]].sum() / w.sum())
        near.append(float(b["side"][np.argmin(np.hypot(*(b["pos"] - b["spot"]).T))]))
    return dict(n=len(balls), kept=float(y.mean()), auc_race=float(roc_auc_score(y, pr)), auc_nearest=float(roc_auc_score(y, near)))


def shot_check(scores: pd.DataFrame, cols=("danger", "unmarked", "six_yard_defenders"), signs=(1, 1, -1), n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    # AUC of each set-up measure for 'this corner ends in a shot', with a bootstrap over whole matches
    rng = np.random.default_rng(seed)
    ms = scores.match_id.unique()
    rows = []
    for c, sgn in zip(cols, signs):
        bs = []
        for _ in range(n_boot):
            s = pd.concat([scores[scores.match_id == m] for m in rng.choice(ms, len(ms))])
            if s.shot.nunique() == 2:
                bs.append(roc_auc_score(s.shot, sgn * s[c]))
        rows.append(dict(measure=c, auc=roc_auc_score(scores.shot, sgn * scores[c]), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
    return pd.DataFrame(rows)


def marking_effect(balls: list[dict], deltas=(-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4),
                   heads=(0.0, 0.3, 0.6, 1.0), radius: float = 1.5) -> dict:
    # does a tight marker change who wins a high ball? fits a delay for marked players (only a dial in the planner)
    y = np.array([b["won"] for b in balls], float)

    def probs(delta, head):
        out = []
        for b in balls:
            t = _race_times(b) - head * b["side"]
            dd = np.hypot(b["pos"][:, None, 0] - b["pos"][None, :, 0], b["pos"][:, None, 1] - b["pos"][None, :, 1])
            tight = ((dd <= radius) & (b["side"][:, None] != b["side"][None, :])).any(1)
            t = t + delta * tight
            w = np.exp(-(t - t.min()) / M.TAU)
            out.append(w[b["side"]].sum() / w.sum())
        return np.clip(np.array(out), 1e-6, 1 - 1e-6)

    ll = {(d, h): float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))) for d in deltas for h in heads for p in [probs(d, h)]}
    best = max(ll, key=ll.get)
    prof = {d: max(ll[(d, h)] for h in heads) for d in deltas}
    return dict(best_delta=best[0], best_head=best[1], profile=prof)


def zonal_shape(corners: pd.DataFrame, players: pd.DataFrame, tight: float = 1.5) -> dict:
    # what real set-ups look like at the kick: how many hold the line across the goal mouth, how deep, how many tight markers
    n_line, n_tight, depth = [], [], []
    for c in corners[corners.usable].corner_id:
        S = players[players.corner_id == c]
        A = S[(S.side == "att") & ~S.is_gk][["x", "y"]].values
        D = S[(S.side == "def") & ~S.is_gk]
        near = np.hypot(D.x.values[:, None] - A[:, 0], D.y.values[:, None] - A[:, 1]).min(1) if len(A) else np.full(len(D), np.inf)
        line = (near > tight) & (D.x.values >= 44) & (np.abs(D.y.values) <= 12)
        n_line.append(line.sum()); n_tight.append(((near <= tight) & (D.x.values >= 36)).sum())
        depth += list(52.5 - D.x.values[line])
    return dict(n_line=float(np.median(n_line)), n_line_iqr=np.percentile(n_line, [25, 75]), n_tight=float(np.median(n_tight)),
                depth=float(np.median(depth)), depth_iqr=np.percentile(depth, [25, 75]))


# ------------------------------------------------------------ outside check
# Laurie Shaw's pitch control (Spearman et al. 2017 as coded in LaurieOnTracking, with its default numbers). Nothing in
# it is fitted on our data and the planner never uses it, so it can mark the planner's work.
SHAW = dict(reaction=0.7, speed=5.0, sigma=0.45, lam=4.3, keeper=3.0, ball=15.0, dt=0.04)
_G = M.GRID
ZONES = {"first_touch_spots": None,                                                         # where real first touches landed
         "six_yard_box": (_G[:, 0] >= GOAL_X - 5.5) & (np.abs(_G[:, 1]) <= 9.16),
         "six_yard_line_to_penalty_spot": (_G[:, 0] >= GOAL_X - 11) & (_G[:, 0] < GOAL_X - 5.5) & (np.abs(_G[:, 1]) <= 9.16),
         "penalty_box": (_G[:, 0] >= GOAL_X - 16.5) & (np.abs(_G[:, 1]) <= 20.16)}


def shaw_control(A, VA, D, VD, gk) -> np.ndarray:
    """The attack's share of control of each grid cell for a ball played from the corner flag."""
    s = SHAW
    tb = np.hypot(*(_G - FLAG).T) / s["ball"]
    tt = lambda p, v: s["reaction"] + np.hypot(_G[:, None, 0] - (p + s["reaction"] * v)[None, :, 0],
                                               _G[:, None, 1] - (p + s["reaction"] * v)[None, :, 1]) / s["speed"]
    t = np.hstack([tt(A, VA), tt(D, VD)])
    lam = np.r_[np.full(len(A), s["lam"]), np.where(gk, s["lam"] * s["keeper"], s["lam"])]
    p = np.zeros_like(t)
    for k in range(250):
        rest = 1 - p.sum(1)
        if rest.max() < 0.01:
            break
        p += np.clip(rest, 0, None)[:, None] / (1 + np.exp(-np.pi / np.sqrt(3) / s["sigma"] * ((tb + k * s["dt"])[:, None] - t))) * lam[None, :] * s["dt"]
    return p[:, :len(A)].sum(1) / p.sum(1)


def _zones(pc: np.ndarray, landing: np.ndarray) -> dict:
    return {k: float((landing * pc).sum() / landing.sum()) if m is None else float(pc[m].mean()) for k, m in ZONES.items()}


def control_map(setup: pd.DataFrame, plan=None) -> np.ndarray:
    # the attack's share of every grid cell in Shaw's model, at the kick or with the plan (who moves: see outside_check)
    attackers, defenders = split(setup)
    att_xy, att_vel = attackers[["x", "y"]].values.astype(float), attackers[["vx", "vy"]].values.astype(float)
    if plan is None:
        def_xy, def_vel = defenders[["x", "y"]].values.astype(float), defenders[["vx", "vy"]].values.astype(float)
        keeper = defenders.is_gk.values.astype(bool)
        on_a_man = np.hypot(def_xy[:, None, 0] - att_xy[None, :, 0], def_xy[:, None, 1] - att_xy[None, :, 1]).min(1) <= 1.5
        def_vel = np.where((on_a_man | keeper)[:, None], def_vel, 0.0)
    else:
        d, vel = plan.defenders, setup.set_index("player_id")[["vx", "vy"]].astype(float)
        def_xy, keeper, def_vel = d[["x", "y"]].values.astype(float), (d.role == "keeper").values, np.zeros((len(d), 2))
        for i, r in enumerate(d.itertuples()):
            if r.role in ("man", "keeper", "up"):
                def_vel[i] = vel.loc[r.marks if r.role == "man" else r.player_id]
    return shaw_control(att_xy, att_vel, def_xy, def_vel, keeper)


def outside_check(setup: pd.DataFrame, defenders: pd.DataFrame, landing: np.ndarray, n_placebo: int = 20, seed: int = 0) -> dict:
    """Shaw's pitch control (nothing of ours in it) for the team's set-up, the plan, and random moves as long as the plan's.

    the team is shown standing still like the plans, except defenders on a man, who move with him. `landing` is where
    the other corners' first touches really landed."""
    a, d = split(setup)
    A, VA = a[["x", "y"]].values.astype(float), a[["vx", "vy"]].values.astype(float)
    Df, VD, gk = d[["x", "y"]].values.astype(float), d[["vx", "vy"]].values.astype(float), d.is_gk.values.astype(bool)
    near = np.hypot(Df[:, None, 0] - A[None, :, 0], Df[:, None, 1] - A[None, :, 1]).min(1) <= 1.5 if len(A) else np.zeros(len(Df), bool)
    team = _zones(shaw_control(A, VA, Df, np.where((near | gk)[:, None], VD, 0.0), gk), landing)
    v = setup.set_index("player_id")[["vx", "vy"]].astype(float)

    def run(q):
        V = np.zeros((len(q), 2))
        for i, r in enumerate(q.itertuples()):
            if r.role == "man":
                V[i] = v.loc[r.marks]
            elif r.role in ("keeper", "up"):
                V[i] = v.loc[r.player_id]
        return _zones(shaw_control(A, VA, q[["x", "y"]].values.astype(float), V, (q.role == "keeper").values), landing)

    plan = run(defenders)
    rng = np.random.default_rng(seed)
    mv = defenders.role.isin(["man", "zonal", "cover"]).values
    L = np.hypot(defenders.x - defenders.x0, defenders.y - defenders.y0).values
    pb = []
    for _ in range(n_placebo):
        ang = rng.uniform(0, 2 * np.pi, len(defenders))
        q = defenders.copy()
        q.loc[mv, "x"] = np.clip(defenders.x0[mv] + L[mv] * np.cos(ang[mv]), M.AREA_X0, GOAL_X - 0.5)
        q.loc[mv, "y"] = defenders.y0[mv] + L[mv] * np.sin(ang[mv])
        q["role"] = np.where(mv, "cover", defenders.role)
        pb.append(run(q))
    return dict(team=team, plan=plan, placebo={k: float(np.mean([p[k] for p in pb])) for k in ZONES})


def outside_summary(rows: list[dict], corner_ids: list[str], n_boot: int = 1000, seed: int = 0) -> dict:
    # per zone: change against the team, 95% interval resampling whole matches, how often the plan beats its placebo
    mids = np.array([c.split("_")[0] for c in corner_ids])
    rng = np.random.default_rng(seed)
    um = np.unique(mids)
    boots = [np.concatenate([np.flatnonzero(mids == m) for m in rng.choice(um, len(um))]) for _ in range(n_boot)]
    out = {}
    for k in ZONES:
        t, p, b = (np.array([r[s][k] for r in rows]) for s in ("team", "plan", "placebo"))
        ch = lambda x, i: x[i].mean() / t[i].mean() - 1
        allc = np.arange(len(t))
        out[k] = dict(team=float(t.mean()), plan_change=float(ch(p, allc)),
                      plan_ci=[float(np.percentile([ch(p, i) for i in boots], q)) for q in (2.5, 97.5)],
                      placebo_change=float(ch(b, allc)), beats_placebo=float((p < b).mean()))
    return out
