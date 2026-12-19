"""How the planner scores a corner set-up and looks for a better one.

Danger index: for every spot on a 1.5 m grid around the box, how likely the first touch lands there x the chance the
attack gets there first x what winning the ball there is worth (xG in the next 10 s, models.ValueModel). The first-touch
map mixes where corners usually land with where the attackers stand and run (models.TouchMap). The ``taker`` dial lets
deliveries lean toward spots the attack would win; fitted on our corners it is about 0, so it is off by default. The
corner taker himself is left out of the race.

The set-up copies how coaches organise corners:
- a defender within 1.5 m of an attacker at the kick keeps that man; any other man-markers take the most dangerous free
  attackers and stand 1 m goal-side
- a zonal front line of 3 to 5 players across the goal mouth, at A-League depth, sliding along it
- everyone else covers: anywhere around the box outside the six-yard box, never deeper than the attacker nearest him
- the keeper and anyone left up the pitch stay where they are

Three goals, each compared with the team's own set-up at the kick:
1. the danger index
2. the attack's share of the area it reaches first (weighted by the value of each spot)
3. free seconds: every attacker gets his own defender. Within 20 m of goal an attacker can attack a cross, so his
   defender has to be on him; further out the defender only has to arrive before the ball does. A front-line player
   doesn't count as a deep attacker's defender.
A plan scores w_danger x (1) + w_control x (2) + w_free x (3), the first two relative to the real set-up, plus a penalty
for being worse than the real set-up on any goal. Simulated annealing places the front line and the cover players.
CMA-ES is here only to compare searches (main.py --search-check).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from . import models as M
from .corners import GOAL_X
from .data import REV

FITTED = Path(__file__).with_name("fitted.json")   # written by main.py, used by Planner.load
FLAG = np.array([GOAL_X, -M.HALF_W])   # the corner is taken from y < 0
MARK_GAP = 1.0      # m, a man-marker stands this far goal-side of his attacker
MIN_GAP = 1.0       # m, zonal and cover players keep at least this far from everyone else
ZONE_GAP = 2.0      # m, zonal and cover players keep at least this far from each other
TIGHT = 1.5         # m, an attacker with a defender this close counts as tightly marked
# the zonal front line stands where A-League teams put theirs: median 4.4 m off the goal line (validate.zonal_shape),
# three to five players
LINE_DEPTH, LINE_WIDTH, LINE_MIN, LINE_MAX = 4.4, 10.2, 3, 5
SIX_X, SIX_Y = GOAL_X - 5.5, 9.16   # six-yard box: the front line's, not the cover's
PARETO = 5.0        # penalty per unit a plan is worse than the actual set-up on any one goal
NOBODY = 3.0        # s of free time counted for an attacker no defender can be matched to
LOOSE = 3.0         # m, an attacker whose own defender is farther than this counts as left free in our summaries
RUN_IN = 20.0       # m from goal. from here in, an attacker can get to heading range (11 m) before the ball does:
                    # 23% of attackers starting 14-20 m out made it, none from 20-26 m (validate.runs_into_box)


@dataclass
class Dials:
    man_markers: int = 4           # 0 = no man-marking (front line and cover only)
    line_min: int = LINE_MIN        # fewest players on the zonal front line (own_split: the team's own, up to three)
    near_post: float = 0.0          # > 0 expects more near-post first touches, < 0 more far-post
    head_start: float = M.HEAD_START  # s, attackers' advantage from knowing the routine
    main_threat: int | None = None  # player_id the coach wants marked first
    marker_impact: float = 0.0      # s a man-marker costs his attacker in the race: > 0 the marker wins his duel,
                                    # < 0 he is screened, dragged or beaten. Tracking can't measure it; a coach dial.
    reaction: float = M.REACTION
    taker: float | None = None      # how strongly the taker aims where his men would win the ball (None = the planner's, 0)
    w_danger: float = 1.0           # weight of the danger index (relative to the team's own set-up)
    w_control: float = 1.0          # weight of the attack's share of the area it reaches first (relative to the team's)
    w_free: float = 0.25            # weight per second an attacker would have on the ball before a defender arrives
    keep_pairs: bool = True         # a defender tight on an attacker at the kick keeps that man (as far as man_markers allows)
    cover_runs: bool = True         # attackers who can attack a cross need a defender close to them, not just near the ball in time


def split(setup: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # attackers and defenders. the taker (the attacker within 5 m of the flag) is dropped, he can't receive his own corner
    attackers, defenders = setup[setup.side == "att"], setup[setup.side == "def"]
    if len(attackers):
        to_flag = np.hypot(attackers.x.values - FLAG[0], attackers.y.values - FLAG[1])
        if to_flag.min() < 5:
            attackers = attackers.drop(attackers.index[to_flag.argmin()])
    return attackers, defenders


def targets(setup: pd.DataFrame) -> pd.DataFrame:
    # attackers the ball can be aimed at (no keeper, no taker)
    a, _ = split(setup)
    return a[~a.is_gk & (a.x >= M.AREA_X0 - 3)]


def runners(setup: pd.DataFrame) -> pd.DataFrame:
    # attackers close enough to attack the cross themselves
    a, _ = split(setup)
    return a[~a.is_gk & (a.x >= M.AREA_X0) & (np.hypot(a.x - GOAL_X, a.y) <= RUN_IN)]


def own_gaps(setup: pd.DataFrame, plan: "Plan | None" = None) -> pd.Series:
    """How far (m) each runner is from his own defender, at the kick or in a plan.

    every attacker gets one defender of his own. in a plan a man-marker always counts for the man he marks; everyone
    else is paired up so that as little distance beyond 1.5 m is left over as possible. without that, two attackers
    standing together could share one marker and the other man would look free when he isn't."""
    attackers, defenders = split(setup)
    attackers, defenders = attackers[~attackers.is_gk & (attackers.x >= M.AREA_X0)], defenders[~defenders.is_gk]
    if plan is not None:
        defenders = plan.defenders[plan.defenders.role != "keeper"]
    att_xy, def_xy = attackers[["x", "y"]].values.astype(float), defenders[["x", "y"]].values.astype(float)
    dist = np.hypot(att_xy[:, None, 0] - def_xy[None, :, 0], att_xy[:, None, 1] - def_xy[None, :, 1]).reshape(len(att_xy), len(def_xy))
    cost = np.clip(dist - TIGHT, 0, None) + 1e-3 * dist
    if plan is not None:
        for k, pid in enumerate(defenders.marks.values):
            cost[attackers.player_id.values == pid, k] -= 1e3
    rows, cols = linear_sum_assignment(cost)
    gap = pd.Series(np.inf, index=attackers.player_id.values)
    gap.iloc[rows] = dist[rows, cols]
    return gap[gap.index.isin(runners(setup).player_id)]


def own_split(setup: pd.DataFrame) -> Dials:
    """The team's own hybrid at the kick, as dials: how many were tight on a man (within 1.5 m) and how many held the
    zone across the goal mouth with nobody near them (up to three). the planner keeps this split, it doesn't impose one."""
    attackers, defenders = split(setup)
    attackers = attackers[~attackers.is_gk & (attackers.x >= M.AREA_X0)]
    defenders = defenders[~defenders.is_gk & (defenders.x >= M.AREA_X0)]
    if not len(attackers) or not len(defenders):
        return Dials(man_markers=0)
    nearest_attacker = np.hypot(defenders.x.values[:, None] - attackers.x.values[None, :], defenders.y.values[:, None] - attackers.y.values[None, :]).min(1)
    on_line = int(((nearest_attacker > TIGHT) & (defenders.x.values >= 44) & (np.abs(defenders.y.values) <= 12)).sum())
    return Dials(man_markers=int((nearest_attacker <= TIGHT).sum()), line_min=min(LINE_MIN, on_line))


@dataclass
class Plan:
    defenders: pd.DataFrame          # player_id, name, role (keeper/man/zonal/cover/up), x0, y0 (actual), x, y (recommended), marks
    danger_actual: float
    danger_plan: float
    threats: pd.DataFrame            # attackers ranked by threat at the actual set-up
    p_attack: np.ndarray = field(repr=False, default=None)    # P(attack first) on the grid, recommended set-up
    danger_map: np.ndarray = field(repr=False, default=None)  # danger index per cell, recommended set-up
    spread: float = 0.0              # range of scores across annealing restarts
    objective: float = 0.0           # what the annealer minimised: the weighted goals plus the penalties
    goals_actual: dict = field(default_factory=dict)   # danger, control (attack's share of the area), free (s)
    goals_plan: dict = field(default_factory=dict)


class Planner:
    def __init__(self, touch: M.TouchMap, value: M.ValueModel, taker: float = 0.0):
        self.touch, self.value, self.taker = touch, value, taker
        self.v = value.predict(M.GRID[:, 0], M.GRID[:, 1])

    def save(self, path=FITTED) -> None:
        """Write the fitted numbers (value model, first-touch map) to a small JSON file."""
        out = dict(data=REV, value=[round(float(c), 6) for c in self.value.coef], touch=[round(float(t), 4) for t in self.touch.theta],
                   habit=[round(float(p), 7) for p in self.touch.habit.density()])
        Path(path).write_text(json.dumps(out) + "\n")

    @classmethod
    def load(cls, path=FITTED) -> "Planner":
        """A planner with the fitted numbers that main.py saved: no data needed."""
        d = json.loads(Path(path).read_text())
        value, habit = M.ValueModel(), M.DeliveryMap()
        value.coef, habit.grid_p = np.array(d["value"]), np.array(d["habit"])
        touch = M.TouchMap(habit)
        touch.theta = np.array(d["touch"])
        return cls(touch, value)

    # ------------------------------------------------------------ scoring
    def _times(self, pos, vel, dials, is_gk=None, attack=False, marked=None, blockers=None):
        # seconds for each player to reach each grid cell (cells x players)
        t = M.reach_times(np.asarray(pos, float).reshape(-1, 2), np.asarray(vel, float).reshape(-1, 2), reaction=dials.reaction,
                          is_gk=is_gk, blockers=None if blockers is None else np.asarray(blockers, float).reshape(-1, 2))
        if attack:
            t = t - dials.head_start
            if marked is not None:
                t = t + dials.marker_impact * np.asarray(marked, float)[None, :]
        return t

    def _weights(self, *args, **kw):
        # reach times -> weights: a player a quarter of a second quicker mostly wins the cell
        return np.exp(-self._times(*args, **kw) / M.TAU)

    @staticmethod
    def _marked(a: pd.DataFrame, d: pd.DataFrame) -> np.ndarray:
        dd = d[~d.is_gk]
        if not len(dd):
            return np.zeros(len(a), bool)
        dist = np.hypot(a.x.values[:, None] - dd.x.values[None, :], a.y.values[:, None] - dd.y.values[None, :])
        return (dist <= TIGHT).any(1)

    def base(self, dials: Dials, setup: pd.DataFrame) -> np.ndarray:
        # where the first touch goes, from the attackers' positions and runs only
        a = targets(setup)
        return self.touch.density(a[["x", "y"]].values.astype(float), a[["vx", "vy"]].values.astype(float), dials.near_post)

    def beta(self, dials: Dials) -> float:
        return self.taker if dials.taker is None else dials.taker

    def delivery(self, base: np.ndarray, pa: np.ndarray, dials: Dials) -> np.ndarray:
        # same map leaning towards cells the attack would win, if the taker reads the defence (taker dial, off by default)
        q = base * np.exp(self.beta(dials) * (pa - pa.max()))
        return q / q.sum()

    def free_time(self, attackers: pd.DataFrame, def_xy: np.ndarray, dials: Dials) -> np.ndarray:
        """Free seconds per attacker: how long he'd have before his own defender gets to him.

        a deep attacker only matters once the ball arrives, so it's the defender's time to where he's running minus the
        ball's flight time. an attacker inside RUN_IN can attack the cross, so his defender also has to get goal-side of
        him (and a front-line player can't be a deep attacker's defender). one defender each, smallest total."""
        att_xy, att_vel = attackers[["x", "y"]].values.astype(float), attackers[["vx", "vy"]].values.astype(float)
        if not len(att_xy):
            return np.zeros(0)
        going_to = np.clip(att_xy + self.touch.theta[5] * att_vel, [M.AREA_X0, -M.HALF_W], [GOAL_X - 0.5, M.HALF_W])
        seconds_late = dials.reaction + np.hypot(going_to[:, None, 0] - def_xy[None, :, 0], going_to[:, None, 1] - def_xy[None, :, 1]) / M.SPEED \
            - M.flight_time(np.hypot(going_to[:, 0] - FLAG[0], going_to[:, 1] - FLAG[1]))[:, None]
        if dials.cover_runs:
            to_goal = np.hypot(att_xy[:, 0] - GOAL_X, att_xy[:, 1])
            can_attack_cross = to_goal <= RUN_IN
            goal_side = self.mark_spots(att_xy)
            to_get_goal_side = (np.hypot(goal_side[:, None, 0] - def_xy[None, :, 0], goal_side[:, None, 1] - def_xy[None, :, 1]) - MARK_GAP) / M.SPEED
            on_front_line = (def_xy[:, 0] > SIX_X) & (np.abs(def_xy[:, 1]) <= LINE_WIDTH)
            seconds_late = np.where(can_attack_cross[:, None], np.maximum(seconds_late, to_get_goal_side), np.where(on_front_line[None, :], NOBODY, seconds_late))
        seconds_late = np.clip(np.hstack([seconds_late.reshape(len(att_xy), -1), np.full((len(att_xy), len(att_xy)), NOBODY)]), 0, NOBODY)
        rows, cols = linear_sum_assignment(seconds_late)
        free = np.empty(len(att_xy))
        free[rows] = seconds_late[rows, cols]
        return free

    @staticmethod
    def mark_spots(A: np.ndarray) -> np.ndarray:
        # a man-marker stands MARK_GAP goal-side of his man
        to_goal = np.array([GOAL_X, 0.0]) - A
        return A + MARK_GAP * to_goal / np.linalg.norm(to_goal, axis=1, keepdims=True)

    @staticmethod
    def pairs(defenders: pd.DataFrame, attackers: pd.DataFrame) -> dict:
        # who is already tight on whom at the kick (within 1.5 m): {defender row: attacker id}
        if not len(defenders) or not len(attackers):
            return {}
        dist = np.hypot(defenders.x.values[:, None] - attackers.x.values[None, :], defenders.y.values[:, None] - attackers.y.values[None, :])
        rows, cols = linear_sum_assignment(np.where(dist <= TIGHT, dist, 100.0))
        return {int(i): attackers.player_id.values[j] for i, j in zip(rows, cols) if dist[i, j] <= TIGHT}

    def goals(self, setup: pd.DataFrame, dials: Dials = Dials(), marked_ids: set | None = None) -> dict:
        # the three goals for a set-up: danger index, area the attack reaches first (by value), free seconds
        danger, p_attack_first = self.score(setup, dials, marked_ids)
        attackers, defenders = split(setup)
        attackers = attackers[~attackers.is_gk & (attackers.x >= M.AREA_X0)]
        def_xy = defenders[~defenders.is_gk][["x", "y"]].values.astype(float)
        return dict(danger=danger, control=float((p_attack_first * self.v).sum() / self.v.sum()), free=float(self.free_time(attackers, def_xy, dials).sum()))

    def score(self, setup: pd.DataFrame, dials: Dials = Dials(), marked_ids: set | None = None) -> tuple[float, np.ndarray]:
        """Danger index, and the chance the attack gets to each cell first.

        danger = sum over cells of (first touch lands here) x (attack gets here first) x (value of winning it here).
        in a real set-up nobody tells us who marks whom, so anyone with a defender within 1.5 m counts as marked."""
        attackers, defenders = split(setup)
        marked = self._marked(attackers, defenders) if marked_ids is None else attackers.player_id.isin(marked_ids).values
        att_xy, def_xy = attackers[["x", "y"]].values.astype(float), defenders[["x", "y"]].values.astype(float)
        attack_w = self._weights(att_xy, attackers[["vx", "vy"]].values, dials, attack=True, marked=marked, blockers=def_xy)
        defence_w = self._weights(def_xy, defenders[["vx", "vy"]].values, dials, is_gk=defenders.is_gk.values.astype(bool), blockers=att_xy)
        p_attack_first = attack_w.sum(1) / (attack_w.sum(1) + defence_w.sum(1))
        return float((self.delivery(self.base(dials, setup), p_attack_first, dials) * p_attack_first * self.v).sum()), p_attack_first

    def threats(self, setup: pd.DataFrame, dials: Dials = Dials()) -> pd.DataFrame:
        # how much danger each attacker would win with only the keeper against him: who hurts you most if left free
        attackers, defenders = split(setup)
        keeper = defenders[defenders.is_gk]
        att_xy = attackers[["x", "y"]].values.astype(float)
        attack_w = self._weights(att_xy, attackers[["vx", "vy"]].values, dials, attack=True)
        keeper_w = self._weights(keeper[["x", "y"]].values.astype(float), keeper[["vx", "vy"]].values, dials, is_gk=np.ones(len(keeper), bool)).sum(1) if len(keeper) else 0.0
        touches = self.delivery(self.base(dials, setup), attack_w.sum(1) / (attack_w.sum(1) + keeper_w), dials)
        won_if_free = ((touches * self.v)[:, None] * attack_w / (attack_w.sum(1) + keeper_w)[:, None]).sum(0)
        ranked = attackers[["player_id", "name", "x", "y", "vx", "vy"]].assign(threat=won_if_free)
        ranked = ranked[ranked.x >= M.AREA_X0]
        if dials.main_threat is not None:
            ranked.loc[ranked.player_id == dials.main_threat, "threat"] += ranked.threat.max() + 1.0   # the coach's main threat goes first
        return ranked.sort_values("threat", ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------ planning
    def plan(self, setup: pd.DataFrame, dials: Dials = Dials(), iters: int = 3000, restarts: int = 3, seed: int = 0,
             method: str = "anneal") -> Plan:
        """Best of a few independent runs. method="anneal" is the planner; "cmaes" is only there for the comparison.
        ``spread`` on the result is how much the runs disagree on the danger index."""
        runs = [self._plan_once(setup, dials, iters, seed + r, method) for r in range(restarts)]
        best = min(runs, key=lambda r: r.objective)
        best.spread = max(r.danger_plan for r in runs) - best.danger_plan
        return best

    def _plan_once(self, setup: pd.DataFrame, dials: Dials, iters: int, seed: int, method: str = "anneal") -> Plan:
        rng = np.random.default_rng(seed)
        attackers, defence = split(setup)
        keeper = defence[defence.is_gk]
        to_place = defence[~defence.is_gk & (defence.x >= M.AREA_X0)]           # outfield defenders around the box: all re-planned
        left_up = defence[~defence.is_gk & (defence.x < M.AREA_X0)]               # left up the pitch: unchanged
        ranked = self.threats(setup, dials)
        n_to_place = len(to_place)
        n_markers = min(dials.man_markers, n_to_place, len(ranked))
        roles = pd.DataFrame(dict(player_id=to_place.player_id.values, name=to_place.name.values, x0=to_place.x.values, y0=to_place.y.values,
                                  role="cover", x=np.nan, y=np.nan, vx=0.0, vy=0.0, marks=None))
        unassigned = list(range(n_to_place))
        # man-markers first: the most dangerous attackers (tight pairs and the coach's main threat on top), and
        # an exact assignment so the defenders walk as little as possible to get to them
        if n_markers:
            held = self.pairs(to_place, ranked) if dials.keep_pairs else {}
            must_mark = ranked.player_id.isin(held.values()) | (ranked.player_id == dials.main_threat)
            T = ranked.assign(must_mark=must_mark).sort_values(["must_mark", "threat"], ascending=False).head(n_markers)
            mark_at = self.mark_spots(T[["x", "y"]].values.astype(float))
            cost = np.hypot(to_place.x.values[:, None] - mark_at[None, :, 0], to_place.y.values[:, None] - mark_at[None, :, 1])
            for i, pid in held.items():
                cost[i, T.player_id.values == pid] -= 1e3       # he keeps his man
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                roles.loc[i, ["role", "x", "y", "vx", "vy", "marks"]] = ["man", mark_at[j, 0], mark_at[j, 1], T.vx.iloc[j], T.vy.iloc[j], T.player_id.iloc[j]]
                unassigned.remove(i)

        # everyone else (front line and cover) is placed by simulated annealing
        base = self.base(dials, setup)
        beta = self.beta(dials)
        marked_ids = set(roles.marks.dropna())
        fixed = pd.concat([keeper[["x", "y", "vx", "vy"]].assign(is_gk=True),
                           roles.loc[roles.role == "man", ["x", "y", "vx", "vy"]].assign(is_gk=False),
                           left_up[["x", "y", "vx", "vy"]].assign(is_gk=False)])
        att_xy = attackers[["x", "y"]].values.astype(float)
        att_start = att_xy + attackers[["vx", "vy"]].values.astype(float) * dials.reaction
        att_times = self._times(att_xy, attackers[["vx", "vy"]].values, dials, attack=True, marked=attackers.player_id.isin(marked_ids).values,
                         blockers=fixed[["x", "y"]].values.astype(float))   # only assigned jobs count: a zonal or cover
                                                                            # player attacks the ball, not the man
        fixed_w = self._weights(fixed[["x", "y"]].values.astype(float), fixed[["vx", "vy"]].values.astype(float), dials,
                                 is_gk=fixed.is_gk.values.astype(bool), blockers=att_xy).sum(1)
        others = np.vstack([att_xy, fixed[["x", "y"]].values.astype(float)])
        fixed_out = fixed.loc[~fixed.is_gk.values.astype(bool), ["x", "y"]].values.astype(float)
        attackers_in_area = attackers[~attackers.is_gk & (attackers.x >= M.AREA_X0)]
        team_goals = self.goals(setup, dials)                         # the team's own set-up: what a plan must beat
        vsum = self.v.sum()
        att_to_goal = np.hypot(att_xy[:, 0] - GOAL_X, att_xy[:, 1])
        n_free = len(unassigned)
        front_lo, front_hi = np.array([GOAL_X - LINE_DEPTH, -LINE_WIDTH]), np.array([GOAL_X - LINE_DEPTH, LINE_WIDTH])
        cover_lo, cover_hi = np.array([M.AREA_X0, -M.HALF_W]), np.array([GOAL_X - 0.5, M.HALF_W])

        def def_weight(p):
            return self._weights(p, np.zeros(2), dials, blockers=att_xy)[:, 0]

        def blocking(p):                                       # how much a player at p delays each attacker
            return M.block_delay(att_start, p)

        def penalty(spots, on_line):
            pen = 0.0
            for i in range(len(spots)):
                pen += np.clip(MIN_GAP - np.hypot(*(others - spots[i]).T), 0, None).sum()
                if i:
                    pen += np.clip(ZONE_GAP - np.hypot(*(spots[:i] - spots[i]).T), 0, None).sum()
                if not on_line[i]:
                    if spots[i, 0] > SIX_X and abs(spots[i, 1]) < SIX_Y:          # the six-yard box is the front line's
                        pen += min(spots[i, 0] - SIX_X, SIX_Y - abs(spots[i, 1]))
                    if len(att_xy):                                          # never behind the nearest attacker
                        j = np.hypot(*(att_xy - spots[i]).T).argmin()
                        pen += max(np.hypot(spots[i, 0] - GOAL_X, spots[i, 1]) - att_to_goal[j], 0.0)
            return pen

        def attack(blocks):
            return np.exp(-(att_times + sum(blocks)) / M.TAU).sum(1) if blocks else np.exp(-att_times / M.TAU).sum(1)

        def energy(def_w, attack_w, spots, on_line):
            p_attack_first = attack_w / (attack_w + fixed_w + def_w.sum(1))
            touches = base * np.exp(beta * (p_attack_first - p_attack_first.max()))
            danger_ratio = float((touches * p_attack_first * self.v).sum() / touches.sum()) / team_goals["danger"]
            area_ratio = float((p_attack_first * self.v).sum() / vsum) / team_goals["control"]
            free_s = float(self.free_time(attackers_in_area, np.vstack([fixed_out, spots]), dials).sum())
            worse = max(danger_ratio - 1, 0) + max(area_ratio - 1, 0) + dials.w_free * max(free_s - team_goals["free"], 0)
            return dials.w_danger * danger_ratio + dials.w_control * area_ratio + dials.w_free * free_s + PARETO * worse + penalty(spots, on_line)

        # start from the real set-up: the players nearest goal form the front line, the rest start where they stood.
        # starting here (and making small moves) keeps the plans close to something a team would actually do
        x0, y0 = roles.x0.values[unassigned].astype(float), roles.y0.values[unassigned].astype(float)
        spots = np.clip(np.column_stack([x0, y0]), cover_lo, cover_hi) if n_free else np.empty((0, 2))
        on_line = np.zeros(n_free, bool)
        n1 = min(n_free, dials.line_min)
        front = np.argsort(np.hypot(GOAL_X - x0, y0))[:n1]
        on_line[front] = True
        front = front[np.argsort(y0[front])]
        spots[front] = np.column_stack([np.full(n1, GOAL_X - LINE_DEPTH), np.linspace(-7, 7, n1) if n1 != 1 else [0.0]])
        def_w = np.column_stack([def_weight(p) for p in spots]) if n_free else np.zeros((len(M.GRID), 0))
        blocks = [blocking(p) for p in spots]
        attack_w = attack(blocks)
        score_now = energy(def_w, attack_w, spots, on_line)
        best = (score_now, spots.copy(), on_line.copy())
        T0, T1 = 0.05, 1e-4   # temperature, cooling geometrically. the score is about 3 (three goals, each near 1)
        if method == "cmaes" and n_free:
            best = self._search_cmaes(energy, att_xy, att_start, att_times, dials, x0, y0, iters, rng, best)
        for it in range(iters if n_free and method == "anneal" else 0):
            T = T0 * (T1 / T0) ** (it / iters)
            i = rng.integers(n_free)
            step = 3.0 * (1 - it / iters) + 0.3
            switch = n_free > 1 and rng.random() < 0.15
            if switch:                                    # front line <-> cover, keeping three to five in the line
                n_front = on_line.sum() + (-1 if on_line[i] else 1)
                if not (min(n_free, dials.line_min) <= n_front <= LINE_MAX):
                    continue
                on_line[i] = ~on_line[i]
                new_spot = (np.array([GOAL_X - LINE_DEPTH, np.clip(spots[i, 1], -LINE_WIDTH, LINE_WIDTH)]) if on_line[i]
                        else np.array([GOAL_X - 9.0, spots[i, 1]]))
            elif on_line[i]:
                new_spot = np.clip(spots[i] + [0.0, rng.normal(0, step)], front_lo, front_hi)   # slide along the line
            else:
                new_spot = np.clip(spots[i] + rng.normal(0, step, 2), cover_lo, cover_hi)
            c_old, p_old, b_old = def_w[:, i].copy(), spots[i].copy(), blocks[i]
            def_w[:, i], spots[i], blocks[i] = def_weight(new_spot), new_spot, blocking(new_spot)
            attack_w_new = attack(blocks)
            score_new = energy(def_w, attack_w_new, spots, on_line)
            if score_new <= score_now or rng.random() < np.exp(-(score_new - score_now) / T):
                score_now, attack_w = score_new, attack_w_new
                if score_now < best[0]:
                    best = (score_now, spots.copy(), on_line.copy())
            else:
                def_w[:, i], spots[i], blocks[i] = c_old, p_old, b_old
                if switch:
                    on_line[i] = ~on_line[i]
        if n_free:
            # the search only finds spots. hand them out so nobody walks further than needed
            cost = np.hypot(x0[:, None] - best[1][None, :, 0], y0[:, None] - best[1][None, :, 1])
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                roles.loc[unassigned[i], ["role", "x", "y"]] = ["zonal" if best[2][j] else "cover", best[1][j, 0], best[1][j, 1]]

        rec = pd.concat([setup[setup.side == "att"][["player_id", "side", "is_gk", "x", "y", "vx", "vy"]],
                         keeper[["side", "is_gk", "x", "y", "vx", "vy"]],
                         left_up[["side", "is_gk", "x", "y", "vx", "vy"]],
                         roles[["x", "y", "vx", "vy"]].assign(side="def", is_gk=False)], ignore_index=True)
        rec[["x", "y", "vx", "vy"]] = rec[["x", "y", "vx", "vy"]].astype(float)
        e_plan, p_attack_first = self.score(rec, dials, marked_ids=marked_ids)   # same marking rule the annealer optimised
        dmap = self.delivery(base, p_attack_first, dials) * p_attack_first * self.v
        e_act, _ = self.score(setup, dials)
        g1 = self.goals(rec, dials, marked_ids)
        keep = pd.concat([keeper.assign(role="keeper"), left_up.assign(role="up")])[["player_id", "name", "x", "y", "role"]]
        keep = keep.assign(x0=keep.x, y0=keep.y, marks=None)
        cols_out = ["player_id", "name", "role", "x0", "y0", "x", "y", "marks"]
        defenders = pd.concat([roles[cols_out], keep[cols_out]], ignore_index=True)
        return Plan(defenders=defenders, danger_actual=e_act, danger_plan=e_plan, threats=ranked, p_attack=p_attack_first, danger_map=dmap,
                    objective=best[0] if n_free else e_plan, goals_actual=team_goals, goals_plan=g1)


    def mark_everyone(self, setup: pd.DataFrame) -> Plan:
        """The simple answer to free attackers, to compare the planner with: every attacker around the box gets a marker.

        an exact assignment, so the defenders move as little as possible in total. anyone left over stays where he was."""
        attackers, defence = split(setup)
        attackers, dials = attackers[~attackers.is_gk & (attackers.x >= M.AREA_X0)], own_split(setup)
        role = np.where(defence.is_gk, "keeper", np.where(defence.x < M.AREA_X0, "up", "stay"))
        d = pd.DataFrame(dict(player_id=defence.player_id.values, name=defence.name.values, role=role, x0=defence.x.values.astype(float),
                              y0=defence.y.values.astype(float), x=defence.x.values.astype(float), y=defence.y.values.astype(float), marks=None))
        can_mark, mark_at = np.flatnonzero(role == "stay"), self.mark_spots(attackers[["x", "y"]].values.astype(float))
        walk = np.hypot(d.x0.values[can_mark][:, None] - mark_at[None, :, 0], d.y0.values[can_mark][:, None] - mark_at[None, :, 1])
        for i, j in zip(*linear_sum_assignment(walk)):
            d.loc[can_mark[i], ["role", "x", "y", "marks"]] = ["man", mark_at[j, 0], mark_at[j, 1], attackers.player_id.values[j]]
        vel = setup.set_index("player_id")[["vx", "vy"]].astype(float)
        moves_with = [r.marks if r.role == "man" else r.player_id for r in d.itertuples()]      # a marker runs with his man
        v = np.where((d.role == "stay").values[:, None], 0.0, vel.loc[moves_with].values)
        rec = pd.concat([setup[setup.side == "att"][["player_id", "side", "is_gk", "x", "y", "vx", "vy"]],
                         pd.DataFrame(dict(side="def", is_gk=(d.role == "keeper").values, x=d.x.values.astype(float),
                                           y=d.y.values.astype(float), vx=v[:, 0], vy=v[:, 1]))], ignore_index=True)
        before, after = self.goals(setup, dials), self.goals(rec, dials, set(d.marks.dropna()))
        return Plan(defenders=d, danger_actual=before["danger"], danger_plan=after["danger"], threats=self.threats(setup, dials),
                    goals_actual=before, goals_plan=after)

    def _search_cmaes(self, energy, A, A_start, Ta, dials, x0, y0, budget, rng, best):
        """CMA-ES over the same energy as the annealer. Each front-line size from ``line_min`` to LINE_MAX is its own
        continuous search (line players move along the line, the rest anywhere in the cover area), started from the
        annealer's start: the players nearest goal spread along the line, the rest where they stood."""
        z = len(x0)
        order = np.argsort(np.hypot(GOAL_X - x0, y0))
        sizes = list(range(min(z, dials.line_min), min(z, LINE_MAX) + 1))
        lo_c, hi_c = np.array([M.AREA_X0, -M.HALF_W]), np.array([GOAL_X - 0.5, M.HALF_W])
        for n1 in sizes:
            cov = np.sort(order[n1:])
            start = np.concatenate([np.linspace(-7, 7, n1) if n1 != 1 else [0.0],
                                    np.clip(np.column_stack([x0[cov], y0[cov]]), lo_c, hi_c).ravel()])
            on1 = np.arange(z) < n1

            def decode(v, n1=n1):
                yl = np.clip(v[:n1], -LINE_WIDTH, LINE_WIDTH)
                C = np.clip(v[n1:].reshape(-1, 2), lo_c, hi_c)
                P = np.vstack([np.column_stack([np.full(n1, GOAL_X - LINE_DEPTH), yl]), C])
                return P, float(np.abs(v[:n1] - yl).sum() + np.abs(v[n1:].reshape(-1, 2) - C).sum())

            def f(v, on1=on1):
                P, out = decode(v)
                cols = self._weights(P, np.zeros_like(P), dials, blockers=A)
                Sa = np.exp(-(Ta + M.block_delay(A_start, P)) / M.TAU).sum(1)
                return energy(cols, Sa, P, on1) + out

            E, v = cmaes(f, start, 4.0, budget // len(sizes), rng)
            if E < best[0]:
                best = (E, decode(v)[0], on1.copy())
        return best


def cmaes(f, x0: np.ndarray, sigma0: float, budget: int, rng) -> tuple[float, np.ndarray]:
    """Minimise ``f`` with CMA-ES (Hansen 2016, "The CMA Evolution Strategy: A Tutorial", arXiv:1604.00772; positive
    weights only), starting from ``x0`` with step ``sigma0``, for at most ``budget`` evaluations. Settings follow the
    tutorial except two older ones: weights ln(mu + 1/2) - ln(i) with mu = floor(lambda / 2), and
    c_mu = 2 (mu_eff - 2 + 1/mu_eff) / ((n + 2)^2 + mu_eff). Returns the best value seen and its point."""
    n = len(x0)
    lam = 4 + int(3 * np.log(n))
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / (w ** 2).sum()
    cc, cs = (4 + mueff / n) / (n + 4 + 2 * mueff / n), (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0.0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chi = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m, sigma = np.asarray(x0, float).copy(), sigma0
    C, B, D = np.eye(n), np.eye(n), np.ones(n)
    pc, ps = np.zeros(n), np.zeros(n)
    best = (f(m), m.copy())
    evals, gen = 1, 0
    while evals + lam <= budget:
        Y = rng.standard_normal((lam, n)) * D @ B.T                       # samples from N(0, C)
        X = m + sigma * Y
        F = np.array([f(x) for x in X])
        evals, gen = evals + lam, gen + 1
        idx = np.argsort(F)
        if F[idx[0]] < best[0]:
            best = (float(F[idx[0]]), X[idx[0]].copy())
        Ymu = Y[idx[:mu]]
        yw = w @ Ymu
        m = m + sigma * yw
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (B @ ((B.T @ yw) / D))
        hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * gen)) / chi < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * yw
        C = (1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C) + cmu * (Ymu.T * w) @ Ymu
        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chi - 1))
        C = np.triu(C) + np.triu(C, 1).T
        d2, B = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(d2, 1e-20))
        if sigma * D.max() < 1e-3:                                         # steps under a millimetre: done
            break
    return best


def fit_taker(planner: Planner, setups: list[pd.DataFrame], touches: np.ndarray, dials: Dials = Dials()) -> float:
    """Maximum-likelihood ``taker``: how strongly real first touches lean toward cells the attack would win at the kick."""
    from scipy.optimize import minimize_scalar
    rows = []
    for s, xy in zip(setups, touches):
        b, pa = planner.base(dials, s), planner.score(s, dials)[1]
        rows.append((np.log(b + 1e-12), pa, int(M.TouchMap._cells([xy])[0])))

    def nll(beta):
        out = 0.0
        for lb, pa, i in rows:
            lp = lb + beta * pa
            out -= lp[i] - lp.max() - np.log(np.exp(lp - lp.max()).sum())
        return out
    return float(minimize_scalar(nll, bounds=(-5, 10), method="bounded").x)
