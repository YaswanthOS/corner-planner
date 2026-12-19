"""The building blocks, all fitted on the 20 matches we were given.

1. where the first touch of a corner goes (DeliveryMap, TouchMap)
2. what winning the ball at a spot is worth: xG in the next 10 s (ShotModel -> ValueModel)
3. the race: who gets to a spot first, from position and speed at the kick, going round anyone in the way
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .corners import BOX_X, BOX_Y, GOAL_X

POST_Y = 3.66
# the area around the box on a 1.5 m grid (cell centres): from the goal line to 27.5 m out, touchline to touchline
CELL, AREA_X0, HALF_W = 1.5, 25.0, 34.0
_NX, _NY = int((GOAL_X - AREA_X0) / CELL) + 1, int(2 * HALF_W / CELL)
GX, GY = np.meshgrid(GOAL_X - CELL / 2 - CELL * np.arange(_NX)[::-1], (np.arange(_NY) - (_NY - 1) / 2) * CELL, indexing="ij")
GRID = np.column_stack([GX.ravel(), GY.ravel()])


# ---------------------------------------------------------------- 1. where deliveries go
class DeliveryMap:
    # where corners usually land: first touches smoothed over the grid (the 'league habit')

    def __init__(self, bandwidth: float = 2.5):
        self.h = bandwidth
        self.points = np.empty((0, 2))
        self.grid_p = None                            # set when the map is loaded from its saved grid

    def fit(self, xy: np.ndarray) -> "DeliveryMap":
        self.points = np.asarray(xy, float)
        return self

    def density(self, near_post: float = 0.0) -> np.ndarray:
        # near_post > 0 leans towards the near post (corners come from y < 0), < 0 towards the far post
        if self.grid_p is not None:
            p = self.grid_p.copy()
        else:
            d2 = ((GRID[:, None, :] - self.points[None, :, :]) ** 2).sum(-1)
            p = np.exp(-d2 / (2 * self.h ** 2)).sum(1) + 1e-9
        p *= np.exp(near_post * (-GRID[:, 1] / BOX_Y))
        return p / p.sum()

    def loglik(self, xy: np.ndarray) -> float:
        # mean log-probability of held-out touches
        p = self.density()
        idx = np.argmin(((GRID[None, :, :] - np.asarray(xy)[:, None, :]) ** 2).sum(-1), axis=1)
        return float(np.mean(np.log(p[idx])))


class TouchMap:
    """Where the first touch goes, given where the attackers stand at the kick.

    part league habit, part the attackers: a blob around where each attacker is heading (where he stands, a drift
    towards goal, and his run), and attackers in busy zones are more likely to be picked. six numbers, fitted by
    maximum likelihood on our corners. on held-out matches it only ties with the habit map, so don't oversell it."""

    START = np.array([0.0, np.log(4.0), 2.0, 0.0, 0.5, 0.3])

    def __init__(self, habit: DeliveryMap):
        self.habit = habit
        self.theta = self.START.copy()

    def _density(self, theta, base, att_xy, att_vel) -> np.ndarray:
        habit_share = 1 / (1 + np.exp(-theta[0]))
        spread, drift, busy_power, run_lead = np.exp(theta[1]), theta[2:4], theta[4], theta[5]
        if not len(att_xy):
            return base
        aim = att_xy + drift + run_lead * att_vel
        aim_cell = np.argmin(((GRID[:, None, :] - aim[None, :, :]) ** 2).sum(-1), axis=0)
        log_pick = busy_power * np.log(base[aim_cell] * len(GRID) + 1e-6)
        pick = np.exp(log_pick - log_pick.max())
        blob = np.exp(-((GRID[:, None, :] - aim[None, :, :]) ** 2).sum(-1) / (2 * spread * spread))
        blob /= blob.sum(0, keepdims=True)
        return habit_share * base + (1 - habit_share) * blob @ (pick / pick.sum())

    def density(self, A, V, near_post: float = 0.0) -> np.ndarray:
        # probability of each grid cell for attackers at A moving with V
        p = self._density(self.theta, self.habit.density(), np.asarray(A, float).reshape(-1, 2), np.asarray(V, float).reshape(-1, 2))
        p = p * np.exp(near_post * (-GRID[:, 1] / BOX_Y))
        return p / p.sum()

    @staticmethod
    def _cells(xy) -> np.ndarray:
        return np.argmin(((GRID[None, :, :] - np.asarray(xy, float)[:, None, :]) ** 2).sum(-1), axis=1)

    def fit(self, corners: list[tuple]) -> "TouchMap":
        # corners: (attacker positions, velocities, first-touch spot) per corner. fit the habit map first
        from scipy.optimize import minimize
        base = self.habit.density()
        idx = self._cells([c[2] for c in corners])
        nll = lambda th: -sum(np.log(self._density(th, base, c[0], c[1])[i] + 1e-12) for c, i in zip(corners, idx))
        self.theta = minimize(nll, self.START, method="Nelder-Mead", options=dict(maxiter=600, xatol=1e-3, fatol=1e-3)).x
        return self

    def loglik(self, corners: list[tuple]) -> float:
        base = self.habit.density()
        return float(np.mean([np.log(self._density(self.theta, base, c[0], c[1])[i]) for c, i in zip(corners, self._cells([c[2] for c in corners]))]))

    def describe(self) -> dict:
        t = self.theta
        return dict(habit_weight=1 / (1 + np.exp(-t[0])), kernel_sd=np.exp(t[1]), drift=tuple(t[2:4]), busy_zone_power=t[4], run_lead=t[5])


# how long the ball takes from the flag, from our own corners (median by distance): about 2 s to the middle of the
# box (30-35 m), nearly 3 s beyond the far post
FLIGHT_D = np.array([5.0, 15.0, 22.5, 27.5, 32.5, 40.0])
FLIGHT_T = np.array([0.85, 1.10, 1.20, 1.50, 1.90, 2.65])


FLIGHT_SLOPE = 0.085   # s per m, least-squares fit over all first touches; used beyond the last bin


def flight_time(dist_from_flag) -> np.ndarray:
    d = np.asarray(dist_from_flag, float)
    return np.interp(d, FLIGHT_D, FLIGHT_T) + FLIGHT_SLOPE * np.clip(d - FLIGHT_D[-1], 0, None)


# ---------------------------------------------------------------- 2. how dangerous a spot is
def goal_features(x, y) -> np.ndarray:
    x, y = np.asarray(x, float), np.asarray(y, float)
    dist = np.hypot(GOAL_X - x, y)
    a1, a2 = np.arctan2(POST_Y - y, GOAL_X - x), np.arctan2(-POST_Y - y, GOAL_X - x)
    angle = np.abs(a1 - a2)   # how much of the goal mouth you can see, radians
    return np.column_stack([np.ones_like(dist), dist, angle])


class ShotModel:
    # chance a shot from (x, y) is a goal: logistic regression on distance and angle

    def fit(self, x, y, goal, ridge: float = 0.1) -> "ShotModel":
        # small ridge on the slopes: we only have a few hundred shots
        X, g = goal_features(x, y), np.asarray(goal, float)
        R = ridge * np.diag([0.0] + [1.0] * (X.shape[1] - 1)) + 1e-6 * np.eye(X.shape[1])
        b = np.zeros(X.shape[1])
        b[0] = np.log((g.mean() + 1e-3) / (1 - g.mean() + 1e-3))
        for _ in range(50):
            p = 1 / (1 + np.exp(-X @ b))
            H = X.T @ (X * (p * (1 - p))[:, None]) + R
            b += np.linalg.solve(H, X.T @ (g - p) - R @ b)
        self.coef = b
        return self

    def predict(self, x, y) -> np.ndarray:
        return 1 / (1 + np.exp(-goal_features(x, y) @ self.coef))


def value_features(x, y) -> np.ndarray:
    f = goal_features(x, y)
    return np.column_stack([f, np.log1p(f[:, 1])])


class ValueModel:
    """What winning the ball at (x, y) is worth: the xG the team goes on to create in the next 10 s.

    poisson regression on distance, log distance and angle, fitted on every possession in the attacking half. same
    idea as expected threat (xT), but estimated straight from these matches instead of borrowed."""

    def fit(self, x, y, xg10, ridge: float = 0.1) -> "ValueModel":
        X, v = value_features(x, y), np.asarray(xg10, float)
        R = ridge * np.diag([0.0] + [1.0] * (X.shape[1] - 1)) + 1e-6 * np.eye(X.shape[1])
        b = np.zeros(X.shape[1])
        b[0] = np.log(v.mean() + 1e-6)
        for _ in range(100):
            mu = np.exp(np.clip(X @ b, -30, 5))
            H = X.T @ (X * mu[:, None]) + R
            step = np.linalg.solve(H, X.T @ (v - mu) - R @ b)
            b += step
            if np.abs(step).max() < 1e-8:
                break
        self.coef = b
        return self

    def predict(self, x, y) -> np.ndarray:
        return np.exp(np.clip(value_features(x, y) @ self.coef, -30, 5))


def receptions_table(events: pd.DataFrame, shots: ShotModel, horizon: float = 10.0, x_min: float = 0.0) -> pd.DataFrame:
    # every possession starting at x >= x_min, and the xG of that team's shots in the next `horizon` seconds
    poss = events[events.event_type == "player_possession"].sort_values("frame_start") if "event_type" in events else events
    shot_rows = poss[poss.end_type == "shot"]
    shot_xg, shot_frame, shot_team = shots.predict(shot_rows.x_end.values, shot_rows.y_end.values), shot_rows.frame_end.values, shot_rows.team_id.values
    starts = poss[poss.x_start >= x_min]
    start_frame, team = starts.frame_start.values, starts.team_id.values
    xg = np.array([shot_xg[(shot_team == t) & (shot_frame >= f) & (shot_frame <= f + horizon * 10)].sum() for f, t in zip(start_frame, team)])
    return pd.DataFrame(dict(x=starts.x_start.values, y=starts.y_start.values, xg10=xg))


POSSESSION_COLS = ["frame_start", "frame_end", "team_id", "x_start", "y_start", "x_end", "y_end", "end_type"]


def possessions(events: pd.DataFrame) -> pd.DataFrame:
    # just the possession rows and columns the value model needs
    return events.loc[events.event_type == "player_possession", POSSESSION_COLS].sort_values("frame_start").reset_index(drop=True)


def shots_table(events: pd.DataFrame) -> pd.DataFrame:
    shot_rows = events[(events.event_type == "player_possession") & (events.end_type == "shot")]
    return pd.DataFrame(dict(x=shot_rows.x_end.values, y=shot_rows.y_end.values, goal=shot_rows.lead_to_goal.fillna(False).astype(bool).values,
                             header=shot_rows.is_header.fillna(False).astype(bool).values))


# ---------------------------------------------------------------- 3. who gets there first
# standard pitch-control numbers (from LaurieOnTracking), not fitted. checked on 589 open-play high balls: they pick the
# team that wins the ball slightly better than "nearest player" (AUC 0.68 vs 0.65). at corners, only as well as it.
REACTION = 0.7   # s
SPEED = 5.0      # m/s
TAU = 0.25       # s: arriving 0.25 s later than a rival leaves you exp(-1), about 37%, of his chance
HEAD_START = 0.0   # s, attackers know the routine. our corners' first touches fit 0 best, so it's a coach dial
GK_REACH = 1.0   # m, the keeper can use his hands inside the six-yard box
# blocking (assumed, not fitted): nobody runs through an opponent. if your straight line passes within BLOCK_R of one,
# you go round him: half a circle instead of its diameter, (pi - 2) * BLOCK_R, about 0.23 s flat out, less if you
# only clip him. someone standing on the spot itself is competing for the ball, not in your way.
BLOCK_R = 1.0    # m
BLOCK_DELAY = (np.pi - 2) * BLOCK_R / SPEED


def block_delay(starts: np.ndarray, blockers: np.ndarray, grid: np.ndarray = GRID, r: float = BLOCK_R,
                delay: float = BLOCK_DELAY) -> np.ndarray:
    # extra seconds (cells x players) for opponents standing on each player's straight path
    from_xy, opp_xy = np.asarray(starts, float).reshape(-1, 2), np.asarray(blockers, float).reshape(-1, 2)
    if not len(from_xy) or not len(opp_xy):
        return np.zeros((len(grid), len(from_xy)))
    path = grid[None, :, :] - from_xy[:, None, :]
    path_len2 = (path ** 2).sum(-1) + 1e-9
    to_opp = opp_xy[None, :, :] - from_xy[:, None, :]
    along = np.einsum("pcx,pbx->pcb", path, to_opp) / path_len2[..., None]   # how far along the path each opponent is
    closest = from_xy[:, None, None, :] + along[..., None] * path[:, :, None, :]
    dist = np.sqrt(((closest - opp_xy[None, None, :, :]) ** 2).sum(-1))   # and how far off it
    at_spot = np.sqrt(((grid[:, None, :] - opp_xy[None, :, :]) ** 2).sum(-1)) <= r
    in_the_way = (along > 0) & (along < 1) & ~at_spot[None]
    return (delay * np.clip(1 - dist / r, 0, None) * in_the_way).sum(-1).T


def reach_times(pos: np.ndarray, vel: np.ndarray, grid: np.ndarray = GRID, reaction: float = REACTION,
                speed: float = SPEED, is_gk: np.ndarray | None = None, blockers: np.ndarray | None = None) -> np.ndarray:
    # seconds for each player to reach each cell: keep going for the reaction time, then run straight (round blockers)
    start = pos + vel * reaction
    dist = np.sqrt(((grid[:, None, :] - start[None, :, :]) ** 2).sum(-1))
    if is_gk is not None and is_gk.any():
        in_six = (grid[:, 0] >= GOAL_X - 5.5) & (np.abs(grid[:, 1]) <= 9.16)
        dist[np.ix_(in_six, is_gk)] = np.maximum(dist[np.ix_(in_six, is_gk)] - GK_REACH, 0)
    secs = reaction + dist / speed
    if blockers is not None:
        secs = secs + block_delay(start, blockers, grid)
    return secs


def race_weights(t: np.ndarray, tau: float = TAU) -> np.ndarray:
    return np.exp(-(t - t.min(axis=1, keepdims=True)) / tau)


def p_attack_first(t_att: np.ndarray, t_def: np.ndarray, tau: float = TAU, head_start: float = HEAD_START) -> np.ndarray:
    # chance the attack wins each cell: everyone's chance drops off with how much later than the quickest he arrives
    t = np.concatenate([t_att - head_start, t_def], axis=1)
    w = np.exp(-(t - t.min(axis=1, keepdims=True)) / tau)
    return w[:, : t_att.shape[1]].sum(1) / w.sum(1)
