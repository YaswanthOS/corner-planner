"""Find corner kicks in SkillCorner data and describe the set-up at the moment the ball is struck.

SkillCorner's dynamic events have no row for the corner taker (only for the receiver), so the kick is recovered
from the ``set_play`` phase that starts at a corner flag plus the ball's own tracking: the first frame, near the
phase start, where a ball sitting within 4 m of a flag starts to travel.

Coordinates are normalised so that the defended goal is at x = +52.5 and the corner is taken from y < 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data

GOAL_X = 52.5
BOX_X = GOAL_X - 16.5          # front edge of the penalty area
BOX_Y = 20.16                  # half-width of the penalty area
FPS = 10


def _ball(fr: dict, t: int):
    b = (fr.get(t) or {}).get("ball_data") or {}
    return b if b.get("x") is not None else None


def _corner_phases(ph: pd.DataFrame) -> pd.DataFrame:
    sp = ph[ph.team_in_possession_phase_type == "set_play"]
    return sp[(sp.x_start.abs() > 47) & (sp.y_start.abs() > 28)]


def _find_kick(fr: dict, fs: int, window: int = 15) -> int | None:
    for t in range(fs - window, fs + window + 1):
        b, b3 = _ball(fr, t), _ball(fr, t + 3)
        if b is None or b3 is None:
            continue
        if np.hypot(abs(b["x"]) - GOAL_X, abs(b["y"]) - 34.0) > 4:
            continue
        if np.hypot(b3["x"] - b["x"], b3["y"] - b["y"]) > 1.5:
            # step forward to the last frame before the ball actually leaves the spot
            while t < fs + window:
                n = _ball(fr, t + 1)
                if n is None or np.hypot(n["x"] - b["x"], n["y"] - b["y"]) > 0.3:
                    break
                t += 1
            return t
    return None


def in_box(x, y, margin: float = 0.0):
    return (np.asarray(x) >= BOX_X - margin) & (np.abs(np.asarray(y)) <= BOX_Y + margin)


def extract_match(mid: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (corners, players, ball) tables for one match. Rows are keyed by ``corner_id``."""
    meta, ph = data.load_meta(mid), data.load_phases(mid)
    team = {p["id"]: p["team_id"] for p in meta["players"]}
    role = {p["id"]: p["player_role"]["acronym"] for p in meta["players"]}
    name = {p["id"]: p["short_name"] for p in meta["players"]}
    cp = _corner_phases(ph)
    need = set()
    for fs in cp.frame_start.astype(int):
        need |= set(range(fs - 30, fs + 80))
    fr = data.load_tracking(mid, need)

    corners, players, balls = [], [], []
    for r in cp.itertuples():
        fs, att = int(r.frame_start), int(r.team_in_possession_id)
        k = _find_kick(fr, fs)
        if k is None:
            continue
        b0 = _ball(fr, k)
        sx, sy = np.sign(b0["x"]), -np.sign(b0["y"])          # defended goal -> +x, corner -> y < 0
        cid = f"{mid}_{k}"
        prev = {p["player_id"]: p for p in (fr.get(k - 5) or {}).get("player_data", [])}

        rows = []
        for p in fr[k]["player_data"]:
            pid = p["player_id"]
            x, y = p["x"] * sx, p["y"] * sy
            q = prev.get(pid)
            vx, vy = ((x - q["x"] * sx) / 0.5, (y - q["y"] * sy) / 0.5) if q else (0.0, 0.0)
            rows.append(dict(corner_id=cid, player_id=pid, name=name.get(pid, ""), side="att" if team.get(pid) == att else "def",
                             is_gk=role.get(pid) == "GK", x=x, y=y, vx=vx, vy=vy, detected=bool(p.get("is_detected"))))
        P = pd.DataFrame(rows)
        players.append(P)

        path = []
        for t in range(k, k + 61):
            b = _ball(fr, t)
            if b is not None:
                path.append(dict(corner_id=cid, t=(t - k) / FPS, x=b["x"] * sx, y=b["y"] * sy, z=b.get("z"), detected=bool(b.get("is_detected"))))
        B = pd.DataFrame(path)
        balls.append(B)

        # where the ball first becomes playable in the box: inside the area, 6+ m from the flag, at most 2.6 m high,
        # and either coming down after a lofted flight or (for a low, driven ball) with a player within 2 m of it
        kx, ky = b0["x"] * sx, b0["y"] * sy
        dl, peaked = None, False
        for row in B[(B.t >= 0.3) & (B.t <= 4)].itertuples():
            z = row.z if row.z is not None and not pd.isna(row.z) else 0.0
            if z > 2.6:
                peaked = True
                continue
            if not (in_box(row.x, row.y) and np.hypot(row.x - kx, row.y - ky) >= 6):
                continue
            f = fr.get(k + int(round(row.t * FPS)))
            near = f is not None and any(np.hypot(p["x"] * sx - row.x, p["y"] * sy - row.y) <= 2.0 for p in f["player_data"])
            if peaked or near:
                dl = row
                break
        reaches_box = bool(in_box(B.x, B.y).any())

        # camera coverage around the kick: best frame within +-1 s for players in or near the box + defending keeper
        best = 0.0
        for t in range(k - 10, k + 11):
            f = fr.get(t)
            if not f:
                continue
            ps = [p for p in f["player_data"]
                  if in_box(p["x"] * sx, p["y"] * sy, margin=2) or (role.get(p["player_id"]) == "GK" and team.get(p["player_id"]) != att)]
            gk = [p for p in ps if role.get(p["player_id"]) == "GK" and team.get(p["player_id"]) != att]
            if len(ps) >= 5 and gk and gk[0].get("is_detected"):
                best = max(best, float(np.mean([bool(p.get("is_detected")) for p in ps])))
        D = P[(P.side == "def") & ~P.is_gk & in_box(P.x, P.y, margin=2)]
        corners.append(dict(
            corner_id=cid, match_id=mid, period=int(fr[k].get("period") or 0), kick_frame=k, attacking_team=att,
            defending_team=next(t for t in set(team.values()) if t != att), kick_x=kx, kick_y=ky, sign_x=float(sx), sign_y=float(sy),
            reaches_box=reaches_box, delivery_x=None if dl is None else dl.x, delivery_y=None if dl is None else dl.y,
            delivery_t=None if dl is None else dl.t, peak_z=B.z.max(), ball_detected_3s=B[B.t <= 3].detected.mean(),
            camera_cover=best, usable=reaches_box and best >= 0.8,
            n_def_box=len(D), n_att_box=int(((P.side == "att") & in_box(P.x, P.y, margin=2)).sum()),
            def_settled=float((np.hypot(D.vx, D.vy) < 2).mean()) if len(D) else np.nan,
            shot=bool(r.team_possession_lead_to_shot), goal=bool(getattr(r, "team_possession_lead_to_goal", False)),
        ))
    C = pd.DataFrame(corners)
    return C, (pd.concat(players, ignore_index=True) if players else pd.DataFrame()), (pd.concat(balls, ignore_index=True) if balls else pd.DataFrame())


def first_touch(ball: pd.DataFrame, min_travel: float = 3.0, turn_cos: float = 0.87, slow: float = 0.6) -> tuple | None:
    """Where the corner is first touched (or first bounces), from the ball alone: after the ball has travelled
    ``min_travel`` m, the first frame where its direction over the ground turns by more than about 30 degrees, or its
    speed falls by 40%, within 0.2 s. A ball in free flight does neither, so there is no height limit: headers are often
    tracked above 2.6 m. Returns (t, x, y) or None."""
    b = ball.sort_values("t")
    xy, t = b[["x", "y"]].to_numpy(float), b.t.to_numpy(float)
    v = np.diff(xy, axis=0)
    sp = np.hypot(v[:, 0], v[:, 1])
    for i in range(1, len(v) - 1):
        if np.hypot(*(xy[i] - xy[0])) < min_travel or np.isnan(sp[i - 1:i + 2]).any() or sp[i - 1] == 0:
            continue
        turned = (v[i - 1] @ v[i + 1]) / (sp[i - 1] * sp[i + 1] + 1e-9) < turn_cos
        if turned or sp[i + 1] < slow * sp[i - 1]:
            return t[i], xy[i, 0], xy[i, 1]
    return None


def at_touch(mid: int, corners: pd.DataFrame, touches: pd.DataFrame) -> pd.DataFrame:
    # where everyone is at the first touch (corner_id, player_id, x, y), one match
    C = corners[corners.match_id == mid].set_index("corner_id")
    T = touches[touches.match_id == mid]
    frame = {r.corner_id: int(C.kick_frame[r.corner_id] + round(r.touch_t * FPS)) for r in T.itertuples()}
    fr = data.load_tracking(mid, set(frame.values()))
    rows = [dict(corner_id=c, player_id=p["player_id"], x=p["x"] * C.sign_x[c], y=p["y"] * C.sign_y[c])
            for c, f in frame.items() if f in fr for p in fr[f]["player_data"]]
    return pd.DataFrame(rows, columns=["corner_id", "player_id", "x", "y"])


def first_touches(corners: pd.DataFrame, balls: pd.DataFrame) -> pd.DataFrame:
    # the spot each corner goes to first: the first touch, or where it drops to playable height in the box if earlier
    rows = []
    for r in corners.itertuples():
        ft = first_touch(balls[balls.corner_id == r.corner_id])
        has_dl = pd.notna(r.delivery_x)
        if ft is not None and (not has_dl or not in_box(ft[1], ft[2]) or ft[0] < r.delivery_t):
            t, x, y = ft
        elif has_dl:
            t, x, y = r.delivery_t, r.delivery_x, r.delivery_y
        else:
            continue
        zone = "box" if in_box(x, y) else ("short" if np.hypot(x - r.kick_x, y - r.kick_y) <= 15 else "edge")
        rows.append(dict(corner_id=r.corner_id, match_id=r.match_id, touch_t=t, touch_x=x, touch_y=y,
                         flight=float(np.hypot(x - r.kick_x, y - r.kick_y)), zone=zone))
    return pd.DataFrame(rows)


def build(mids: list[int] | None = None, verbose: bool = True):
    """Corner tables for many matches (all 20 by default)."""
    out = [[], [], []]
    for mid in mids or data.match_ids():
        for lst, df in zip(out, extract_match(mid)):
            lst.append(df)
        if verbose:
            print(f"match {mid}: {len(out[0][-1])} corners", flush=True)
    return tuple(pd.concat(lst, ignore_index=True) for lst in out)
