"""Plan one corner from one match:  python -m cornerplan --match 2007448 --corner 1

Streams that match from SkillCorner's GitHub (about 90 MB, into memory), lists its corners, plans the chosen one with the
fitted numbers saved in the package, and writes a still and an animation."""
from __future__ import annotations

import argparse
import os
from dataclasses import replace

import matplotlib
import numpy as np

matplotlib.use("Agg")


def main(argv=None):
    from . import corners, data, viz
    from .planner import Planner, own_split, split
    ap = argparse.ArgumentParser(prog="python -m cornerplan", description="Where should your defenders stand at this corner?")
    ap.add_argument("--match", type=int, default=2007448, help="SkillCorner match id")
    ap.add_argument("--corner", type=int, help="which corner of the match to plan (1, 2, ...); leave out to list them")
    ap.add_argument("--man-markers", type=int, help="number of man-markers (default: as many as the team had)")
    ap.add_argument("--line", type=int, help="fewest players on the zonal front line (default: the team's own, up to 3)")
    ap.add_argument("--main-threat", help="name of the attacker to man-mark first")
    ap.add_argument("--out", default="out", help="folder for the pictures")
    a = ap.parse_args(argv)
    if a.match not in data.match_ids():
        ap.error(f"match must be one of {data.match_ids()}")
    print(f"Reading match {a.match} ...", flush=True)
    C, P, _ = corners.extract_match(a.match)
    meta = data.load_meta(a.match)
    names = {meta[k]["id"]: meta[k]["short_name"] for k in ("home_team", "away_team")}
    print(f"{names[meta['home_team']['id']]} v {names[meta['away_team']['id']]}: {len(C)} corners")
    for i, r in enumerate(C.itertuples(), 1):
        m, s = divmod(int(r.kick_frame) // corners.FPS, 60)
        print(f"  {i:2d}  {names[r.attacking_team]} attacking, about {m}:{s:02d} into the recording"
              f"{', ended in a shot' if r.shot else ''}{'' if r.usable else '  (camera missed part of the box: positions partly estimated)'}")
    if a.corner is None:
        print("Pick one with --corner N")
        return
    if not 1 <= a.corner <= len(C):
        ap.error(f"--corner must be 1 to {len(C)}")
    r = C.iloc[a.corner - 1]
    setup = P[P.corner_id == r.corner_id]
    dials = own_split(setup)
    if a.man_markers is not None:
        dials = replace(dials, man_markers=a.man_markers)
    if a.line is not None:
        dials = replace(dials, line_min=a.line)
    if a.main_threat:
        att = split(setup)[0]
        hit = att[att.name.str.contains(a.main_threat, case=False, regex=False)]
        if len(hit) != 1:
            ap.error(f"--main-threat must match one of: {', '.join(att.name)}")
        dials = replace(dials, main_threat=int(hit.player_id.iloc[0]))
    planner = Planner.load()
    plan = planner.plan(setup, dials)
    d = plan.defenders[plan.defenders.role != "up"]
    marks = setup.set_index("player_id").name
    print(f"\nCorner {a.corner}: attackers left free {len(viz.free_ids(setup))} -> {len(viz.free_ids(setup, plan))}")
    for q in d.sort_values("role").itertuples():
        job = f"man-marks {marks[q.marks]}" if q.role == "man" else {"zonal": "zonal front line", "cover": "cover"}.get(q.role, q.role)
        print(f"  {q.name:20s} {job:28s} moves {np.hypot(q.x - q.x0, q.y - q.y0):4.1f} m")
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, f"corner_{a.match}_{a.corner}")
    viz.corner_figure(setup, plan, f"{names[r.defending_team]} defending a corner", f"{stem}.png")
    viz.corner_animation(setup, plan, f"{stem}.gif", planner.mark_everyone(setup))
    print(f"\nPictures: {stem}.png, {stem}.gif")


if __name__ == "__main__":
    main()
