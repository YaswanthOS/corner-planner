"""Pictures of a plan: a still with the danger map and every job, and an animation from the real set-up to the plan."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from . import models as M
from . import validate
from .corners import BOX_X, BOX_Y, GOAL_X
from .planner import LOOSE, own_gaps

INK, INK2, AXIS = "#191919", "#666666", "#c2c2c2"
DEF, ATT = "#257de0", "#f47230"
ORANGES = LinearSegmentedColormap.from_list("att", ["#ffffff", "#fcd9c4", "#f8a874", ATT, "#b4470f"])
CONTROL = LinearSegmentedColormap.from_list("control", ["#8dbcf0", "#ffffff", "#f9b48f"])   # blue: defence, orange: attack
ROLE_LETTER = {"man": "M", "zonal": "Z", "cover": "C", "up": "", "keeper": "K"}
JOBS = ["man", "zonal", "cover"]
VIEW_X = M.AREA_X0 - 0.5


def _pitch(ax, line=AXIS, goal=INK):
    # the area around the box, goal at the top, corner flag on the left. plot coordinates are (y, x)
    kw = dict(color=line, lw=1, zorder=1)
    ax.plot([-34, 34], [GOAL_X, GOAL_X], **kw)
    ax.plot([-BOX_Y, -BOX_Y, BOX_Y, BOX_Y], [GOAL_X, BOX_X, BOX_X, GOAL_X], **kw)
    ax.plot([-9.16, -9.16, 9.16, 9.16], [GOAL_X, GOAL_X - 5.5, GOAL_X - 5.5, GOAL_X], **kw)
    t = np.linspace(-0.93, 0.93, 50)
    ax.plot(9.15 * np.sin(t), GOAL_X - 11 - 9.15 * np.cos(t), **kw)
    ax.scatter([0], [GOAL_X - 11], s=6, color=line, zorder=1)
    ax.plot([-3.66, 3.66], [GOAL_X, GOAL_X], color=goal, lw=5, solid_capstyle="butt", zorder=2)
    ax.plot([-34, -34], [GOAL_X, VIEW_X], **kw)
    ax.set_xlim(-35, 24)
    ax.set_ylim(VIEW_X, GOAL_X + 1.2)
    ax.set_aspect("equal")
    ax.axis("off")


def free_ids(setup: pd.DataFrame, plan=None) -> list:
    # attackers within 20 m of goal whose own defender is more than LOOSE m away
    g = own_gaps(setup, plan)
    return g.index[g > LOOSE].tolist()


def corner_figure(setup: pd.DataFrame, plan, title: str, path: str | None = None):
    """One panel. Shading = danger the attack would still win with the plan. Hollow rings = where the defenders stood at
    the kick; filled dots = where the planner puts them, lettered by job."""
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    _pitch(ax)
    gx, gy, h = np.unique(M.GRID[:, 0]), np.unique(M.GRID[:, 1]), M.CELL / 2
    ax.imshow(plan.danger_map.reshape(len(gx), len(gy)), extent=(gy[0] - h, gy[-1] + h, gx[0] - h, gx[-1] + h), origin="lower",
              cmap=ORANGES, vmin=0, vmax=np.percentile(plan.danger_map, 99.5), interpolation="bilinear", zorder=0, alpha=.9)
    d = plan.defenders
    show = d[d.x0 >= VIEW_X]
    field = show[show.role.isin(JOBS)]
    for q in field.itertuples():
        if np.hypot(q.x - q.x0, q.y - q.y0) > 0.6:
            ax.annotate("", (q.y, q.x), (q.y0, q.x0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, shrinkA=6, shrinkB=7), zorder=3)
    aa = setup[(setup.side == "att") & (setup.x >= VIEW_X)]
    marked = aa.player_id.isin(set(d.marks.dropna()))
    ax.scatter(aa.y[~marked], aa.x[~marked], s=120, color=ATT, edgecolor="white", linewidth=1.5, zorder=5)
    ax.scatter(aa.y[marked], aa.x[marked], s=150, color=ATT, edgecolor=INK, linewidth=2.2, zorder=5)
    ax.scatter(field.y0, field.x0, s=120, facecolor="none", edgecolor=DEF, linewidth=1.3, zorder=4)
    for q in show.itertuples():
        ax.scatter([q.y], [q.x], s=170, marker="s" if q.role == "keeper" else "o", color=DEF, edgecolor="white", linewidth=1.5, zorder=6)
        ax.text(q.y, q.x, ROLE_LETTER.get(q.role, ""), color="white", fontsize=7.5, ha="center", va="center", weight="bold", zorder=7)
    handles = [Line2D([], [], marker="o", ls="", color=ATT, mec="white", ms=10, label="attacker"),
               Line2D([], [], marker="o", ls="", mfc="none", mec=DEF, ms=10, label="defender at the kick"),
               Line2D([], [], marker="o", ls="", color=DEF, mec="white", ms=11, label="plan (M man-marker, Z zonal line, C cover, K keeper)"),
               Line2D([], [], marker="o", ls="", color=ATT, mec=INK, mew=2.2, ms=10, label="attacker with a man-marker")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=8.5, labelcolor=INK)
    ax.set_title(title, loc="left", fontsize=11, color=INK, weight="bold", pad=20)
    ga, gp = plan.goals_actual, plan.goals_plan
    ax.text(0, 1.012, f"Danger index {ga['danger'] * 100:.1f} → {gp['danger'] * 100:.1f}  ·  attack first to {ga['control']:.0%} → "
            f"{gp['control']:.0%} of the area (by value)  ·  attackers left free {len(free_ids(setup))} → {len(free_ids(setup, plan))}",
            fontsize=8.5, color=INK2, transform=ax.transAxes)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    return fig


def corner_animation(setup: pd.DataFrame, plan, path: str, simple=None, fps: int = 12, hold: float = 2.5, move: float = 1.5, dpi: int = 110,
                     theme: dict | None = None):
    """GIF: the real set-up at the kick, simple man-marking (``simple``, if given), then the plan, with the same defenders.

    shading is Laurie Shaw's pitch control, which the planner never uses, so the picture isn't marking its own homework.
    attackers left free (no defender of their own within 3 m) wear a dashed ring."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    th = dict(bg="white", line=AXIS, ink=INK, ink2=INK2, goal=INK) | (theme or {})
    plans = ([simple] if simple is not None else []) + [plan]
    show = lambda p: p.defenders[p.defenders.x0 >= VIEW_X].sort_values("player_id").reset_index(drop=True)
    d, a = show(plan), setup[(setup.side == "att") & (setup.x >= VIEW_X)]
    spots = [d[["y0", "x0"]].values.astype(float)] + [show(p)[["y", "x"]].values.astype(float) for p in plans]
    jobs = [[""] * len(d)] + [[ROLE_LETTER.get(r, "") for r in show(p).role] for p in plans]
    free = [a[a.player_id.isin(free_ids(setup, p))][["y", "x"]].values.astype(float) for p in [None] + plans]
    control = [validate.control_map(setup, p) for p in [None] + plans]
    in_box = [f"the attack controls {c[validate.ZONES['penalty_box']].mean():.0%} of the box" for c in control]
    heads = ["At the kick: "] + (["A marker for every attacker: "] if simple is not None else []) + ["The plan: "]

    low = max(VIEW_X, min(a.x.min(), min(s[:, 1].min() for s in spots), BOX_X - 5) - 2.0)   # no empty grass below the last player
    height = 8.6 * (GOAL_X + 1.2 - low) / 59
    total = height + 1.05
    fig, ax = plt.subplots(figsize=(8.6, total), facecolor=th["bg"])
    fig.subplots_adjust(0.01, 0.55 / total, 0.99, 1 - 0.5 / total)
    _pitch(ax, th["line"], th["goal"])
    gx, gy, h = np.unique(M.GRID[:, 0]), np.unique(M.GRID[:, 1]), M.CELL / 2
    shade = ax.imshow(control[0].reshape(len(gx), len(gy)), extent=(gy[0] - h, gy[-1] + h, gx[0] - h, gx[-1] + h), origin="lower",
                      cmap=CONTROL, vmin=0, vmax=1, interpolation="bilinear", zorder=0)
    ax.set_xlim(-35, 24)
    ax.set_ylim(low, GOAL_X + 1.2)
    ax.scatter(a.y, a.x, s=120, color=ATT, edgecolor=th["bg"], linewidth=1.5, zorder=5)
    ring = ax.scatter([], [], s=430, facecolor="none", edgecolor=ATT, linewidth=2.0, linestyle=(0, (2.2, 1.6)), zorder=4)
    dots = [ax.plot([], [], marker="s" if r == "keeper" else "o", ms=12.5, color=DEF, mec=th["bg"], mew=1.4, zorder=6)[0] for r in d.role]
    letters = [ax.text(0, 0, "", color="white", fontsize=7.5, ha="center", va="center", weight="bold", zorder=7) for _ in d.role]
    trails = [ax.plot([], [], color=DEF, lw=1.2, alpha=0.45, zorder=3)[0] for _ in d.role]
    head = fig.text(0.02, 1 - 0.27 / total, "", fontsize=14, weight="bold", color=th["ink"], va="center")
    fig.text(0.02, 0.27 / total, "shading: who would win the ball there (Laurie Shaw's pitch control), orange attack, blue defence\n"
             "dots: orange attackers (dashed ring: no defender of his own within 3 m), blue defenders (M man-marker, Z zonal line, "
             "C cover, K keeper)", fontsize=8, color=th["ink2"], va="center", linespacing=1.5)
    n_hold, n_move = int(hold * fps), int(move * fps)

    def draw(i):
        # which stage we're in, and how far the defenders have slid towards the next one
        k = min(i // (n_hold + n_move), len(spots) - 1)
        s = np.clip((i - k * (n_hold + n_move) - n_hold) / n_move, 0, 1) if k < len(spots) - 1 else 0.0
        s = s * s * (3 - 2 * s)
        nxt = min(k + 1, len(spots) - 1)
        now = spots[k] + s * (spots[nxt] - spots[k])
        for j, (dot, let, tr) in enumerate(zip(dots, letters, trails)):
            dot.set_data([now[j, 0]], [now[j, 1]])
            let.set_position(now[j])
            let.set_text(jobs[k if s < 0.5 else nxt][j])
            tr.set_data([spots[0][j, 0], now[j, 0]], [spots[0][j, 1], now[j, 1]])
        shade.set_data((control[k] + s * (control[nxt] - control[k])).reshape(len(gx), len(gy)))
        ring.set_offsets(free[k] if len(free[k]) else np.empty((0, 2)))
        head.set_text(heads[k] + in_box[k] if s == 0 else "Same players, new positions")
        return dots
    anim = FuncAnimation(fig, draw, frames=(len(spots) - 1) * (n_hold + n_move) + n_hold + fps, interval=1000 / fps)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi, savefig_kwargs=dict(facecolor=th["bg"]))
    plt.close(fig)
