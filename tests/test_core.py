"""Small checks that need no data. Run: python -m pytest tests  (or: python tests/test_core.py)"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cornerplan import corners, models as M  # noqa: E402
from cornerplan.planner import Dials, Planner, own_gaps, own_split  # noqa: E402


def test_reach_time_standing_player():
    t = M.reach_times(np.array([[40.0, 0.0]]), np.zeros((1, 2)), grid=np.array([[45.0, 0.0]]))
    assert np.isclose(t[0, 0], M.REACTION + 5.0 / M.SPEED)


def test_race_is_symmetric_and_favours_the_nearer_player():
    grid = np.array([[45.0, 0.0]])
    ta = M.reach_times(np.array([[43.0, 0.0]]), np.zeros((1, 2)), grid=grid)
    td = M.reach_times(np.array([[47.0, 0.0]]), np.zeros((1, 2)), grid=grid)
    assert np.isclose(M.p_attack_first(ta, td, head_start=0.0)[0], 0.5)
    ta_near = M.reach_times(np.array([[44.0, 0.0]]), np.zeros((1, 2)), grid=grid)
    assert M.p_attack_first(ta_near, td)[0] > 0.5
    assert M.p_attack_first(ta, td, head_start=0.3)[0] > 0.5


def test_delivery_map_is_a_distribution_and_the_tilt_moves_it():
    dm = M.DeliveryMap(2.5).fit(np.array([[48.0, -5.0], [47.0, 2.0], [49.0, 6.0]]))
    p0, p1 = dm.density(), dm.density(near_post=1.0)
    assert np.isclose(p0.sum(), 1) and np.isclose(p1.sum(), 1)
    near = M.GRID[:, 1] < 0
    assert p1[near].sum() > p0[near].sum()


def test_shot_model_prefers_close_central_shots():
    rng = np.random.default_rng(0)
    x = rng.uniform(30, 52, 400); y = rng.uniform(-20, 20, 400)
    p_true = 1 / (1 + np.exp(-(1.0 - 0.15 * np.hypot(52.5 - x, y))))
    sm = M.ShotModel().fit(x, y, rng.random(400) < p_true)
    assert sm.predict([49.0], [0.0])[0] > sm.predict([37.0], [12.0])[0]


def test_find_kick_from_ball_tracking():
    fr = {t: {"ball_data": {"x": 52.0, "y": -33.5, "z": 0.0}} for t in range(0, 20)}
    for t in range(20, 40):
        fr[t] = {"ball_data": {"x": 52.0 - (t - 19) * 0.9, "y": -33.5 + (t - 19) * 1.5, "z": 1.0}}
    assert corners._find_kick(fr, fs=20) == 19


def _toy_setup():
    att = [(45.0, -3.0), (46.0, 2.0), (48.0, 0.0), (43.0, 5.0), (40.0, -1.0)]
    dfn = [(50.0, -2.0), (50.0, 2.0), (47.0, -4.0), (47.0, 4.0), (44.0, 0.0), (38.0, 0.0)]
    rows = [dict(player_id=i, name=f"A{i}", side="att", is_gk=False, x=x, y=y, vx=0.0, vy=0.0) for i, (x, y) in enumerate(att)]
    rows += [dict(player_id=100 + i, name=f"D{i}", side="def", is_gk=False, x=x, y=y, vx=0.0, vy=0.0) for i, (x, y) in enumerate(dfn)]
    rows.append(dict(player_id=200, name="GK", side="def", is_gk=True, x=52.0, y=0.0, vx=0.0, vy=0.0))
    return pd.DataFrame(rows)


def _toy_planner():
    dm = M.DeliveryMap(2.5).fit(np.array([[48.0, -4.0], [47.0, 0.0], [49.0, 3.0]]))
    rng = np.random.default_rng(1)
    x = rng.uniform(30, 52, 300); y = rng.uniform(-20, 20, 300)
    vm = M.ValueModel().fit(x, y, rng.exponential(0.5 * np.exp(-0.15 * np.hypot(52.5 - x, y))))
    return Planner(M.TouchMap(dm), vm)


def test_planner_roles_and_improvement():
    pl, s = _toy_planner(), _toy_setup()
    plan = pl.plan(s, Dials(man_markers=2), iters=800, restarts=2)
    roles = plan.defenders.role.value_counts().to_dict()
    assert roles.get("man") == 2 and roles.get("keeper") == 1 and 3 <= roles.get("zonal", 0) <= 4
    assert roles.get("zonal", 0) + roles.get("cover", 0) == 4
    assert plan.danger_plan <= plan.danger_actual + 1e-9
    no_man = pl.plan(s, Dials(man_markers=0), iters=800, restarts=2)
    assert no_man.danger_plan <= no_man.danger_actual + 1e-9


def test_a_tight_marker_keeps_his_man():
    s = _toy_setup()                                  # D5 moved to within 1.5 m of A4, the least dangerous attacker
    s.loc[s.name == "D5", ["x", "y"]] = [40.8, -0.8]
    plan = _toy_planner().plan(s, Dials(man_markers=1), iters=200, restarts=1)
    man = plan.defenders[plan.defenders.role == "man"]
    assert man.name.tolist() == ["D5"] and man.marks.tolist() == [4]


def test_an_edge_runner_needs_a_defender_close_to_him():
    pl = _toy_planner()
    a = pd.DataFrame(dict(x=[36.0], y=[4.0], vx=[0.0], vy=[0.0]))
    far, near = pl.free_time(a, np.array([[46.0, 4.0]]), Dials()), pl.free_time(a, np.array([[37.0, 3.8]]), Dials())
    assert far[0] > 1.0 and near[0] < 0.1             # 10 m away is in time for the ball, but not for his run
    deep = pd.DataFrame(dict(x=[28.0], y=[4.0], vx=[0.0], vy=[0.0]))
    assert pl.free_time(deep, np.array([[36.0, 4.0]]), Dials())[0] == 0   # he has to wait for the ball: 8 m is close enough


def test_own_gaps_give_each_attacker_his_own_defender():
    s = _toy_setup()
    g = own_gaps(s)
    assert len(g) == 5 and (g < 10).all()
    one = s[(s.side == "att") | (s.name == "D0")]         # one defender cannot cover two attackers
    assert np.isfinite(own_gaps(one)).sum() == 1
    plan = _toy_planner().plan(s, Dials(man_markers=2), iters=200, restarts=1)
    marks = plan.defenders.marks.dropna().tolist()
    assert np.allclose(own_gaps(s, plan)[marks], 1.0)     # a man-marker stands 1 m from his man


def test_saved_numbers_give_the_same_plan(tmp_path=None):
    import tempfile
    pl, s = _toy_planner(), _toy_setup()
    path = os.path.join(tmp_path or tempfile.mkdtemp(), "fitted.json")
    pl.save(path)
    d0, d1 = pl.score(s)[0], Planner.load(path).score(s)[0]
    assert np.isclose(d0, d1, rtol=1e-3)


def test_packaged_numbers_load_and_plan():
    s = _toy_setup()
    plan = Planner.load().plan(s, own_split(s), iters=200, restarts=1)
    assert set(plan.goals_plan) == {"danger", "control", "free"}


def test_value_falls_with_distance():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 52, 2000); y = rng.uniform(-34, 34, 2000)
    vm = M.ValueModel().fit(x, y, rng.exponential(0.5 * np.exp(-0.15 * np.hypot(52.5 - x, y))))
    v = vm.predict([46.0, 40.0, 33.0, 20.0], [0.0, 0.0, 0.0, 0.0])
    assert np.all(np.diff(v) < 0)


def test_first_touch_finds_the_turn():
    t = np.arange(0, 3, 0.1)
    path = np.where(t[:, None] < 1.5, [52.0, -33.0] + np.outer(t, [-4.0, 15.0]), [46.0, -10.5] + np.outer(t - 1.5, [-10.0, 0.0]))
    ball = pd.DataFrame(dict(t=t, x=path[:, 0], y=path[:, 1], z=np.full(len(t), 1.0)))
    ft = corners.first_touch(ball)
    assert ft is not None and abs(ft[0] - 1.5) <= 0.15


def test_blocking_costs_time_only_when_in_the_way():
    att, cells = np.array([[40.0, 0.0]]), np.array([[50.0, 0.0], [45.0, 0.0], [50.0, 5.0]])
    d = M.block_delay(att, np.array([[45.0, 0.0]]), grid=cells)[:, 0]
    assert np.isclose(d[0], M.BLOCK_DELAY)        # straight through him: go round
    assert d[1] == 0                              # he stands on the spot: a rival, not a block
    assert d[2] < d[0]                            # path passes off-centre (or misses him): less or no detour



def test_cmaes_finds_the_bottom_of_a_bowl():
    from cornerplan.planner import cmaes
    E, x = cmaes(lambda v: float(((v - 3.0) ** 2).sum()), np.zeros(4), 1.0, 3000, np.random.default_rng(0))
    assert E < 1e-4 and np.allclose(x, 3.0, atol=1e-2)


def test_cmaes_search_plans_the_same_roles():
    pl, s = _toy_planner(), _toy_setup()
    plan = pl.plan(s, Dials(man_markers=2), iters=600, restarts=1, method="cmaes")
    roles = plan.defenders.role.value_counts().to_dict()
    assert roles.get("man") == 2 and roles.get("zonal", 0) + roles.get("cover", 0) == 4


def test_outside_check_gives_the_defence_more_of_the_box_when_it_steps_in():
    from cornerplan import validate
    s = _toy_setup()
    plan = _toy_planner().plan(s, Dials(man_markers=2), iters=300, restarts=1)
    landing = np.ones(len(M.GRID))
    o = validate.outside_check(s, plan.defenders, landing, n_placebo=3)
    assert set(o) == {"team", "plan", "placebo"} and all(0 <= v <= 1 for z in o.values() for v in z.values())
    d = plan.defenders.copy()                         # everyone stays where he stood, then steps 3 m toward goal
    d[["x", "y"]] = d[["x0", "y0"]].values
    stepped = d.copy()
    out = stepped.role != "keeper"
    stepped.loc[out, "x"] = np.minimum(stepped.loc[out, "x"] + 3.0, 52.0)
    a = validate.outside_check(s, d, landing, n_placebo=1)["plan"]["six_yard_box"]
    b = validate.outside_check(s, stepped, landing, n_placebo=1)["plan"]["six_yard_box"]
    assert b < a


def test_marking_everyone_gives_each_attacker_one_marker_and_moves_nobody_else():
    from cornerplan import validate
    pl, s = _toy_planner(), _toy_setup()
    plan = pl.mark_everyone(s)
    d = plan.defenders
    markers, rest = d[d.role == "man"], d[d.role != "man"]
    assert sorted(markers.marks) == [0, 1, 2, 3, 4] and (own_gaps(s, plan) <= M.CELL).all()
    assert (rest.x == rest.x0).all() and (rest.y == rest.y0).all()
    # the map in the GIF is the same one the outside check averages
    zones = validate.outside_check(s, d, np.ones(len(M.GRID)), n_placebo=1)["plan"]
    assert np.isclose(validate.control_map(s, plan)[validate.ZONES["penalty_box"]].mean(), zones["penalty_box"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
