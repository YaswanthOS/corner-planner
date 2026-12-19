# Defensive planner for corners: zonal, man-marking or hybrid

![Figure 1](figures/corner.gif)

*Figure 1. Perth Glory v Brisbane, A-League 2024/25; this corner ended in a shot. Shading: Laurie Shaw's pitch control,
which the planner never uses. The attack controls 49% of the box at the kick, 41% if every attacker simply gets a marker,
and 34% with the plan. This corner improves more than most: over 88 corners the plan's average drop is 5%.*

#### Introduction

In Figure 1, Perth Glory are attacking and Brisbane defending. At the kick, five attackers have no defender of their
own close by. That's not careless: Brisbane are using a hybrid set-up. A few players mark their man and the rest pack the
six-yard box, zonal, to protect the most dangerous area. The goal mouth is covered, but the men around it are free.

Mixing zonal and man-marking like this is common, and clubs now hire set-piece specialists to master these routines,
because corners pay off: in this data, 28 of 88 corners (about 1 in 3) ended in a shot. Corners are also full of
constants. The ball always comes from one of two spots, and when it's struck 86% of the defenders in the box are barely
moving. So where they stand is a choice, and it can be planned.

My question: with the same players, where should everyone stand?

#### Methods

I built on last year's winning approach, Amar Shah's simulated annealing, and adapted it for corners. The planner keeps
the team's own split of markers and zonal players (a coach can set his own, from no man-markers to one per attacker),
and moves the defenders to do three things, each compared with the real set-up:

1. **Keep the danger low.** For every spot on a 1.5 m grid: how likely the first touch lands there × the chance the
   attack gets there first × what winning the ball there is worth (xG created in the next 10 s, from 8,030
   possessions).
2. **Be first to the ball everywhere.** The share of the area, weighted by the same value, that the attack reaches first.
3. **Leave nobody free.** Anyone who can attack the cross needs a defender of his own, close to him. Further out, the
   defender only has to get there before the ball does.

Who gets there first is a simple race: keep moving for 0.7 s, then run at 5 m/s, going round anyone in the way. "Can
attack the cross" means within 20 m of goal: 23% of attackers starting 14–20 m out reached heading range (11 m) by the
first touch, none from 20–26 m.

My first version only optimised the numbers, and it pulled markers off their men in about half the corners. So I added
two rules any coach would give: a marked man stays marked, and anyone who can attack the cross needs someone close.

I also tested a newer search, CMA-ES, on the same goals. Annealing found the better plan in 73 of 88 corners.

#### Results

| Over 88 corners | Real set-up | Optimiser alone | A marker for everyone | Planner |
|---|---|---|---|---|
| Attackers left free* | 146 of 560 | 159 of 560 | 0 of 560 | **52 of 560** |
| Danger index (median) | 100% | 86% | 102% | **90%** |
| Attack's control of the box† | – | −5.5% | +6.4% | **−5.4%** |
| Attack's control of the six-yard box† | – | +0.1% | +5.7% | **+2.7%** |

*Table 1. \*Of the attackers within 20 m of goal: no outfield defender of his own within 3 m (a man-marker counts for
the man he marks). †Shaw's pitch control, change against the real set-up.*

The simple fix for free attackers is to give each one the nearest defender. Then nobody is left free, but the attack
controls 6% *more* of the box (95% interval 3–10%). The planner leaves one in eleven free instead of one in four, and
the attack controls 5% less (2–9%). The typical defender moves 2 m.

How sure am I?

- **It isn't better everywhere.** Right in front of goal the attack gets 3% more control. Pitch control also can't see a
  marker's physical contact, so it may be harsh on man-marking.
- **The building blocks hold up.** The value of a won ball matches the real possessions. The race picks who wins a high
  ball slightly better than "nearest player" in open play (AUC 0.68 against 0.65), and only as well at corners (0.76).
- **Nothing predicts a shot.** With 28 shots, no measure at the kick does. So this is a planning
  aid, not a prediction.

#### Conclusion

The planner keeps a team's own hybrid and shows where the same players could stand. Attackers don't react to the plan
and the data has no player heights, so a coach still has to judge it. Next, I'd like more matches, player heights and
accurate ball heights to sharpen the danger zones, and a visual tool where a coach sets up the opponent's players and
sees the best set-up for his squad.

#### Run it

Python 3.11+:

```bash
git clone https://github.com/YaswanthOS/corner-planner && cd corner-planner
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

python -m cornerplan --match 2007448 --corner 1      # one corner
python main.py                                       # every number and figure above
python tests/test_core.py                            # tests
```

Everything is open source: one command plans any corner, and anyone can build on it. Data streams from a fixed version
of SkillCorner's GitHub into memory. `main.py` takes 15–80 minutes and rewrites `results/results.json`, the source of
every number here. `--man-markers 5`, `--line 4` or `--main-threat "Wales"` change the plan, and `--search-check` adds
the CMA-ES comparison.

#### Builds on

Amar Shah's Analytics Cup 1 winner; Laurie Shaw's LaurieOnTracking (race constants and the pitch-control check, MIT);
Hansen (2016), The CMA Evolution Strategy: A Tutorial (arXiv:1604.00772). Data: SkillCorner A-League 2024/25 open data.
MIT licence.
