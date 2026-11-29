# Minecraft Player Predictor

**A model that learns how one player plays, while they play, and predicts what they will do next.**
Built for a Minecraft opponent that should anticipate the player instead of just reacting. The model is
called PP2 (Player Predictor 2) below.

![Java 21](https://img.shields.io/badge/Java-21-2a78d6) ![Online learning](https://img.shields.io/badge/learning-online%20%C2%B7%20cold%20start-1baf7a) ![License: MIT](https://img.shields.io/badge/license-MIT-a8a7a2)

<p align="center">
  <img src="paper/figures/anim_forecast.gif" width="860" alt="Replay of a recorded session: player path with the 30-second visit forecast on the left, next-second action probabilities against real actions on the right">
  <br><sub><b>A real recorded session, replayed.</b> Left: the player's path and the cell PP2 expects them to
  visit within 30 s. Right: PP2's estimated chance of an action in the next second (blue). It rises during
  bursts of real actions (black ticks). The single-tree learner (orange) barely reacts.</sub>
</p>

## In one minute

Every player is different, so PP2 starts knowing nothing about the player and learns from them once per
second, while they play. It uses only what an in-game opponent could actually sense: where the player is,
where they look, how they move and what they just did.

| Result | Number |
|---|---|
| **Top of all 20 designs in every setting tested**, and clearly ahead on new players | 78 % of its action predictions were right on unseen sessions (F1 0.60; next best 0.49) |
| **The most precise forecaster tested**, including the "repeat last second" baseline | 0.78 vs 0.74 precision |
| **Predicts when a player is about to stop**, which no repeat-the-last-thing rule can do | 69 % of burst ends predicted on development data (rule: 0 %) |
| **Works with limited information**: only 3 snapshots every 15 s | 82 % precision |
| **Learns fast** from a cold start | first correct forecast after 16 s; F1 ≈ 0.7 within 10 min |
| **Cheap enough for a game server** | 0.1–0.3 ms per update, under 1 % of a game tick |

<details>
<summary><b>How to read the numbers</b> (precision, recall, F1, bursts, persistence)</summary>

- **Precision.** When PP2 says "the player will break a block next second", how often is it right? This
  matters most for an opponent that *acts* on a prediction, because a wrong guess wastes a move.
- **Recall.** Of all the actions the player really made, how many did PP2 see coming?
- **F1.** One number that balances precision and recall (their harmonic mean). 1.0 is perfect.
- **Accuracy is misleading here.** In 70 to 87 % of seconds the player does nothing, so "always predict
  nothing" already scores 85 %. The results use precision, recall and F1 on the seconds where something
  happens.
- **Burst.** Actions come in runs: mining a vein, placing a wall. A burst *starts*, *continues* and *ends*.
- **Persistence baseline.** The classic sanity check for any forecast: "the next second will be the same as
  this one". It is hard to beat when actions come in bursts.
- **Dense / sparse.** Dense: the predictor sees the player every second. Sparse: only 3 snapshots per 15 s,
  without inventory or held items, closer to what a monster could really notice.
- **Holdout.** Sessions recorded *after* development finished and never used for tuning. This is the
  honest test.
</details>

---

## 1 · The problem

An opponent in the game (the *Echo* in the companion mod) has to answer three questions every second:

| Question | How far ahead | Answer |
|---|---|---|
| *What will the player do next?* | 1 s | `nothing · attack · break · place · use`, with a probability for each |
| *Where will they be?* | 5 s to 5 min | an 8×4×8-block area, probability and arrival time |
| *What are they working on?* | 15 s to 5 min | action sequences (e.g. *break → place → craft*) |

Three rules make this hard:

1. **Fair play.** The predictor may only use what the opponent can perceive.
2. **No pre-training.** It starts empty for every player and must become useful within minutes.
3. **Tight budget.** A Minecraft server tick is 50 ms, shared with the rest of the game.

## 2 · How it works

PP2 combines two parts:

- **A hand-built spatial reasoner** (from version 1). Fourteen techniques ("where are they looking?",
  "where did they enter this cave?", "where do they usually return?") propose places the player may go.
  Rules it learns on its own re-rank them. A flood-fill memory maps the rooms, caves and exits it has seen.
- **A small learning model for the next action** (new in version 2). A *random forest* is a vote among
  several decision trees. PP2 uses MOA's *Adaptive Random Forest*, which updates with every observation and
  replaces trees that stop working when the player changes what they are doing. It reads 11 cheap signals:
  speed, vertical movement, head turns, sprinting, sneaking and the last action.

```mermaid
flowchart LR
    S[What the opponent sees<br/>position · gaze · movement<br/>recent actions] --> F[11 simple signals]
    S --> O[Spatial reasoner<br/>14 techniques + learned rules]
    W[(Terrain it has seen)] --> FS[Flood-fill memory<br/>rooms · caves · exits]
    FS --> O
    F --> ARF[Adaptive Random Forest<br/>5 trees, learns every second]
    ARF -->|"80 % weight"| B[Blend the scores]
    O -->|"20 % weight"| B
    B --> J[JGOAP planner<br/>picks the most likely action]
    J -->|next 1 s| A[Next action]
    O -->|5 s to 5 min| V[Where they go · what they do]
    A -. "one second later: learn from what really happened" .-> ARF
```

<details>
<summary>Technical details</summary>

- **Test-then-train.** Each observation becomes an 11-dimensional instance. The forest first votes on it,
  then, once the next second has happened, trains on it with the action that actually followed. Training is
  skipped across observation gaps.
- **Decision.** For each of the five actions, the forest's probability is blended 80/20 with the spatial
  reasoner's own 1-second score. The blend becomes a cost, `−log p`, so likely actions are cheap, and
  JGOAP's A\* planner returns the cheapest. In the shipped setup JGOAP decides only the next-second action.
  Longer horizons use the spatial reasoner's top-ranked visit, sequence and activity directly.
- **Spatial reasoner.** Techniques such as `gaze`, `raycast`, `route`, `entrance`, `return`, `familiar` and
  `opening` propose destination cells. Rules learned online (conditions → outcome within *N* s,
  Brier-scored) and timed exit odds learned from `FloodSpace` rooms and caves re-rank them. The rule table is
  capped, so 30 % of it is a probation pool where new rules get tested before they compete with proven
  ones (see §4.6).
- **Gated challengers.** HMM, Bayesian-decay and cost-shaping variants can replace the shipped choice only
  when matured, paired feedback in the same session and horizon shows they win. The shipped predictor trains
  none of them.
</details>

## 3 · How it was tested

Recorded play sessions are replayed second by second, exactly as if the game were running. A prediction for
*h* seconds ahead is scored only once those *h* seconds have passed, and only then does the model learn from
it. Nothing from the future leaks in.

| | Development | Holdout (the honest test) |
|---|---|---|
| Sessions | 2 | 2, recorded later and checked to be different files |
| Every-second observations | 12 997 (≈ 3.6 h of play) | 2 207 (≈ 37 min) |
| Sparse observations | 2 607 | 444 |

All **20 designs** (PP2, its ancestors, single learners and variants) read the same stream in the same
pass, so differences come from the models and not from the data.

## 4 · Results

### 4.1 PP2 is the most accurate design on new players

![F1 by model and dataset](paper/figures/fig1_action_f1.png)

| Holdout, every second observed | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Always predict "nothing" | 0.852 | n/a | 0.00 | 0.00 |
| Version 1 rule system | 0.851 | 0.47 | 0.37 | 0.41 |
| Single decision tree (Hoeffding) | 0.851 | 0.47 | 0.37 | 0.41 |
| Hidden Markov model (Jahmm) | 0.891 | 0.72 | 0.37 | 0.49 |
| Tree + HMM + Bayes combined | 0.893 | 0.71 | 0.37 | 0.49 |
| Forest, faster tree growth | 0.883 | 0.63 | 0.40 | 0.49 |
| Forest, 22 action types | 0.879 | 0.60 | 0.38 | 0.46 |
| **PP2 (5-tree forest)** | **0.910** | **0.78** | **0.49** | **0.60** |

<img align="right" src="paper/figures/fig2_precision_recall.png" width="420" alt="Precision vs recall on holdout dense">

- **Clearly ahead on new players.** Every design makes real predictions, but PP2 leads by a wide margin:
  F1 0.60 against 0.49 for the next best, and 78 % of its predictions were right. (An earlier version of this
  table showed the simpler learners at zero. That was a bug, found and fixed in §4.6.)
- **It holds up with little information.** With only 3 snapshots per 15 s, PP2 kept **82 % precision**.
  Every other forest variant fell below 50 %.
- **Top in all four settings.** No design beats PP2's F1 on development or holdout data, dense or sparse.
  Three variants tie with it because they share its next-second model and differ only in longer forecasts.
  The closest real competitor is the fast-growing forest on development data with sparse observations
  (0.330 vs PP2's 0.334), and PP2 is far more precise there (66 % vs 50 %).

<br clear="right">

### 4.2 What PP2 learns that "repeat the last second" can't

"The next second will be the same as this one" is the classic baseline for any forecast. Because Minecraft
actions come in bursts, it is a strong one. It only exists when every second is observed, so it is compared
on dense data, on the four core actions.

![Persistence vs PP2](paper/figures/fig6_persistence.png)

| Every second observed | Precision: PP2 vs persistence | Recall | F1 |
|---|---:|---:|---:|
| Development | **0.72** vs 0.56 | 0.39 vs **0.56** | 0.51 vs **0.56** |
| Holdout | **0.78** vs 0.74 | 0.69 vs **0.74** | 0.73 vs **0.74** |

On the holdout sessions **PP2 matches persistence on F1 (0.73 vs 0.74) while being more precise**. Splitting
the seconds by what the player was doing shows why:

| Situation | Seconds (dev / holdout) | PP2 right | Persistence right |
|---|---:|---:|---:|
| **A burst ends** (player stops) | 1319 / 59 | **69 % / 27 %** | 0 % |
| A burst continues | 1829 / 172 | 67 % / 92 % | 100 % |
| Idle, stays idle | 8387 / 1912 | 100 % | 100 % |

- **PP2 has learned when a player is about to stop**: turning away, starting to walk, sprinting off.
  Persistence can never predict that, because it only repeats the last second. This is where PP2's higher
  precision comes from.
- **Its remaining gap is caution.** It sometimes calls a burst over while the player keeps going (33 % of
  continuing seconds on dev, 8 % on holdout). Calibrating that stop decision is the first roadmap item.
- **Next frontier: predicting when a burst starts.** Neither PP2 nor persistence sees the first action of a
  burst coming yet. For an opponent this is the most valuable prediction of all.
- Position is not compared with persistence. "Still in the same spot" and PP2's "will move into this new
  area" answer different questions, so neither comparison would be fair.

### 4.3 It learns fast

![Cumulative F1 from a cold start](paper/figures/fig5_learning_curve.png)

<p align="center"><img src="paper/figures/anim_learning.gif" width="640" alt="Animated learning curve"></p>

The model is created empty at minute 0 and learns as the player plays (one uninterrupted 88-minute session).

- **Useful within minutes.** Its first correct forecast came 16 seconds into the session, and it reached
  F1 ≈ 0.7 within 10 minutes.
- **It stays ahead of its ancestors.** From minute 10 on, PP2 is above the version 1 rule system and the
  single tree at every point, ending at 0.63 against 0.58–0.59. On this long, bursty session it tracks
  persistence within about 0.01 the whole way and ends level with it (0.63 vs 0.62).
- **The old curve told a different story.** In an earlier version of this figure the rule system and the
  single tree collapsed after minute 40, to 0.28 and 0.36. That looked like the player changing behaviour,
  but it was the rule-table freeze described in §4.6.

### 4.4 It is cheap

![Update time and cost per learner](paper/figures/fig3_cost.png)

- **No training phase.** One small update per observation: no batches, no GPU.
- **0.1–0.3 ms per update** on one CPU core on top of the shared spatial reasoner, depending on the
  dataset. That is under 1 % of a 50 ms server tick.
- The fancier forest variants cost more CPU than PP2 on three of the four datasets, and scored *lower* on
  all four.
- The left panel measures the benchmark build, which runs all 20 designs at once (4–7 ms per observation).
  The shipped predictor runs only PP2. Timings vary between runs on the same machine, so treat them as
  orders of magnitude.

### 4.5 Where the player will be

![Visit precision by horizon](paper/figures/fig4_horizons.png)

Place forecasts come from the spatial reasoner, which both versions share. They get *better* the further
ahead they look: from 6–20 % at 5 s to about 30–46 % at 2–5 minutes, because players return to familiar
places. The dotted line is the best that re-ranking the proposed places could reach. Closing that gap is on
the roadmap.

### 4.6 A bug the benchmark caught

Testing on more players showed the version 1 rule system going silent when a predictor ran for a long time.
Tracing it showed why. The rule table is capped at 8 192 rules and fills within the first two minutes of
play. After that, every clean-up deleted the newest rules first, because it kept the rules with the most
evidence and a brand-new rule has none. New rules were deleted before they were tested even once, so **the
learner effectively froze after two minutes**.

The fix is a **probation pool**. 30 % of the table is reserved for new rules, and every forecast window tests
up to 256 of them. When the pool is full, rules that lose to their simpler parent rule go first, then the
newest untested ones, so older candidates keep their place until they are judged. A pattern that keeps
happening is simply discovered again.

| Holdout, every second observed (F1) | Before | After |
|---|---:|---:|
| Version 1 rule system | 0.00 | **0.41** |
| Hidden Markov model | 0.00 | **0.49** |
| PP2 | 0.59 | **0.60** |

- **PP2 itself barely moves.** The rules feed only 20 % of its blend, and its forest never had the problem.
- **The baselines are now fair**, so PP2's lead is more convincing, not less.
- **No more reset per dimension.** On a third player's session with several portal trips, one predictor
  kept across dimensions used to leave the rules at F1 0.00. With probation they reach 0.40, slightly better
  than restarting at every portal (0.38).
- **No measurable slowdown.** The extra trials run inside the shared spatial reasoner. With all 20 designs
  running, the benchmark took 4–7 ms per observation after the fix, inside the range of earlier runs.
- **Place forecasts change in both directions.** On development data 5-minute visit precision rose from
  39 % to 46 %. On holdout, 30-second precision fell from 29 % to 18 %.

## 5 · Limitations

- **Small dataset.** Four sessions from a handful of players. The results are consistent, but more players
  are needed for strong statistical claims.
- **Simulated sight.** The sparse setting uses a fixed schedule as a stand-in for what a monster can see.
- **Long-term goals** (multi-step activities) are still weak and are not claimed as a result.

## 6 · Roadmap

- [ ] **Calibrate the stop decision.** Add a run-length signal so PP2 stops calling bursts over too early.
      That alone should close the small F1 gap to persistence.
- [ ] **Predict burst starts.** Use gaze, crosshair target and approach speed, which come *before* an
      action.
- [ ] **Better place forecasts.** Learn a re-ranker over the proposed places to move toward the ceiling.
- [ ] **Fair position baseline.** One position measure that both "stay put" and PP2 can be scored on.
- [ ] **Architecture cleanup.** Split `PlayerPredictor2` (≈ 525 lines) into `ActionModel`, `SpatialModel`
      and `ChallengerGate` behind one small interface, so designs are plug-ins rather than enum branches.
- [ ] **Agent-style coding workflow.** A single benchmark command plus CI that regenerates the results and
      figures. Coding agents (and people) can then propose a change and get a score in one step.
- [ ] **Unit tests** for the flood-fill memory, rule learning and the replay scorer.
- [ ] **More players.** 10+ holdout sessions with confidence intervals.
- [ ] **Calibration.** Reliability diagrams and online probability scaling.
- [ ] **Live wiring** into the Fabric mod, with latency measured in game.
- [ ] **Packaging** as a Gradle/Maven artifact with a documented public API.

## 7 · Reproduce

Requires JDK 21+ and Python 3 with `matplotlib`. Recordings are personal gameplay data and are not in this
repository. The numbers behind every figure are in [`paper/results/summary.json`](paper/results/summary.json).

```powershell
./run.ps1 -Smoke                                    # compile + flood-fill fixture test, no data needed
./run.ps1                                           # dev · dense  (recordings in data/recordings)
./run.ps1 -Observations sparse                      # dev · sparse
./run.ps1 -Mode holdout -Recordings a.jsonl,b.jsonl # holdout; refused if a file matches a dev recording
python paper/make_figures.py                        # figures, GIFs and paper/results/summary.json
```

Recorder `.jsonl` files go in `data/recordings/` (gitignored), or point `-RecordingDir` / `PP2_RECORDINGS`
elsewhere. If script execution is blocked, prefix each call with `powershell -ExecutionPolicy Bypass -File`.
Each run writes `build/<mode>/<observations>/{benchmark.json, timeline.json, dashboard.html}`. The dashboard
is an interactive report per design.

## 8 · Using the predictor

Create one `playerpredictor2.PlayerPredictor2` per player and dimension, and feed it `Sensors.Snapshot`
observations in order.

```java
var predictor = new PlayerPredictor2();
var view = predictor.observe(snapshot, world, /*blockBudget*/ 4096); // or observe(snapshot) without terrain
var next = predictor.predict(view, 1);    // next-second action + probabilities
var soon = predictor.predict(view, 60);   // likely area in 60 s, sequence, activity
```

`observe(snapshot, world, blockBudget)` turns on room, cave and enclosure detection, entry and exit learning,
and opening detection. The caller supplies a `FloodSpace.World` backed by terrain the opponent can
legitimately see. A cave fixture (`SpaceSmoke`) checks that a real flood-fill opening reaches the 60-second
forecast.

<details>
<summary>Reference: the 20 benchmark designs</summary>

- **PROTECTED.** PP2: the 5-tree MOA forest for next actions, plus version 1 visits, sequences and
  activities. This is what ships.
- **WIDE / RARE / FAST.** Forests over 22 action types: default settings, a bonus for rare actions, and faster
  tree growth (`-g 20`).
- **ACTIVITY_HMM / VISIT_BAYES / LONG_COST.** Challengers that replace the shipped choice only after proven
  wins in the same session and horizon.
- **ORIGINAL, JGOAP, MOA, JAHMM, BAYES, FULL, HMM2/4, DECAY2/10, COST_LIGHT/STRONG.** Version 1 and single
  learner variants, for comparison.

§4.1 scores against all 22 recorded event types, so events a design never predicts count as misses. §4.2
uses the four core actions every design can name. CPU totals include shared predictor updates, model updates
and decisions, and exclude report generation and scoring.
</details>

## License

[MIT](LICENSE). `run.ps1` downloads the dependencies at build time and does not ship them in this repository.
They keep their own licenses: JGOAP (MIT), Jahmm (BSD-3-Clause), MOA (GPL-3.0) and Gson (Apache-2.0).
Anyone distributing a build that bundles MOA must follow the GPL-3.0.
