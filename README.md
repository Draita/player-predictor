# Minecraft Player Predictor

**Online, per-player action forecasting for a Minecraft opponent.** The model is called PP2 (Player Predictor 2) below.

![Java 21](https://img.shields.io/badge/Java-21-2a78d6) ![Online learning](https://img.shields.io/badge/learning-online%20%C2%B7%20cold%20start-1baf7a) ![License: MIT](https://img.shields.io/badge/license-MIT-a8a7a2)

<p align="center">
  <img src="paper/figures/anim_forecast.gif" width="860" alt="Replay of a recorded session: player path with the 30-second visit forecast on the left, next-second action probabilities against real actions on the right">
</p>

> **TL;DR.** PP2 learns a single player's habits *while they play*, starting from nothing, and predicts their
> next action and where they will be in the next 5 s to 5 min. On two held-out sessions it caught **47 % of
> real actions at 79 % precision** (F1 0.59). The best alternative learner tested scored F1 0.49. The simpler
> online learners never predicted an action at all. The learning step costs **~0.36 ms per observation** on one
> CPU core. The honest caveat: a plain *persistence* baseline ("repeat the last second") still edges PP2 on
> F1 when every second is observed. PP2's advantage is precision.

---

## Abstract

Game AI that hunts or helps a player is more convincing when it anticipates the player rather than reacting
to them. This project forecasts a Minecraft player's behaviour from what an in-world opponent can actually
sense: position, gaze, movement, recent actions, and terrain the opponent has seen. There is no offline
training set. Every player is different, so the model starts empty for each player and learns online, one
observation per second.

PP2 has two parts. The first is a hand-built spatial reasoner: 14 forecasting techniques, rules it learns
on its own, and a flood-fill room and cave memory. The second is a small **Adaptive Random Forest** (5
Hoeffding trees, via MOA) that predicts the immediate action from 11 cheap features. All twenty candidate
designs were replayed side by side on recorded sessions. In development and holdout replays, with full
(dense) and restricted (sparse) observations, the forest matched or beat every alternative learner. It led
clearly on the unseen holdout sessions, and kept its precision when the observer sees only 3 frames every
15 s. Against a persistence baseline it is more precise (0.79 vs 0.74) but slightly lower on F1 (0.72 vs
0.74). That result points to the next improvement: fuse the two.

## 1 · Problem

The opponent (the *Echo* in the companion mod) must answer two questions every second:

| Question | Horizon | Output |
|---|---|---|
| *What will the player do next?* | 1 s | one of `none · attack · break · place · use` with probabilities |
| *Where will they be?* | 5, 15, 30, 60, 120, 300 s | an 8×4×8-block cell, probability and ETA |
| *What are they doing?* | 15 to 300 s | action sequences and activities (e.g. *break → place → craft*) |

There are three constraints:

1. **Fairness.** Only what the opponent can perceive goes in. The sparse setting hides inventory, held items
   and unseen events.
2. **Cold start.** No pre-training. The model has to become useful within minutes of play.
3. **Budget.** A Minecraft server tick is 50 ms. Prediction shares that time with everything else in the game.

## 2 · Method

```mermaid
flowchart LR
    S[Sensors.Snapshot<br/>pose · gaze · raycast<br/>recent actions] --> F[11 features<br/>speed · vertical · yaw/pitch Δ<br/>sprint · sneak · last action]
    S --> O[Spatial reasoner<br/>14 techniques + learned rules]
    W[(Observed terrain)] --> FS[FloodSpace<br/>rooms · caves · exits]
    FS --> O
    F --> ARF[Adaptive Random Forest<br/>5 Hoeffding trees, online]
    ARF -->|next 1 s| A[Action forecast]
    O -->|5 s to 5 min| V[Visit · sequence · activity]
    A --> P[PlayerPredictor2.predict]
    V --> P
    P -. "matured outcome (feedback)" .-> ARF
    P -. feedback .-> O
```

- **Spatial reasoner (from v1).** Techniques such as `gaze`, `raycast`, `route`, `entrance`, `return`,
  `familiar` and `opening` each propose destination cells. Rules learned online (conditions → outcome within
  *N* s, Brier-scored) and timed exit odds learned from rooms and caves found by `FloodSpace` re-rank them.
- **Immediate action (new in v2).** Each observation becomes an 11-dimensional instance. The forest is trained
  on the *previous* instance labelled with the action that followed it (test-then-train), then votes on the
  current one. MOA's ARF handles concept drift itself, which helps when a player switches from mining to
  building.
- **Gated challengers.** HMM, Bayesian-decay and cost-shaping variants can replace the protected choice only
  when mature, paired feedback in the same session and horizon shows they win. The shipped predictor runs the
  protected setup and trains nothing experimental.

## 3 · Experimental setup

| | Development | Holdout |
|---|---|---|
| Sessions | 2 (`dev-A`, `dev-B`) | 2 recorded later (`holdout-A`, `holdout-B`), hash-checked to differ from dev |
| Dense observations | 12 997 (≈ 3.6 h of play) | 2 207 (≈ 37 min) |
| Sparse observations | 2 607 | 444 |

- **Replay protocol.** Each recording is replayed chronologically. A forecast made at second *t* for horizon
  *h* is scored only when *t + h* is reached, and only then does feedback reach the learner. Nothing from the
  future leaks into a prediction.
- **Paired arms.** All 20 designs read the same observation stream in the same pass, so every difference
  comes from the model and not from the data.
- **Dense** observes every second. **Sparse** shows 3 observations per 15 s and strips inventory and item
  metadata. Truth is always scored on the dense stream.
- **Metrics.** "No action" is the norm (70 to 87 % of seconds), so accuracy mostly rewards predicting nothing.
  The headline metric is precision, recall and **F1 on the seconds where something happens**. §4.1 scores
  against all 22 recorded event families, so events a model never predicts (screens, crafting, ...) count as
  misses. The persistence comparison (§4.4) uses the four core actions that every model can name.

## 4 · Results

### 4.1 Next-second action

![F1 by model and dataset](paper/figures/fig1_action_f1.png)

| Holdout · dense | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Always "none" (majority) | 0.852 | n/a | 0.00 | 0.00 |
| Rule/technique baseline (v1) | 0.852 | n/a | 0.00 | 0.00 |
| Hoeffding tree (single) | 0.852 | n/a | 0.00 | 0.00 |
| HMM (Jahmm) | 0.852 | n/a | 0.00 | 0.00 |
| Tree + HMM + Bayes | 0.864 | 0.53 | 0.12 | 0.20 |
| ARF, fast splits | 0.883 | 0.63 | 0.40 | 0.49 |
| ARF, 22-action label space | 0.879 | 0.60 | 0.38 | 0.46 |
| **PP2 (5-tree ARF)** | **0.908** | **0.79** | **0.47** | **0.59** |

<img align="right" src="paper/figures/fig2_precision_recall.png" width="420" alt="Precision vs recall on holdout dense">

- On unseen sessions the single tree, the HMM and the v1 rule system all fell back to always predicting
  "none". Only the forests committed to predictions, and the protected forest was the most precise of them.
- With **sparse** observations (holdout), PP2 kept 82 % precision and 46 % recall. Every other
  forest variant fell below 50 % precision.
- On development data the 22-action forest tied PP2 on F1 (0.43), but at lower precision (0.67 vs 0.72).
  Its wider label space did not carry over to the holdout sessions.

<br clear="right">

### 4.2 Where the player will be

![Visit precision by horizon](paper/figures/fig4_horizons.png)

Visit forecasts come from the spatial reasoner, which v1 and v2 share. The dotted *ceiling* is the share of
forecasts where *any* candidate cell was visited, the best that re-ranking alone could reach. Precision rises
with the horizon, from 0.06–0.21 at 5 s to about 0.3–0.4 at 2–5 min. Players return to familiar places, so
long horizons are easier than they look. The gap to the ceiling is the most obvious target for future work.

### 4.3 How fast it learns

![Cumulative F1 from a cold start](paper/figures/fig5_learning_curve.png)

<p align="center"><img src="paper/figures/anim_learning.gif" width="640" alt="Animated learning curve"></p>

The curve follows one uninterrupted 88-minute segment of `dev-B`. The predictor is created empty at minute 0.
Every model is scored test-then-train, so each point is honest online performance.

- **Useful within minutes.** PP2's first correct action forecast came after 117 s of play on `dev-A`. On the
  segment above it reached F1 ≈ 0.7 within 10 minutes.
- **Drift is where the forest pays off.** For the first ~40 minutes the player's actions come in long runs,
  and every model (rule baseline included) does about as well as repeating the last second. Around minute 40
  the player's behaviour changes. The rule baseline and the single Hoeffding tree drop to F1 0.28 and 0.36,
  and the tree only recovers after minute 70. PP2 stays near 0.6. ARF's per-tree drift detectors replace
  stale trees instead of waiting for one tree to re-split.

### 4.4 The persistence baseline

The standard check for any forecaster is *persistence*: assume the next moment repeats the current one. It
applies only where the observer actually sees "the current one". That means **dense** observations: in sparse
mode the previous second is usually unobserved, so persistence is not defined there. It is scored on the four
core actions (`attack · break · place · use`) and on the exact 8-block cell 30 s later.

![Persistence vs PP2](paper/figures/fig6_persistence.png)

| Dense observations | Persistence F1 | PP2 F1 | PP2 precision vs persistence | Stay-put cell @30 s | PP2 cell @30 s |
|---|---:|---:|---:|---:|---:|
| Development | **0.56** | 0.48 | **0.72** vs 0.56 | **14 %** | 10 % |
| Holdout | **0.74** | 0.72 | **0.79** vs 0.74 | **44 %** | 5 % |

- **Persistence is a strong baseline here, and it wins on F1.** Minecraft actions come in bursts (mining a
  vein, placing a wall), so "same as last second" is often right. PP2 is the more *precise* forecaster. When
  it commits, it is right more often, which matters for an opponent that acts on a forecast. But it misses
  bursts that persistence catches for free.
- **For position, PP2 answers a different question.** Its visit forecast names a cell the player will move
  *to* (the current cell is excluded by design), and it is scored on "visited within 30 s". Persistence wins
  on "exact cell after 30 s" because players often stand still. A real opponent needs both, so the roadmap
  adds a stay-put candidate and a persistence prior.
- The single tree, the HMM and the rule baseline score 0 on holdout because they never commit to an action.
  Persistence beats all three by a wide margin.

### 4.5 What it costs

![Update time and cost per learner](paper/figures/fig3_cost.png)

- **Training is incremental.** One `trainOnInstance` and one vote per observation. There are no epochs, no
  batches and no GPU.
- On holdout · dense, the forest adds **0.36 ms per observation** on top of the shared spatial reasoner. That
  is under 1 % of a 50 ms server tick at one forecast per second.
- The left panel is the *benchmark* build, which runs all 20 arms and the flood-fill memory at once
  (15–37 ms per observation). The shipped predictor runs only the protected arm.
- The extra forests (fast splits, 22 actions) cost more CPU than PP2 *and* scored lower.

## 5 · Limitations

- **Small data.** Four sessions from a handful of players. The holdout gap is consistent but not
  statistically strong, and the confidence intervals are wide.
- **Recorder proxies.** The sparse setting uses scheduled visibility as a stand-in for line of sight. The
  recordings contain no monster pose or terrain block map.
- **Activity forecasts** (multi-step goals) are still weak (precision ≈ 0 at 60 s on holdout), so they are
  reported but not claimed as a result.

## 6 · Roadmap / TODO

- [ ] **Beat persistence.** Add "repeat last action" as an explicit vote and a run-length feature, so the
      forest learns *when a burst ends* instead of competing with persistence. Add a stay-put candidate to
      visit forecasts.
- [ ] **Architecture cleanup.** Split `PlayerPredictor2` (≈ 525 lines) into `ActionModel`, `SpatialModel`
      and `ChallengerGate` behind one small interface, so arms are plug-ins rather than enum branches.
- [ ] **Agent-style coding workflow.** Add a scripted benchmark target (`run.ps1 -All`) and CI that
      regenerates `paper/results/summary.json` and the figures. Then coding agents (and people) can propose a
      change, run it and get a pass/fail score in one command.
- [ ] **Unit tests.** Golden-file tests for `FloodSpace`, rule learning and the replay scorer, so a refactor
      cannot quietly change results.
- [ ] **More players.** Collect 10+ holdout sessions from different players and report bootstrap
      confidence intervals.
- [ ] **Close the visit gap.** Learn a re-ranker over the candidate cells (pairwise ARF or a contextual
      bandit) to move visit precision toward the ceiling.
- [ ] **Calibration.** Report reliability diagrams, and apply online Platt or isotonic scaling to the forest's votes.
- [ ] **Live wiring.** Feed `observe(snapshot, world, budget)` from the Fabric mod and measure latency in
      game, not just in replay.
- [ ] **Packaging.** Publish as a Gradle/Maven artifact with a short Javadoc'd public API.

## 7 · Reproduce

Requires JDK 21+ and Python 3 with `matplotlib`. Recordings are personal gameplay data and are not in this
repository. The aggregated results used for every figure are in [`paper/results/summary.json`](paper/results/summary.json).

```powershell
./run.ps1 -Smoke                                    # compile + flood-fill fixture test, no data needed
./run.ps1                                           # dev · dense  (recordings in data/recordings)
./run.ps1 -Observations sparse                      # dev · sparse
./run.ps1 -Mode holdout -Recordings a.jsonl,b.jsonl # holdout; refused if a file matches a dev recording
python paper/make_figures.py                        # figures, GIFs and paper/results/summary.json
```

Recorder `.jsonl` files go in `data/recordings/` (gitignored), or point `-RecordingDir` / `PP2_RECORDINGS`
elsewhere. If script execution is blocked, prefix each call with `powershell -ExecutionPolicy Bypass -File`.

The runner fetches pinned JGOAP (MIT), Jahmm (BSD-3-Clause), MOA (GPL-3.0) and Gson (Apache-2.0). Each run
writes `build/<mode>/<observations>/{benchmark.json, timeline.json, dashboard.html}`. The dashboard is an
interactive per-arm report.

## 8 · Using the predictor

Create one `playerpredictor2.PlayerPredictor2` per player and dimension, and feed it chronological
`Sensors.Snapshot` observations.

```java
var predictor = new PlayerPredictor2();
var view = predictor.observe(snapshot, world, /*blockBudget*/ 4096); // or observe(snapshot) without terrain
var next = predictor.predict(view, 1);    // next-second action + probabilities
var soon = predictor.predict(view, 60);   // likely cell in 60 s, sequence, activity
```

`observe(snapshot, world, blockBudget)` turns on room, cave and roofless-enclosure detection, entry and exit
learning, and opening detection. The caller supplies a `FloodSpace.World` backed by terrain the opponent can
legitimately see. A cave fixture (`SpaceSmoke`) checks that a real flood-fill opening reaches the 60-second
forecast.

<details>
<summary>Benchmark arm reference</summary>

- **PROTECTED.** 5-tree MOA ARF for immediate actions, plus the v1 visits, sequences and activities. This is
  what ships.
- **WIDE / RARE / FAST.** ARF over the 22 recorder and Fabric event families: unchanged settings, a guarded
  rare-event bonus, and a shorter split grace period (`-g 20`).
- **ACTIVITY_HMM / VISIT_BAYES / LONG_COST.** Gated challengers. Each replaces the protected choice only
  after mature paired wins in the same session and horizon.
- **ORIGINAL, JGOAP, MOA, JAHMM, BAYES, FULL, HMM2/4, DECAY2/10, COST_LIGHT/STRONG.** Ablations of v1
  techniques and single learners.

CPU totals include shared predictor updates, enabled model updates and scored decisions, and exclude report
generation and scoring. Per-action AP is one-vs-rest. Brier and ECE use each named action's score.
</details>

## License

[MIT](LICENSE). `run.ps1` downloads the dependencies at build time and does not ship them in this repository.
They keep their own licenses: JGOAP (MIT), Jahmm (BSD-3-Clause), MOA (GPL-3.0) and Gson (Apache-2.0).
Anyone distributing a build that bundles MOA must follow the GPL-3.0.
