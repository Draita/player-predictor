# Player Predictor

A lightweight model that learns a player's habits while they play and guesses what they will do next: their
next action one second ahead, and roughly where they will be over the next few minutes. It needs no training
data: it starts empty and updates every second (in ML terms, online learning). It is meant for game
characters that should anticipate the player instead of only reacting. The current version is called PP2
(Player Predictor 2).

<p align="center">
  <img src="docs/replay.gif" width="860" alt="Replay of a recorded session: player path with the 30-second visit forecast on the left, next-second action probabilities against real actions on the right">
  <br><sub>A recorded session replayed. Left: the player's path and the area PP2 expects them to visit within
  30 s. Right: PP2's chance of an action in the next second (blue) against real actions (black ticks). The
  single decision tree (orange) barely reacts.</sub>
</p>

## What it does

- It starts with no knowledge of the player and learns from them once per second while they play. There is
  no training phase.
- It only uses things a character in the world could plausibly notice: position, where the player looks, how they move and what
  they just did.
- **Next action** (nothing, attack, break, place, use): a 5-tree
  [Adaptive Random Forest](https://moa.cms.waikato.ac.nz/) reads 11 simple signals (speed, vertical movement,
  head turns, sprinting, sneaking, last action). Its scores are blended 80/20 with the older rule system, and
  the [JGOAP](https://github.com/fdefelici/jgoap) planner picks the most likely action.
- **Where they'll be** (5 s to 5 min ahead): hand-written techniques from version 1 ("where are they
  looking?", "which cave did they enter?", "where do they usually go back to?") propose areas. Rules the
  model learns while playing re-rank them, helped by a flood-fill memory of the rooms, caves and exits it has
  seen.

```mermaid
flowchart LR
    S[What it observes<br/>position · gaze · movement<br/>recent actions] --> F[11 simple signals]
    S --> O[Spatial techniques<br/>+ learned rules]
    W[(Terrain it has seen)] --> FS[Flood-fill memory<br/>rooms · caves · exits]
    FS --> O
    F --> ARF[Adaptive Random Forest<br/>5 trees, learns every second]
    ARF -->|"80 %"| B[Blend the scores]
    O -->|"20 %"| B
    B --> J[JGOAP planner<br/>picks the most likely action]
    J -->|next 1 s| A[Next action]
    O -->|5 s to 5 min| V[Where they go · what they do]
    A -. "one second later: learn from what really happened" .-> ARF
```

<details>
<summary>More detail</summary>

- **Test, then train.** The forest votes on each observation first. Once the next second has happened, it
  trains on that observation with the action that actually followed. Training is skipped across gaps in the
  data.
- **Picking an action.** Each of the five actions gets a blended probability, which becomes a cost (`−log p`).
  JGOAP's A\* planner returns the cheapest one. JGOAP only picks the next-second action. Longer forecasts use
  the top-ranked area, action sequence and activity directly.
- **Learned rules.** Rules have the form "these conditions → this outcome within *N* seconds" and are scored
  with the Brier score. The rule table has a size limit, so 30 % of it is reserved for new rules until they
  have been tested (see [the bug section](#a-bug-found-along-the-way)).
- **Other models.** HMM, Bayesian and cost-shaping variants can take over a forecast only after they have
  beaten the default in the same session. The default predictor doesn't train any of them.
</details>

## How it was tested

Recorded play sessions are replayed second by second, as if the game were running. A forecast for *h* seconds
ahead is only scored after those *h* seconds have passed, and only then does the model learn from it, so no
future information leaks in.

| | Development | Holdout |
|---|---|---|
| Sessions | 2 | 2, recorded after development and never used for tuning |
| Observed every second | 12 997 (≈ 3.6 h of play) | 2 207 (≈ 37 min) |
| Sparse (3 snapshots per 15 s) | 2 607 | 444 |

The sparse setting also hides the inventory and held item, which is closer to what a character in the world
would actually notice. PP2 runs alongside 19 other setups (the older version, a single decision tree, a hidden Markov model,
Bayesian counts, other forest settings) on the same data in the same pass.

**About the numbers.** In 70 to 87 % of seconds the player does nothing, so always guessing "nothing"
already gets about 85 % accuracy. That's why the results use **precision** (when it predicts an action, how often it's
right), **recall** (how many of the real actions it saw coming) and **F1**, which combines the two (1.0 is
perfect).

## Results

### Next action

![F1 by model and dataset](docs/action_f1.png)

| Holdout, every second observed | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Always guess "nothing" | 0.852 | n/a | 0.00 | 0.00 |
| Version 1 rule system | 0.851 | 0.47 | 0.37 | 0.41 |
| Single decision tree (Hoeffding) | 0.851 | 0.47 | 0.37 | 0.41 |
| Hidden Markov model (Jahmm) | 0.891 | 0.72 | 0.37 | 0.49 |
| Tree + HMM + Bayes combined | 0.893 | 0.71 | 0.37 | 0.49 |
| Forest, faster tree growth | 0.883 | 0.63 | 0.40 | 0.49 |
| Forest, 22 action types | 0.879 | 0.60 | 0.38 | 0.46 |
| **PP2** | **0.910** | **0.78** | **0.49** | **0.60** |

- PP2 has the highest F1 in all four settings. Three other setups tie with it because they use the same
  next-second model and only differ in longer forecasts. The closest real competitor is the fast-growing
  forest on development data with sparse observations: 0.330 against PP2's 0.334, at lower precision (50 %
  vs 66 %).
- With sparse observations on the holdout sessions, 82 % of PP2's action predictions were right. The 22-action
  and fast-growing forests stayed below 50 %.

<img align="right" src="docs/precision_recall.png" width="420" alt="Precision vs recall on holdout, every second observed">

### Compared with "repeat the last second"

The obvious baseline is to assume the player keeps doing whatever they did in the last second. Actions come
in bursts (digging a tunnel, building a wall), so this is hard to beat. It only works when every second is
observed, so this comparison uses that data and the four core actions.

| Every second observed | Precision: PP2 vs repeat | Recall | F1 |
|---|---:|---:|---:|
| Development | **0.72** vs 0.56 | 0.39 vs **0.56** | 0.51 vs **0.56** |
| Holdout | **0.78** vs 0.74 | 0.69 vs **0.74** | 0.73 vs **0.74** |

<br clear="right">

![PP2 vs repeating the last second](docs/persistence.png)

PP2 is more precise but slightly behind on F1. Splitting the seconds by situation shows where the
difference comes from:

| Situation | Seconds (dev / holdout) | PP2 right | Repeat right |
|---|---:|---:|---:|
| A burst ends (player stops) | 1319 / 59 | 69 % / 27 % | 0 % |
| A burst continues | 1829 / 172 | 67 % / 92 % | 100 % |
| Idle, stays idle | 8387 / 1912 | 100 % | 100 % |

- PP2 often sees a player is about to stop (turning away, starting to walk, sprinting off). Repeating the last
  second can never predict that.
- It also calls bursts over too early sometimes: 33 % of continuing seconds on development data and 8 % on
  holdout.
- Neither approach predicts when a burst starts yet, which is the most useful thing a game character could know.

### Learning speed

![Cumulative F1 from a cold start](docs/learning_curve.png)

<p align="center"><img src="docs/learning.gif" width="640" alt="Animated learning curve"></p>

This is one uninterrupted 88-minute session, with the model starting empty at minute 0. PP2's first correct
guess came after 16 seconds, and it reached F1 ≈ 0.7 within 10 minutes. After that it stays above the version
1 rule system and the single tree, ending at 0.63 against 0.58–0.59. On this session it is level with
"repeat the last second" the whole way (within about 0.01).

### Calibration

![Predicted vs observed chance of an action](docs/calibration.png)

PP2's curve stays closest to the diagonal: when it gives a 30 % chance of an action, one follows roughly
30 % of the time. It has the lowest Brier score (squared error of the probabilities, lower is better) and calibration error of the
models with a full probability output: 0.048 and 0.023 on holdout, against 0.063 and 0.039 for the hidden
Markov model and 0.094 and 0.091 for the version 1 rule system. The single decision tree is badly
overconfident (0.38 and 0.55). So the probabilities can be used directly as odds, not only the top pick.

### Cost

![Update time and cost per model](docs/cost.png)

PP2 adds 0.1–0.3 ms per update on one CPU core, on top of the shared spatial part, which is under 1 % of a
50 ms game tick (20 updates per second). The other forest settings cost more on three of the four datasets and scored lower on all
four. The left chart is the benchmark running all 20 setups at once (4–7 ms per observation). Timings vary
between runs on the same machine, so read them as rough numbers.

### Where the player will be

![Place forecast precision by horizon](docs/place_forecasts.png)

Place forecasts get better the further ahead they look: 6–20 % correct at 5 s, about 30–46 % at 2–5 minutes,
because players keep going back to familiar places. The dotted lines show what a perfect re-ranking of the
proposed areas would get, so there is a lot of room left.

![Where the player is h seconds later](docs/position.png)

These forecasts answer "which new area will they reach?", not "where will they be?". Scored on the second
question (is the player inside the predicted 8×4×8 area exactly *h* seconds later), simply assuming they stay
put wins clearly: 33–63 % on holdout and 2–37 % on development, against 0–4 % for PP2's top forecast, which by
design never picks the current area. A game character that wants the player's likely position should combine
the two: the current area most of the time, and PP2's forecast for where they head when they leave. Holdout
has few long-horizon trials (6 at 5 minutes), so those numbers are rough.

## A bug found along the way

While testing with more players, the version 1 rule system went quiet whenever one predictor ran for a long
time. The rule table holds at most 8 192 rules and fills up within about two minutes of play. When it was
full, the clean-up deleted the rules with the least evidence, and a brand-new rule has none. So new rules were
deleted before they were ever tested, and the rule system stopped learning after two minutes.

The fix reserves 30 % of the table for new rules and gives up to 256 of them a test in every forecast window.
When that space is full, rules that do worse than their simpler parent go first, then the newest untested
ones.

| Holdout, every second observed (F1) | Before | After |
|---|---:|---:|
| Version 1 rule system | 0.00 | 0.41 |
| Hidden Markov model | 0.00 | 0.49 |
| PP2 | 0.59 | 0.60 |

- PP2 itself barely changed: the rules only make up 20 % of its blend, and the forest never had the problem.
- The comparison models are fair now. Earlier versions of this README showed them never predicting anything,
  and blamed a dip in the learning curve on the player changing behaviour. Both were this bug.
- On a third player's session with several jumps between separate maps, keeping one predictor across maps
  used to leave the rules at F1 0.00. Now they reach 0.40, slightly better than starting fresh after every
  map change (0.38).
- It didn't make the benchmark measurably slower.
- Place forecasts changed in both directions: 5-minute precision on development data went from 39 % to 46 %,
  and 30-second precision on holdout went from 29 % to 18 %.

## Limitations

- Only four sessions from a few players, plus two more players tested informally. That's enough to see a
  pattern but not for strong claims.
- The sparse setting is a fixed schedule, not real line of sight.
- Predicting longer-term goals (multi-step activities) still doesn't work well.
- Two ideas for the burst weak spot were tried and didn't help: a signal for how long the current burst has
  run (changes within noise), and gaze or crosshair signals for burst starts. The recordings don't contain the
  crosshair target and gaze is reconstructed from the look angles, so the second idea can't be tested properly
  yet. The forest's results also shift by 0.01–0.04 F1 when the signal set changes at all, so small
  improvements need several runs with different random seeds to show up.

## TODO

- [ ] Stop calling bursts over too early. A burst-length signal didn't help (see Limitations).
- [ ] Record the crosshair target, then retry predicting burst starts from it and approach speed.
- [ ] Average the benchmark over several random seeds, so small model changes can be measured.
- [ ] Learn a better re-ranker for place forecasts, with the current area as one of the candidates.
- [x] Score place forecasts and "stays put" on the same measure.
- [x] Split the code into a small library (`src/main`) and the benchmark with its experiment models (`src/bench`).
- [x] One command for all benchmarks and figures (`./run.ps1 -All`), and CI that builds, tests and runs the
      self-test. CI can't run the benchmark itself because the recordings are private.
- [x] Unit tests for the flood-fill memory, rule learning and the replay scorer.
- [x] Check how well the probabilities are calibrated.
- [x] Package it as a Gradle/Maven library (JitPack).
- [ ] Record more players.
- [ ] Run it inside a live game and measure latency.

## Download

Get the jar from the [latest release](https://github.com/Draita/player-predictor/releases/latest):
[`player-predictor-3.0.0.jar`](https://github.com/Draita/player-predictor/releases/latest/download/player-predictor-3.0.0.jar)
(Java 21+). It contains the predictor with JGOAP built in. The only other jar it needs on the classpath is
[MOA 2019.05.0](https://repo.maven.apache.org/maven2/nz/ac/waikato/cms/moa/moa/2019.05.0/moa-2019.05.0.jar)
(GPL-3.0). Or add it with Gradle through [JitPack](https://jitpack.io/#Draita/player-predictor), which pulls
in MOA automatically:

```groovy
repositories { maven { url 'https://jitpack.io' } }
dependencies { implementation 'com.github.Draita:player-predictor:v3.0.0' }
```

**Adding it to your own game or mod:** see the [integration guide](docs/USAGE.md). It covers what to feed it
every second, how to read the forecasts, optional terrain awareness, and includes a full example.

## Running it

Needs JDK 21+ and Python 3 with `matplotlib`. The library itself builds with Gradle:
`./gradlew build` compiles it and runs the unit tests. The recordings are personal gameplay data, so they aren't in
this repository. The numbers behind the figures are in [`docs/results.json`](docs/results.json).

```powershell
./run.ps1 -Test                                     # unit tests (same as ./gradlew test)
./run.ps1 -All -Holdout a.jsonl,b.jsonl             # all four benchmarks, then the figures
./run.ps1                                           # development data, every second observed
./run.ps1 -Observations sparse                      # development data, sparse
./run.ps1 -Mode holdout -Recordings a.jsonl,b.jsonl # holdout; refused if a file matches a dev recording
python scripts/make_figures.py                      # figures, GIFs and docs/results.json
```

Recorder `.jsonl` files go in `data/recordings/` (gitignored), or point `-RecordingDir` / `PP2_RECORDINGS`
somewhere else. If script execution is blocked, prefix each call with
`powershell -ExecutionPolicy Bypass -File`. Each run writes
`build/<mode>/<observations>/{benchmark.json, timeline.json, dashboard.html}`; the dashboard is an
interactive report per setup. `-Continuous` keeps one predictor across map changes, and
`-Pretrain <recording>` trains on another recording first.

## Using it in code

The [integration guide](docs/USAGE.md) has the full details. In short: create one
`playerpredictor.PlayerPredictor` per player and map, and feed it a `Snapshot` every second.

```java
var predictor = new PlayerPredictor();
var view = predictor.observe(snapshot, world, /*blockBudget*/ 4096); // or observe(snapshot) without terrain
var next = predictor.predict(view, 1);    // next-second action + probabilities
var soon = predictor.predict(view, 60);   // likely area in 60 s, sequence, activity
```

`observe(snapshot, world, blockBudget)` turns on room, cave and exit detection. The caller supplies a
`FloodSpace.World` backed only by terrain the character could see.

### Code layout

| Where | What |
|---|---|
| `src/main/java/playerpredictor/` | The library: `PlayerPredictor` (the public class and its result types), `ActionModel` (next-second forest and the JGOAP pick), `RuleLearner` (learned rules and place forecasts), `PlaceTechniques` (hand-written place guesses), `FloodSpace` (room, cave and exit detection), `NumericFacts`, `Snapshot` |
| `src/bench/java/playerpredictor/` | The replay benchmark (`Benchmark`) and the comparison models (`Challengers`: HMMs, Bayes, other forests). Not part of the jar |
| `src/test/java/playerpredictor/` | Unit tests |
| `scripts/make_figures.py` | Figures and `docs/results.json` from benchmark output |

<details>
<summary>The 20 setups in the benchmark</summary>

- **PROTECTED**: PP2, the forest for next actions plus version 1 place, sequence and activity forecasts. This
  is the default.
- **WIDE / RARE / FAST**: forests over 22 action types with default settings, a bonus for rare actions, and
  faster tree growth (`-g 20`).
- **ACTIVITY_HMM / VISIT_BAYES / LONG_COST**: challengers that only take over after beating the default in the
  same session.
- **ORIGINAL, JGOAP, MOA, JAHMM, BAYES, FULL, HMM2/4, DECAY2/10, COST_LIGHT/STRONG**: version 1 and single-model
  variants, for comparison.

The main results table counts all 22 recorded event types, so events a setup never predicts count as misses.
The "repeat the last second" comparison uses the four core actions every setup can name. CPU totals include
the shared predictor, model updates and decisions, but not report generation or scoring.
</details>

## License

[MIT](LICENSE). `run.ps1` downloads the dependencies at build time; they aren't included here and keep their
own licenses: JGOAP (MIT), Jahmm (BSD-3-Clause), MOA (GPL-3.0) and Gson (Apache-2.0). Anyone distributing a
build that bundles MOA has to follow the GPL-3.0.
