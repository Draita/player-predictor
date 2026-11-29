# Player Predictor 2

Standalone Java 21 predictor and offline benchmark. The original predictor sources, observation contract, spatial candidates, numeric facts, learned rules, action sequences and flood-fill engine are copied here. The old predictor folder is unnecessary for building or running this project. Recorder input defaults to the two development files under `last-native/data/recordings`.

```powershell
rtk proxy powershell -NoProfile -ExecutionPolicy Bypass -File player-predictor-2/run.ps1 -Smoke
rtk proxy powershell -NoProfile -ExecutionPolicy Bypass -File player-predictor-2/run.ps1
rtk proxy powershell -NoProfile -ExecutionPolicy Bypass -File player-predictor-2/run.ps1 -Observations sparse
```

Set `JAVA_HOME` to a JDK 21 installation. The runner fetches JGOAP (MIT), Jahmm (BSD-3-Clause), MOA (GPL-3.0) and Gson (Apache-2.0). Holdout replay takes explicit `-Mode holdout -Recordings $paths` arguments. Reports are under `build/<mode>/<observations>/dashboard.html` and `benchmark.json`.

## Predictor API

Create one `playerpredictor2.PlayerPredictor2` per player and dimension. Pass chronological `Sensors.Snapshot` observations. Use `observe(snapshot, world, blockBudget)` to enable room, cave, roofless enclosure, entry/exit learning, obstruction and opening detection. The caller supplies a `FloodSpace.World` backed by terrain it can legitimately see. Opening candidates and learned exit timing enter the original spatial forecast. `observe(snapshot)` handles recordings without block data. `predict(view, seconds)` returns the protected forecast. The included cave fixture checks that a real flood-fill opening reaches the 60-second forecast.

## Replay

- Protected baseline keeps five-tree MOA ARF for immediate actions and original visits, sequences and activities. Expanded ARF tests the recorder and Fabric event families, with typed targets grouped by action prefix. Eligible labels are the first supported event in the coming second. The old four-action accuracy remains in JSON as `legacyActionHits`.
- Expanded variants test unchanged ARF settings, a guarded rare-event decision bonus, and a shorter tree split grace period. Longer trials test HMM and Bayesian decay independently for visits and activities, plus horizon-scaled duration and ETA costs. These can replace the original choice only when mature paired feedback in the same session and horizon clears the gate. Counters also expose raw challenger wins and losses. The public predictor runs the protected setup without training experimental models.
- Dense replay observes every second and scores from half-second recorder samples. Sparse replay exposes three observations per 15 seconds and hides inventory, held-item metadata and unseen events. The scored truth remains dense. MOA trains immediate action only across consecutive observations. Sparse replay uses scheduled visibility as a proxy for monster sensing. It contains no monster pose, line-of-sight, terrain block map or independently confirmed player identities.
- CPU totals include shared predictor updates, enabled model updates and scored decisions. Timing excludes report generation and scoring. Per-action AP is one-vs-rest, and Brier and ECE use each named action's score. Long-horizon metrics distinguish a visit from the endpoint and learning curves count matured forecasts.

The world-aware API has a fixture test. Live Fabric wiring is outside this project. Hunting GOAP stays in the original mod.

The fresh holdout files were the November 28 04:41 and 05:08 recorder sessions. On dense holdout, protected ARF had 154 correct named actions from 196 issued forecasts. Expanded ARF had 123 from 205. The rare-event and faster-split variants had 126 from 219 and 131 from 208. Under sparse observations, protected ARF had 27 from 33 and led all three variants on precision and recall. The experimental arms remain selectable in the benchmark.

The prior 09:41 and 13:47 sessions were replayed separately as an audit. Protected ARF reproduced the 242 correct forecasts as 207 breaks plus 35 placements in the 09:41 recording. The 13:47 recording had 31 legacy action windows versus 465 in 09:41. It had only two break windows, two placement windows and 23 use windows. This audit uses the prior recordings and is separate from final validation.
