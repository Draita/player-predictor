# Using Player Predictor in your game

This guide shows how to plug PP2 into a game or mod so a character can react to what a player is about to do.
The library has no engine dependency. Every second you hand it what the player did, and it hands back
forecasts.

## 1. Add the jar

Download [`player-predictor-2.1.0.jar`](https://github.com/Draita/player-predictor/releases/latest) and
[MOA 2019.05.0](https://repo.maven.apache.org/maven2/nz/ac/waikato/cms/moa/moa/2019.05.0/moa-2019.05.0.jar).
Both need to be on the classpath at runtime. Java 21 or newer is required. Gson is only used by the benchmark,
so you don't need it.

Gradle, through [JitPack](https://jitpack.io/#Draita/player-predictor) (pulls in MOA automatically):

```groovy
repositories { mavenCentral(); maven { url 'https://jitpack.io' } }
dependencies { implementation 'com.github.Draita:player-predictor:v2.1.0' }
```

Or with the downloaded jar:

```groovy
dependencies {
    implementation files('libs/player-predictor-2.1.0.jar')
    implementation 'nz.ac.waikato.cms.moa:moa:2019.05.0'
}
```

If your platform bundles dependencies into one file (a shaded or "fat" mod jar), MOA's GPL-3.0 then applies to
what you distribute. The other option is to have players install MOA separately.

## 2. The loop

```java
var predictor = new PlayerPredictor2();          // one per player, per map
// every 20 ticks (once per second):
var view = predictor.observe(snapshot);          // learn from what just happened
var next = predictor.predict(view, 1);           // next-second action
var soon = predictor.predict(view, 30);          // where they'll be in 30 s
```

Rules:

- **One predictor per player and per map.** Positions from two different maps mean nothing to each other.
  When a player changes map, start a new predictor or keep one per map. Predictors don't share anything.
- **Observe once per second.** Ticks are game ticks at 20 per second. The action model only trains on frames
  exactly 20 ticks apart, so a skipped second just means one missed lesson.
- **Ticks must keep increasing.** A tick that is the same as or earlier than the last one throws
  `IllegalArgumentException("Ticks must increase")`. If you restore a saved game, keep counting from where you left off.
- **One thread per predictor.** It isn't thread-safe. Call it from the thread that owns the player, or guard
  it yourself.
- **Memory only.** Nothing is saved to disk. A new predictor starts knowing nothing and learns again within a
  few minutes. In testing, F1 reached about 0.7 after 10 minutes.

## 3. Building a snapshot

```java
new Sensors.Snapshot(tick, x, y, z, facts, inventory, actions, gaze, raycast)
```

| Field | What to pass |
|---|---|
| `tick` | Game tick (20 per second), always increasing |
| `x, y, z` | Player's block position (whole numbers, y is up) |
| `facts` | `Map<String,String>`, see below |
| `inventory` | `Map<String,Integer>` of item name → count. `Map.of()` is fine |
| `actions` | What the player did during the last second, see below |
| `gaze` | The cell the player is looking toward, or `null` |
| `raycast` | The first solid cell under the crosshair, or `null` |

**Facts.** These four drive the next-action model:

| Key | Value |
|---|---|
| `raw.yaw` | Horizontal look angle in degrees |
| `raw.pitch` | Vertical look angle in degrees |
| `sprinting` | `"true"` / `"false"` |
| `sneaking` | `"true"` / `"false"` (crouching, moving slowly) |

You can add other facts with a few possible values, such as `in_water=true` or `weather=rain`. The rule
learner tries them as conditions ("when `in_water=true`, they go back home within 60 s") and keeps the ones
that turn out useful. Keys starting with `raw.` are never used as conditions, so use that prefix for
continuous numbers like `raw.health`. Item names in `inventory` also become conditions, and an item
appearing or disappearing is something the rule learner can forecast.

**Actions.** Use these names for the four actions the model predicts:

| Name | Meaning in your game |
|---|---|
| `attack` | Hits a creature or character |
| `break` | Destroys or digs out part of the world |
| `place` | Builds or puts something into the world |
| `use` | Uses an item or interacts with something |

Pass every event of the second, for example `List.of("break", "break")`. Other event names (`craft`,
`open.storage`, anything that fits your game) are allowed. The next-action model ignores them, but the rule
learner uses them as conditions and learns to forecast them in `sequence()` and `activity()`. An empty list
means the player did nothing.

Only pass what a character in the world could plausibly know. The point is a character that reads the
player, not one that cheats.

## 4. Reading the forecast

`predict(view, seconds)` returns a `Forecast`. Use one of the trained horizons: **1, 5, 15, 30, 60, 120 or
300** seconds.

| Field | Meaning |
|---|---|
| `action()` | Most likely next-second action: `"none"`, `"action:attack"`, `"action:break"`, `"action:place"` or `"action:use"` |
| `actionProbabilities()` | Chances for those five, in that order |
| `visit()` | Most likely area within `seconds`, or `null` |
| `sequence()` | Likely next actions as a `Plan`, or `null` |
| `activity()` | Likely longer activity as a `Plan`, or `null` |

`visit()` is a `Prediction`:

- `destination()` is the corner of an 8 × 4 × 8 area.
- `probability()` is how likely the player is to be there within the horizon.
- `etaSeconds()` is the expected arrival time.
- `technique()` says which method proposed it: `gaze`, `return`, `familiar`, `opening` and others.
- `support()` is how many past cases back it up. Treat low numbers with caution.

The action model and place forecasts are not certain. Next-second actions were right 78 % of the time when
predicted on unseen sessions. Place forecasts were right 6–46 % of the time, depending on the horizon. Use
them as hints that change a character's odds, not as triggers it must follow.

## 5. Optional: terrain awareness

Pass a view of the world to also get forecasts about rooms, caves and exits ("they'll leave through that
tunnel"):

```java
var view = predictor.observe(snapshot, world, 4096);   // 4096 = cells the flood fill may inspect per call
```

`world` implements `FloodSpace.World`:

```java
public interface World {
    boolean solid(int x, int y, int z);
    boolean liquid(int x, int y, int z);
    boolean climbable(int x, int y, int z);    // ladders, vines
    int door(int x, int y, int z);             // 0 = none
    boolean glass(int x, int y, int z);        // see-through but solid
    double breakSeconds(int x, int y, int z);  // how long it takes to dig through
    default int sky(int x, int y, int z) { return UNKNOWN; }  // COVER, DIRECT or UNKNOWN
    default boolean loaded(int x, int z) { return true; }
}
```

Only report terrain the character could have seen, and return `solid = true` for anything unknown. `SpaceSmoke`
in the source has a complete small example.

## 6. Ideas for using it

- Ambush or flee when `actionProbabilities()[1]` (attack) rises.
- Get out of the way of a player who is about to start digging (high `break`).
- Wait at the area `predict(view, 60).visit()` points to instead of following the player.
- Treat a player who suddenly does something the model didn't expect as acting out of character.

## Full example

```java
import java.util.*;
import playerpredictor2.*;
import playerpredictor2.PlayerPredictor.Cell;
import playerpredictor2.Sensors.Snapshot;

public class Watcher {
    private final Map<UUID, PlayerPredictor2> predictors = new HashMap<>();

    /** Call once per second for each tracked player. */
    void onSecond(UUID id, long tick, int x, int y, int z, float yaw, float pitch,
                  boolean sprinting, boolean sneaking, List<String> actionsThisSecond, Cell lookingAt) {
        var facts = Map.of(
            "raw.yaw", Float.toString(yaw),
            "raw.pitch", Float.toString(pitch),
            "sprinting", Boolean.toString(sprinting),
            "sneaking", Boolean.toString(sneaking));
        var snapshot = new Snapshot(tick, x, y, z, facts, Map.of(), actionsThisSecond, lookingAt, lookingAt);

        var predictor = predictors.computeIfAbsent(id, k -> new PlayerPredictor2());
        var view = predictor.observe(snapshot);

        var next = predictor.predict(view, 1);
        double pAttack = next.actionProbabilities()[1];   // none, attack, break, place, use
        if (pAttack > .5) { /* brace, dodge, back off */ }

        var soon = predictor.predict(view, 30);
        if (soon.visit() != null && soon.visit().probability() > .6) {
            Cell area = soon.visit().destination();       // corner of an 8 x 4 x 8 area
            /* send the character to wait near area */
        }
    }

    void onMapChange(UUID id) { predictors.remove(id); }
}
```

This example was compiled and run against the release jar with only MOA on the classpath.
