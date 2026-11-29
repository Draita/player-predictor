package playerpredictor2;

import com.google.gson.*;
import java.io.*;
import java.nio.file.*;
import java.util.*;
import playerpredictor2.PlayerPredictor2.*;
import playerpredictor2.PlayerPredictor.*;
import playerpredictor2.Sensors.Snapshot;

/** Prequential replay. Forecasts are scored and fed back only after maturity. */
public final class Benchmark2 {
    private static final Gson JSON = new GsonBuilder().serializeNulls().create();
    private static final int[] MINUTES = {1, 5, 10, 20, 40};
    /** Per-forecast trace of matured 1 s and 30 s trials, written to timeline.json for the paper figures. */
    private static List<Map<String, Object>> timeline = new ArrayList<>();
    /** Experiment switches: -Dpp2.continuous=true keeps one predictor across segment gaps (e.g. portal trips);
     *  -Dpp2.pretrain=<recording> first trains that predictor on another recording, unscored. CPU totals are
     *  not meaningful in these modes because the predictor's counters accumulate across replays. */
    private static PlayerPredictor2 shared;
    private record Frame(Snapshot snapshot, String dimension) {}
    private record Trial(int start, int end, int horizon, boolean scored, List<Prediction> candidates, List<Plan> plans,
                         Forecast[] forecasts) {}
    private record Outcome(double p, boolean hit) {}
    private record Curve(int minutes, int n, int hits, int visitHits, int sequenceHits, int activityHits) {}
    private record Metric(Double precision, Double recall, Double averagePrecision, Double brier, Double ece,
                          int positives, int scores) {}
    private record ActionMetric(int actual, int issued, int hits, Double precision, Double recall,
                                Double averagePrecision, Double brier, Double ece) {}
    private static final class Score {
        int n, actionHits, legacyActionHits, actionGuess, actionActual, actionTruePositive, visitIssued, visitHits, ceiling, endpointHits;
        int sequenceIssued, sequenceHits, activityIssued, activityHits;
        int sequenceWins, sequenceLosses, activityWins, activityLosses, sequenceSwitches, activitySwitches;
        int visitChallengeWins, visitChallengeLosses, activityChallengeWins, activityChallengeLosses;
        long inferenceNs;
        double cpuUs;
        List<Curve> curve;
        Map<String, Metric> metrics;
        Map<String, ActionMetric> perAction;
        final transient int[][] actionCounts = new int[PlayerPredictor2.ALL_ACTIONS.size()][2];
        final transient int[][] checkpoints = new int[MINUTES.length][5];
        final transient List<Outcome> actions = new ArrayList<>(), visits = new ArrayList<>(),
            sequences = new ArrayList<>(), activities = new ArrayList<>();
        final transient List<List<Outcome>> classes = PlayerPredictor2.ALL_ACTIONS.subList(1, PlayerPredictor2.ALL_ACTIONS.size())
            .stream().map(k -> (List<Outcome>) new ArrayList<Outcome>()).toList();
        transient int sequenceCeiling, activityCeiling;

        void finish(int h) {
            curve = new ArrayList<>();
            for (int i = 0; i < MINUTES.length; i++) {
                int[] c = checkpoints[i];
                curve.add(new Curve(MINUTES[i], c[0], c[1], c[2], c[3], c[4]));
            }
            if (h == 1) {
                double ap = classes.stream().filter(list -> list.stream().anyMatch(Outcome::hit))
                    .mapToDouble(list -> averagePrecision(list, (int) list.stream().filter(Outcome::hit).count())).average().orElse(Double.NaN);
                var event = metric(actions, actionActual, actionTruePositive, actionGuess);
                perAction = new LinkedHashMap<>();
                for (int i = 1; i < PlayerPredictor2.ALL_ACTIONS.size(); i++) {
                    var list = classes.get(i-1);
                    int actual = (int) list.stream().filter(Outcome::hit).count();
                    int issued = actionCounts[i][0], hits = actionCounts[i][1];
                    var stat = metric(list, actual, hits, issued);
                    perAction.put(PlayerPredictor2.ALL_ACTIONS.get(i), new ActionMetric(actual, issued, hits,
                        stat.precision(), stat.recall(), stat.averagePrecision(), stat.brier(), stat.ece()));
                }
                metrics = Map.of("action", new Metric(event.precision(), event.recall(), Double.isNaN(ap) ? null : ap,
                    event.brier(), event.ece(), event.positives(), event.scores()));
            } else {
                metrics = Map.of("visit", metric(visits, ceiling, visitHits, visitIssued),
                    "sequence", metric(sequences, sequenceCeiling, sequenceHits, sequenceIssued),
                    "activity", metric(activities, activityCeiling, activityHits, activityIssued));
            }
        }
    }

    public static void main(String[] args) throws IOException {
        var output = Path.of(args[0]);
        var sessions = new LinkedHashMap<String, Object>();
        var timelines = new LinkedHashMap<String, Object>();
        boolean sparse = args[3].equals("sparse");
        String pretrain = System.getProperty("pp2.pretrain");
        boolean continuous = Boolean.getBoolean("pp2.continuous") || pretrain != null;
        if (pretrain != null) {
            shared = new PlayerPredictor2(true);
            var frames = read(Path.of(pretrain));
            for (int from = 0, to = 1; from < frames.size(); from = to++) {
                while (to < frames.size() && contiguous(frames.get(to-1), frames.get(to))) to++;
                if (to-from >= 3) replay(frames.subList(from, to), emptyScores(), new ArrayList<>(),
                    new EnumMap<>(Arm.class), sparse);
            }
            timeline = new ArrayList<>();
            tickOffset = frames.get(frames.size()-1).snapshot().tick() + 100;
            System.out.printf("pretrained on %s%n", Path.of(pretrain).getFileName());
        }
        for (int i = 4; i < args.length; i++) {
            var recording = Path.of(args[i]);
            if (continuous && pretrain == null) shared = new PlayerPredictor2(true);
            var scores = emptyScores();
            var traces = new ArrayList<Map<String, Object>>();
            var cpuMs = new EnumMap<Arm, Double>(Arm.class);
            var frames = read(recording);
            long updateNs = 0, baseUpdateNs = 0, updates = 0;
            int segments = 0;
            for (int from = 0, to = 1; from < frames.size(); from = to++) {
                while (to < frames.size() && contiguous(frames.get(to-1), frames.get(to))) to++;
                if (to-from < 3) continue;
                var timings = replay(frames.subList(from, to), scores, traces, cpuMs, sparse);
                updateNs += timings[0];
                baseUpdateNs += timings[1];
                updates += timings[2];
                segments++;
            }
            scores.forEach((h, arms) -> arms.values().forEach(s -> s.finish(h)));
            var result = Map.of("scores", scores, "examples", traces, "cpuMs", cpuMs,
                "segments", segments, "observations", updates, "observeMeanUs", updateNs/1000./Math.max(1, updates),
                "originalObserveMeanUs", baseUpdateNs/1000./Math.max(1, updates));
            try {
                JSON.toJson(result);
            } catch (IllegalArgumentException bad) {
                for (var horizon : scores.entrySet()) for (var arm : horizon.getValue().entrySet())
                    try { JSON.toJson(arm.getValue()); }
                    catch (IllegalArgumentException e) { throw new IllegalStateException(recording + " " + horizon.getKey() + " " + arm.getKey(), e); }
                throw bad;
            }
            sessions.put(recording.getFileName().toString(), result);
            timelines.put(recording.getFileName().toString(), timeline);
            timeline = new ArrayList<>();
            System.out.printf("%s · %d observations · %d segments%n", recording.getFileName(), updates, segments);
        }
        String payload = JSON.toJson(Map.of("java", System.getProperty("java.version"), "sessions", sessions,
            "mode", args[2], "observations", args[3]));
        Files.writeString(output.resolve("benchmark.json"), payload);
        Files.writeString(output.resolve("timeline.json"), JSON.toJson(timelines));
        Files.writeString(output.resolve("dashboard.html"), Files.readString(Path.of(args[1])).replace("/*BENCHMARK*/null", payload));
    }

    private static TreeMap<Integer, Map<Arm, Score>> emptyScores() {
        var scores = new TreeMap<Integer, Map<Arm, Score>>();
        for (int h : PlayerPredictor2.HORIZONS) {
            var perArm = new EnumMap<Arm, Score>(Arm.class);
            for (var arm : Arm.values()) perArm.put(arm, new Score());
            scores.put(h, perArm);
        }
        return scores;
    }

    private static long[] replay(List<Frame> frames, Map<Integer, Map<Arm, Score>> scores,
                                 List<Map<String, Object>> traces, Map<Arm, Double> cpuMs, boolean sparse) {
        var predictor = shared != null ? shared : new PlayerPredictor2(true);
        var pending = new PriorityQueue<Trial>(Comparator.comparingInt(Trial::end)
            .thenComparingInt(Trial::start).thenComparingInt(Trial::horizon));
        var buffered = new ArrayList<String>();
        long updateNs = 0, baseUpdateNs = 0, updates = 0;
        long[][] decisionCpu = new long[PlayerPredictor2.HORIZONS.size()][Arm.values().length];
        for (int i = 0; i < frames.size(); i++) {
            Snapshot s = frames.get(i).snapshot();
            while (!pending.isEmpty() && pending.peek().end() == i)
                mature(predictor, frames, pending.remove(), scores, traces, sparse);
            if (visible(i, sparse)) buffered.addAll(s.actions());
            if (i % 2 != 0 || !visible(i, sparse)) continue;
            var facts = new HashMap<>(s.facts());
            if (sparse) {
                facts.keySet().retainAll(List.of("pose", "sneaking", "sprinting", "grounded", "raw.x", "raw.y", "raw.z", "raw.yaw", "raw.pitch"));
                facts.put("raw.inventory_missing", "true");
            }
            var observed = new Snapshot(s.tick(), s.x(), s.y(), s.z(), facts, sparse ? Map.of() : s.inventory(),
                buffered, s.gaze(), sparse ? null : s.raycast());
            buffered.clear();
            long started = System.nanoTime();
            var view = predictor.observe(observed);
            updateNs += System.nanoTime()-started;
            baseUpdateNs += view.learningMicros()*1000;
            updates++;
            for (int index = 0; index < PlayerPredictor2.HORIZONS.size(); index++) {
                int h = PlayerPredictor2.HORIZONS.get(index);
                int end = i+2*h;
                boolean scored = i % (2*h) == 0;
                if (end >= frames.size() || (!scored && i % 10 != 0)) continue;
                var candidates = h == 1 ? List.<Prediction>of() : predictor.visits(view, h);
                var plans = !scored || h == 1 ? List.<Plan>of() : view.plans().stream()
                    .filter(p -> p.horizonSeconds() == h && !p.actions().isEmpty()).toList();
                var forecasts = new Forecast[Arm.values().length];
                if (scored) {
                    for (var arm : Arm.values()) {
                        started = System.nanoTime();
                        long cpuStart = PlayerPredictor2.cpu();
                        forecasts[arm.ordinal()] = predictor.forecast(view, h, arm, candidates);
                        decisionCpu[index][arm.ordinal()] += PlayerPredictor2.cpu()-cpuStart;
                        scores.get(h).get(arm).inferenceNs += System.nanoTime()-started;
                    }
                    if (i % 600 == 0 && traces.size() < 140) {
                        var odds = new LinkedHashMap<String, Double>();
                        for (int k = 0; k < PlayerPredictor2.ACTIONS.size(); k++)
                            odds.put(PlayerPredictor2.ACTIONS.get(k), predictor.odds[1][k]);
                        traces.add(Map.of("tick", s.tick(), "seconds", h, "actionOdds", odds,
                            "statePosterior", predictor.states(), "moveProbability", predictor.move(),
                            "interactionProbability", predictor.interact(), "forecast", forecasts[Arm.PROTECTED.ordinal()],
                            "candidates", candidates.size(), "original", forecasts[Arm.ORIGINAL.ordinal()],
                            "expanded", forecasts[Arm.WIDE.ordinal()]));
                    }
                }
                pending.add(new Trial(i, end, h, scored, candidates, plans, forecasts));
            }
        }
        if (!pending.isEmpty()) throw new IllegalStateException("Unresolved forecast");
        for (var arm : Arm.values()) {
            long shared = predictor.originalCpu;
            if (arm.usesMoa() || arm.hmm() >= 0 || arm.wide()) shared += predictor.featureCpu;
            if (arm.wide()) shared += predictor.wideCpu[arm == Arm.FAST ? 1 : 0];
            if (arm.usesMoa()) shared += predictor.modelCpu[arm.forest() ? 1 : 0];
            if (arm.hmm() >= 0) shared += predictor.hmmCpu[arm.hmm()];
            if (arm.bayes() >= 0) shared += predictor.bayesCpu[arm.bayes()];
            if (arm == Arm.VISIT_BAYES) shared += predictor.activityBayesCpu;
            double allocated = shared/1000./PlayerPredictor2.HORIZONS.size();
            double total = shared/1e6;
            for (int i = 0; i < PlayerPredictor2.HORIZONS.size(); i++) {
                long decision = decisionCpu[i][arm.ordinal()];
                scores.get(PlayerPredictor2.HORIZONS.get(i)).get(arm).cpuUs += allocated+decision/1000.;
                total += decision/1e6;
            }
            cpuMs.merge(arm, total, Double::sum);
        }
        return new long[]{updateNs, baseUpdateNs, updates};
    }

    private static void mature(PlayerPredictor2 predictor, List<Frame> frames, Trial trial,
                               Map<Integer, Map<Arm, Score>> scores, List<Map<String, Object>> traces, boolean sparse) {
        Snapshot end = frames.get(trial.end()).snapshot();
        Cell origin = PlayerPredictor.position(frames.get(trial.start()).snapshot());
        Cell endpoint = PlayerPredictor.position(end);
        var visited = new HashSet<Cell>();
        var observedVisits = new HashSet<Cell>();
        var events = new ArrayList<String>();
        var observedEvents = new ArrayList<String>();
        var interactions = new ArrayList<String>();
        for (int j = trial.start()+1; j <= trial.end(); j++) {
            var now = frames.get(j).snapshot();
            Cell cell = PlayerPredictor.position(now);
            if (!origin.equals(cell)) {
                visited.add(cell);
                if (j % 2 == 0 && visible(j, sparse)) observedVisits.add(cell);
            }
            if (trial.scored()) {
                var recorded = PlayerPredictor.events(now, frames.get(j-1).snapshot());
                events.addAll(recorded);
                if (!sparse) observedEvents.addAll(recorded);
                else if (visible(j, true)) now.actions().forEach(a -> observedEvents.add("action:"+a));
                interactions.addAll(now.actions());
            }
        }
        predictor.mature(trial.horizon(), end.tick(), trial.candidates(), observedVisits);
        if (!trial.scored()) return;
        var activityExamples = new HashMap<String, Plan>();
        for (var p : trial.plans()) if (!p.observedEffect().startsWith("action:"))
            activityExamples.merge(p.observedEffect(), p, (a,b) -> a.probability() >= b.probability() ? a : b);
        predictor.matureActivities(trial.horizon(), end.tick(), activityExamples, p -> planHit(observedEvents, p, true));
        String actual = PlayerPredictor2.ALL_ACTIONS.get(PlayerPredictor2.wideAction(interactions));
        String legacyActual = PlayerPredictor2.ACTIONS.get(PlayerPredictor2.firstAction(interactions));
        boolean ceiling = trial.candidates().stream().anyMatch(p -> visited.contains(p.destination()));
        boolean sequencePossible = trial.plans().stream().anyMatch(p -> p.actions().size() >= 2 && planHit(events, p, false));
        boolean activityPossible = trial.plans().stream().anyMatch(p -> !p.observedEffect().startsWith("action:") && planHit(events, p, true));
        var original = trial.forecasts()[Arm.ORIGINAL.ordinal()];
        boolean originalSequence = planHit(events, original.sequence(), false), originalActivity = planHit(events, original.activity(), true);
        for (var arm : Arm.values()) {
            var f = trial.forecasts()[arm.ordinal()];
            var totals = scores.get(trial.horizon()).get(arm);
            totals.n++;
            totals.ceiling += ceiling ? 1 : 0;
            totals.sequenceCeiling += sequencePossible ? 1 : 0;
            totals.activityCeiling += activityPossible ? 1 : 0;
            boolean actionHit = legacyActual.equals(f.action());
            boolean visitHit = f.visit() != null && visited.contains(f.visit().destination());
            boolean sequenceHit = planHit(events, f.sequence(), false), activityHit = planHit(events, f.activity(), true);
            if (f.action() != null) {
                totals.actionHits += actual.equals(f.action()) ? 1 : 0;
                totals.legacyActionHits += actionHit ? 1 : 0;
                totals.actionGuess += !"none".equals(f.action()) ? 1 : 0;
                totals.actionActual += !"none".equals(actual) ? 1 : 0;
                totals.actionTruePositive += !"none".equals(actual) && actual.equals(f.action()) ? 1 : 0;
                totals.actions.add(new Outcome(1-f.actionProbabilities()[0], !"none".equals(actual)));
                for (int k = 1; k < PlayerPredictor2.ALL_ACTIONS.size(); k++) {
                    String label = PlayerPredictor2.ALL_ACTIONS.get(k);
                    boolean hit = actual.equals(label), issued = label.equals(f.action());
                    totals.classes.get(k-1).add(new Outcome(k < f.actionProbabilities().length ? f.actionProbabilities()[k] : 0, hit));
                    if (issued) totals.actionCounts[k][0]++;
                    if (issued && hit) totals.actionCounts[k][1]++;
                }
            }
            if (arm.gated()) {
                boolean observedVisit = original.visit() != null && observedVisits.contains(original.visit().destination());
                if (f.visitChallenge() != null) {
                    predictor.compare(trial.horizon(), arm, false, observedVisits.contains(f.visitChallenge().destination()), observedVisit);
                    boolean hit = visited.contains(f.visitChallenge().destination());
                    boolean base = original.visit() != null && visited.contains(original.visit().destination());
                    if (hit && !base) totals.visitChallengeWins++;
                    if (!hit && base) totals.visitChallengeLosses++;
                }
                if (f.activityChallenge() != null) {
                    predictor.compare(trial.horizon(), arm, true, planHit(observedEvents, f.activityChallenge(), true),
                        planHit(observedEvents, original.activity(), true));
                    boolean hit = planHit(events, f.activityChallenge(), true);
                    if (hit && !originalActivity) totals.activityChallengeWins++;
                    if (!hit && originalActivity) totals.activityChallengeLosses++;
                }
            }
            if (f.visit() != null) {
                totals.visitIssued++;
                totals.visitHits += visitHit ? 1 : 0;
                totals.visits.add(new Outcome(f.visit().probability(), visitHit));
                totals.endpointHits += endpoint.equals(f.visit().destination()) ? 1 : 0;
            }
            if (f.sequence() != null) {
                totals.sequenceIssued++;
                totals.sequenceHits += sequenceHit ? 1 : 0;
                totals.sequences.add(new Outcome(f.sequence().probability(), sequenceHit));
            }
            if (f.activity() != null) {
                totals.activityIssued++;
                totals.activityHits += activityHit ? 1 : 0;
                totals.activities.add(new Outcome(f.activity().probability(), activityHit));
            }
            totals.sequenceSwitches += Objects.equals(f.sequence(), original.sequence()) ? 0 : 1;
            totals.activitySwitches += Objects.equals(f.activity(), original.activity()) ? 0 : 1;
            totals.sequenceWins += sequenceHit && !originalSequence ? 1 : 0;
            totals.sequenceLosses += !sequenceHit && originalSequence ? 1 : 0;
            totals.activityWins += activityHit && !originalActivity ? 1 : 0;
            totals.activityLosses += !activityHit && originalActivity ? 1 : 0;
            for (int k = 0; k < MINUTES.length; k++) if (trial.end() <= 120*MINUTES[k]) {
                int[] c = totals.checkpoints[k];
                c[0]++;
                c[1] += actual.equals(f.action()) || visitHit ? 1 : 0;
                c[2] += visitHit ? 1 : 0;
                c[3] += sequenceHit ? 1 : 0;
                c[4] += activityHit ? 1 : 0;
            }
        }
        long issue = frames.get(trial.start()).snapshot().tick();
        if (trial.horizon() == 1 || trial.horizon() == 30) {
            var row = new LinkedHashMap<String, Object>();
            row.put("tick", issue);
            row.put("h", trial.horizon());
            row.put("x", origin.x());
            row.put("z", origin.z());
            row.put("actual", legacyActual);
            for (var arm : List.of(Arm.ORIGINAL, Arm.MOA, Arm.JAHMM, Arm.PROTECTED)) {
                var f = trial.forecasts()[arm.ordinal()];
                if (trial.horizon() == 1) row.put(arm.name(), f.actionProbabilities());
                else if (f.visit() != null) row.put(arm.name(), List.of(f.visit().destination().x(),
                    f.visit().destination().z(), f.visit().probability(), visited.contains(f.visit().destination())));
            }
            timeline.add(row);
        }
        for (int i = traces.size()-1; i >= 0; i--) {
            var trace = traces.get(i);
            if (trace.get("tick").equals(issue) && trace.get("seconds").equals(trial.horizon())) {
                var enriched = new LinkedHashMap<>(trace);
                enriched.put("endpoint", endpoint);
                enriched.put("actualAction", actual);
                var forecast = trial.forecasts()[Arm.PROTECTED.ordinal()];
                if (forecast.visit() != null) enriched.put("visitedPrediction", visited.contains(forecast.visit().destination()));
                traces.set(i, enriched);
                break;
            }
        }
    }

    private static boolean planHit(List<String> events, Plan plan, boolean effect) {
        if (plan == null) return false;
        if (!effect) return matches(events, plan.actions());
        var pattern = new ArrayList<>(plan.actions());
        pattern.add(plan.observedEffect());
        return matches(events, pattern);
    }

    private static Double ratio(int n, int d) { return d == 0 ? null : (double) n/d; }

    private static Metric metric(List<Outcome> values, int positives, int hits, int issued) {
        double brier = 0;
        double[] bins = new double[10];
        for (var result : values) {
            double error = result.p()-(result.hit() ? 1 : 0);
            brier += error*error;
            bins[Math.min(9, (int) (result.p()*10))] += error;
        }
        int n = values.size();
        return new Metric(ratio(hits, issued), ratio(hits, positives),
            positives == 0 ? null : averagePrecision(values, positives),
            n == 0 ? null : brier/n, n == 0 ? null : Arrays.stream(bins).map(Math::abs).sum()/n, positives, n);
    }

    private static double averagePrecision(List<Outcome> values, int positives) {
        var sorted = values.stream().sorted(Comparator.comparingDouble(Outcome::p).reversed()).toList();
        int hits = 0, seen = 0;
        double ap = 0;
        while (seen < sorted.size()) {
            double threshold = sorted.get(seen).p();
            int before = hits;
            do {
                if (sorted.get(seen).hit()) hits++;
                seen++;
            } while (seen < sorted.size() && sorted.get(seen).p() == threshold);
            ap += (double) (hits-before)*hits/seen;
        }
        return ap/positives;
    }

    private static boolean matches(List<String> observed, List<String> pattern) {
        int at = 0;
        for (String event : observed) if (event.equals(pattern.get(at)) && ++at == pattern.size()) return true;
        return false;
    }

    private static boolean contiguous(Frame a, Frame b) {
        return a.dimension().equals(b.dimension()) && b.snapshot().tick()-a.snapshot().tick() == 10;
    }

    private static boolean visible(int frame, boolean sparse) { return !sparse || frame % 30 <= 4; }

    /** Schema-3 adapter. Same snapshot and event representation as the existing replay. */
    private static long tickOffset;  // pretrain: later recordings continue after the pretraining clock
    private static List<Frame> read(Path path) throws IOException {
        record Event(long tick, String action) {}
        var samples = new ArrayList<JsonObject>();
        var events = new ArrayList<Event>();
        try (var input = Files.newBufferedReader(path)) {
            for (String line; (line = input.readLine()) != null;) {
                var row = JsonParser.parseString(line).getAsJsonObject();
                if (!row.has("kind")) continue;
                switch (row.get("kind").getAsString()) {
                    case "sample" -> samples.add(row);
                    case "event" -> events.add(new Event(row.get("t").getAsLong() + tickOffset, row.get("ev").getAsString()));
                }
            }
        }
        events.sort(Comparator.comparingLong(Event::tick));
        var frames = new ArrayList<Frame>();
        int cursor = 0;
        for (var row : samples) {
            long t = row.get("t").getAsLong() + tickOffset;
            String dim = row.get("dim").getAsString();
            double x = number(row,"x"), y = number(row,"y"), z = number(row,"z");
            double yaw = Math.toRadians(number(row,"yaw")), pitch = Math.toRadians(number(row,"pitch"));
            Cell gaze = new Cell(block(x-12*Math.sin(yaw)*Math.cos(pitch)), block(y+1.62-12*Math.sin(pitch)),
                block(z+12*Math.cos(yaw)*Math.cos(pitch)));
            var facts = new HashMap<String, String>();
            for (String key : List.of("x","y","z","yaw","pitch")) facts.put("raw."+key, row.get(key).getAsString());
            for (String key : List.of("pose","biome")) facts.put(key, row.get(key).getAsString());
            facts.put("held_item", row.get("held").getAsString());
            facts.put("sneaking", Boolean.toString("sneak".equals(facts.get("pose"))));
            facts.put("sprinting", row.get("sprint").getAsString());
            facts.put("grounded", row.get("onGround").getAsString());
            facts.put("raw.dimension", dim);
            var inventory = new HashMap<String,Integer>();
            if (row.has("inv") && row.get("inv").isJsonObject())
                row.getAsJsonObject("inv").entrySet().forEach(e -> inventory.put(e.getKey(), e.getValue().getAsInt()));
            else facts.put("raw.inventory_missing", "true");
            var actions = new ArrayList<String>();
            while (cursor < events.size() && events.get(cursor).tick() <= t) {
                var event = events.get(cursor++);
                if (event.tick() > t-10) actions.add(event.action());
            }
            frames.add(new Frame(new Snapshot(t, block(x), block(y), block(z), facts, inventory, actions, gaze, null), dim));
        }
        return frames;
    }

    private static double number(JsonObject row, String key) { return row.get(key).getAsDouble(); }
    private static int block(double x) { return (int) Math.floor(x); }
}
