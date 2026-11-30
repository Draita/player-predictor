package playerpredictor;

import java.lang.management.ManagementFactory;
import java.util.*;

/** Cold shadow predictor. All input and feedback must be observed by the caller. */
public final class PlayerPredictor {
    public record Cell(int x, int y, int z) {}
    public record Prediction(String technique, String outcome, Cell destination, double probability,
                             double etaSeconds, int support) {}
    public record Rule(List<String> conditions, String outcome, int seconds, int support, int successes,
                       double probability, double brier, double parentBrier, String status) {
        public int failures() { return support - successes; }
    }
    public record Plan(int horizonSeconds, List<String> preconditions, List<String> actions, String observedEffect,
                       double probability, double durationSeconds, int support, String status) {}
    public record Space(String kind, double confidence, boolean covered, int visited, int openings, int wide, boolean complete, List<FloodSpace.Exit> exits) {}
    public record Classifier(String name, int seconds, int support, int hits, double brier, double baseline, String status) {}
    /** Timed exit odds: p(player leaves through this exit within seconds), with the number of trials behind them (support). */
    public record ExitTiming(Map<Integer,Double> p, int support) {
        public double p(int seconds) { return p.getOrDefault(seconds, .5); }
    }
    public record View(Snapshot sensors, Map<Integer,List<Prediction>> predictions, List<Rule> rules,
                       List<Plan> plans, List<String> observedChanges, List<String> firstOccurrences,
                       int storedRules, long learningMicros, Space space, List<Classifier> classifiers,
                       Map<String, ExitTiming> exitTiming) {
        public Optional<Prediction> visit(Cell position, int seconds) {
            return predictions.getOrDefault(seconds, List.of()).stream()
                .filter(p -> RuleLearner.grid(position).equals(p.destination())).findFirst();
        }
    }
    public record Forecast(String action, double[] actionProbabilities, Prediction visit, Plan sequence, Plan activity,
                           Prediction visitChallenge, Plan activityChallenge) {}

    static final List<Integer> HORIZONS = List.of(1, 5, 15, 30, 60, 120, 300);
    static final List<String> ACTIONS = List.of("none", "action:attack", "action:break", "action:place", "action:use");

    private static final java.lang.management.ThreadMXBean CPU = ManagementFactory.getThreadMXBean();
    static long cpu() { return CPU.getCurrentThreadCpuTime(); }

    final ActionModel actions;
    long spaceCpu;
    private final RuleLearner learner = new RuleLearner(HORIZONS, RuleLearner.TECHNIQUES);
    private final FloodSpace.Memory rooms = new FloodSpace.Memory();
    private final List<FloodSpace.Vec> trail = new ArrayList<>();

    public PlayerPredictor() { this(false); }

    /** Experiments also train the Hoeffding tree, which only the benchmark's challengers read. */
    PlayerPredictor(boolean experiments) { actions = new ActionModel(experiments); }

    /** One instance per player and map. World queries must only expose observed terrain. Without a world the rule
     *  learner runs blind: no scan and no openings. */
    public View observe(Snapshot current, FloodSpace.World world, int blockBudget) {
        if (world == null) {
            learner.scan = null;
            learner.openings(List.of());
        } else {
            var here = FloodSpace.Vec.cell(current.x(), current.y(), current.z());
            trail.add(here);
            if (trail.size() > FloodSpace.TRAIL) trail.removeFirst();
            FloodSpace.observe(rooms, world, here, current.tick(), trail, blockBudget);
            learner.scan = rooms.scan;
            learner.openings(FloodSpace.exits(rooms));
            if (rooms.left != null) {
                learner.leftThrough(rooms.left, current.tick());
                rooms.left = null;
            }
        }
        long start = cpu();
        View view = learner.observe(current);
        spaceCpu += cpu()-start;
        actions.observe(current);
        return view;
    }

    public View observe(Snapshot current) { return observe(current, null, 0); }

    public Forecast predict(View view, int seconds) { return actions.forecast(view, seconds, visits(view, seconds)); }

    static List<Prediction> visits(View view, int h) {
        return view.predictions().getOrDefault(h, List.of()).stream().filter(p -> p.destination() != null).toList();
    }

    static int firstAction(List<String> events) {
        for (String event : events) {
            int index = ACTIONS.indexOf("action:" + event);
            if (index > 0) return index;
        }
        return 0;
    }
}
