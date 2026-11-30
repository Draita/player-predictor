package playerpredictor2;

import java.lang.management.ManagementFactory;
import java.util.*;
import playerpredictor2.PlayerPredictor.*;
import playerpredictor2.PlayerPredictor.Prediction;
import playerpredictor2.Sensors.Snapshot;

/** Cold shadow predictor. All input and feedback must be observed by the caller. */
public final class PlayerPredictor2 {
    static final List<Integer> HORIZONS = List.of(1, 5, 15, 30, 60, 120, 300);
    static final List<String> ACTIONS = List.of("none", "action:attack", "action:break", "action:place", "action:use");
    static final List<String> ALL_ACTIONS = List.of("none", "action:attack", "action:break", "action:place", "action:use",
        "action:hurt", "action:screen", "action:craft", "action:open.storage", "action:open.crafting",
        "action:open.menu", "action:open.other", "action:interact",
        "action:attempt.attack", "action:attempt.place", "action:attempt.craft", "action:attempt.storage",
        "action:attempt.use_block", "action:drop.stack", "action:drop.item", "action:storage.put", "action:storage.take");
    enum Arm {
        ORIGINAL, JGOAP, MOA, JAHMM, BAYES, FULL, ARF, HMM2, HMM4, COST_LIGHT, COST_STRONG, DECAY2, DECAY10, PROTECTED,
        WIDE, RARE, FAST, ACTIVITY_HMM, VISIT_BAYES, LONG_COST;
        boolean wide() { return this == WIDE || this == RARE || this == FAST; }
        boolean gated() { return this == ACTIVITY_HMM || this == VISIT_BAYES || this == LONG_COST; }
        boolean full() { return this == FULL || this == COST_LIGHT || this == COST_STRONG; }
        boolean forest() { return this == ARF || this == PROTECTED || gated(); }
        boolean usesMoa() { return full() || this == MOA || forest(); }
        int hmm() { return full() || this == JAHMM || this == ACTIVITY_HMM ? 1 : this == HMM2 ? 0 : this == HMM4 ? 2 : -1; }
        int bayes() { return full() || this == BAYES || this == VISIT_BAYES ? 1 : this == DECAY2 ? 0 : this == DECAY10 ? 2 : -1; }
        double strength() { return this == COST_LIGHT ? .5 : this == COST_STRONG ? 2 : 1; }
    }
    public record Forecast(String action, double[] actionProbabilities, Prediction visit, Plan sequence, Plan activity,
                    Prediction visitChallenge, Plan activityChallenge) {
        Forecast(String action, double[] p, Prediction visit, Plan sequence, Plan activity) {
            this(action, p, visit, sequence, activity, null, null);
        }
    }

    private static final java.lang.management.ThreadMXBean CPU = ManagementFactory.getThreadMXBean();
    static long cpu() { return CPU.getCurrentThreadCpuTime(); }

    final ActionModel actions;
    final Challengers lab;
    private final SpatialModel space = new SpatialModel();
    private final boolean experiments;

    public PlayerPredictor2() { this(false); }

    PlayerPredictor2(boolean experiments) {
        this.experiments = experiments;
        actions = new ActionModel(experiments);
        lab = new Challengers(actions, experiments);
    }

    /** One instance per player and map. World queries must only expose observed terrain. */
    public View observe(Snapshot current, FloodSpace.World world, int blockBudget) {
        var view = space.observe(current, world, blockBudget);
        var step = actions.observe(current, experiments);
        if (experiments) lab.observe(current, step);
        return view;
    }

    public View observe(Snapshot current) { return observe(current, null, 0); }

    public Forecast predict(View view, int seconds) { return forecast(view, seconds, Arm.PROTECTED, visits(view, seconds)); }

    Forecast forecast(View view, int seconds, Arm arm, List<Prediction> visits) {
        return lab.forecast(view, seconds, arm, visits);
    }

    static List<Prediction> visits(View view, int h) {
        return view.predictions().getOrDefault(h, List.of()).stream().filter(p -> p.destination() != null).toList();
    }

    /** CPU nanoseconds the arm shares across all horizons: only the components it actually reads. */
    long sharedCpu(Arm arm) {
        long shared = space.cpu;
        if (arm.usesMoa() || arm.hmm() >= 0 || arm.wide()) shared += actions.featureCpu+lab.featureCpu;
        if (arm.wide()) shared += lab.wideCpu[arm == Arm.FAST ? 1 : 0];
        if (arm.usesMoa()) shared += actions.cpu[arm.forest() ? 1 : 0];
        if (arm.hmm() >= 0) shared += lab.hmmCpu[arm.hmm()];
        if (arm.bayes() >= 0) shared += lab.bayesCpu[arm.bayes()];
        if (arm == Arm.VISIT_BAYES) shared += lab.activityBayesCpu;
        return shared;
    }

    static int firstAction(List<String> events) {
        for (String event : events) {
            int index = ACTIONS.indexOf("action:" + event);
            if (index > 0) return index;
        }
        return 0;
    }

    static int wideAction(List<String> events) {
        for (String value : events) {
            String action = value.split(":", 2)[0];
            int i = ALL_ACTIONS.indexOf("action:"+action);
            if (i > 0) return i;
            if (action.startsWith("open.")) return ALL_ACTIONS.indexOf("action:open.other");
            if (action.startsWith("interact.")) return ALL_ACTIONS.indexOf("action:interact");
        }
        return 0;
    }
}
