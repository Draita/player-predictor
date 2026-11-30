package playerpredictor;

import com.yahoo.labs.samoa.instances.*;
import it.fdf.goap.astar.planner.ASGPlanner;
import it.fdf.goap.domain.*;
import java.util.*;
import moa.classifiers.Classifier;
import moa.classifiers.meta.AdaptiveRandomForest;
import moa.classifiers.trees.HoeffdingTree;
import playerpredictor.PlayerPredictor.*;
import playerpredictor.PlayerPredictor.Prediction;
import static playerpredictor.PlayerPredictor.ACTIONS;
import static playerpredictor.PlayerPredictor.cpu;

/** Next-second action odds from motion features and the last observed action: a Hoeffding tree and a forest.
 *  Also turns them, with the rule learner's view, into the default forecast. */
final class ActionModel {
    static final List<String> MOTION = List.of("speed", "vertical", "yaw_delta", "pitch_delta", "sprinting", "sneaking");
    /** What the last frame looked like to the models, shared with the challengers. */
    record Step(double[] features, int actual, boolean consecutive) {}
    record Option<T>(T value, List<String> steps, double cost) {}

    final double[][] odds = new double[2][ACTIONS.size()];
    final long[] cpu = new long[2];
    long featureCpu;
    int updates;
    Step last;
    private final boolean experiments;
    private final Classifier[] models = {new HoeffdingTree(), new AdaptiveRandomForest()};
    private final InstancesHeader header = header("actions", ACTIONS);
    private double[] previousFeatures;
    private Snapshot previous;

    ActionModel(boolean experiments) {
        this.experiments = experiments;
        var forest = (AdaptiveRandomForest) models[1];
        forest.ensembleSizeOption.setValue(5);
        forest.numberOfJobsOption.setValue(1);
        for (var model : models) {
            if (!experiments && model != forest) continue;
            model.setModelContext(header);
            model.prepareForUse();
        }
    }

    /** Motion features, a seen flag per action and the next action as class. */
    static InstancesHeader header(String name, List<String> actions) {
        var fields = new ArrayList<Attribute>();
        for (String motion : MOTION) fields.add(new Attribute(motion));
        for (String action : actions) fields.add(new Attribute("seen_" + action));
        fields.add(new Attribute("next_action", actions));
        var header = new InstancesHeader(new Instances(name, fields, 0));
        header.setClassIndex(fields.size()-1);
        return header;
    }

    void observe(Snapshot current) {
        long start = cpu();
        int actual = PlayerPredictor.firstAction(current.actions());
        boolean consecutive = previous != null && current.tick()-previous.tick() == 20;
        var features = new double[header.numAttributes()-1];
        if (previous != null) {
            double elapsed = (current.tick()-previous.tick())/20.;
            features[0] = Math.hypot(current.x()-previous.x(), current.z()-previous.z())/elapsed;
            features[1] = (current.y()-previous.y())/elapsed;
            features[2] = Math.abs(Math.IEEEremainder(angle(current, "yaw")-angle(previous, "yaw"), 360));
            features[3] = Math.abs(angle(current, "pitch")-angle(previous, "pitch"));
            if (consecutive) updates++;
        }
        features[4] = Boolean.parseBoolean(current.facts().get("sprinting")) ? 1 : 0;
        features[5] = Boolean.parseBoolean(current.facts().get("sneaking")) ? 1 : 0;
        features[6+actual] = 1;
        featureCpu += cpu()-start;
        for (int i = experiments ? 0 : 1; i < models.length; i++) {
            start = cpu();
            if (consecutive) models[i].trainOnInstance(instance(header, previousFeatures, actual));
            probabilities(models[i].getVotesForInstance(instance(header, features, Double.NaN)), odds[i]);
            cpu[i] += cpu()-start;
        }
        previousFeatures = features;
        previous = current;
        last = new Step(features, actual, consecutive);
    }

    /** Next-second action from the blended odds, or the first visit, sequence and activity the learner offers. */
    Forecast forecast(View view, int h, List<Prediction> visits) {
        if (h == 1) {
            var priors = view.predictions().getOrDefault(1, List.of()).stream()
                .filter(p -> ACTIONS.contains(p.outcome())).toList();
            var options = new ArrayList<Option<String>>();
            double none = 1-priors.stream().mapToDouble(Prediction::probability).max().orElse(0);
            var probabilities = new double[ACTIONS.size()];
            for (int i = 0; i < ACTIONS.size(); i++) {
                String name = ACTIONS.get(i);
                double p = i == 0 ? none : priors.stream().filter(v -> v.outcome().equals(name))
                    .mapToDouble(Prediction::probability).max().orElse(.001);
                double blend = .8;
                double cost = loss(updates > 0 ? (1-blend)*p+blend*odds[1][i] : p);
                probabilities[i] = Math.exp(-cost);
                options.add(new Option<>(name, List.of(name), cost));
            }
            double total = Arrays.stream(probabilities).sum();
            Arrays.setAll(probabilities, i -> probabilities[i]/total);
            return new Forecast(plan(options), probabilities, null, null, null, null, null);
        }
        var learned = view.plans().stream().filter(p -> p.horizonSeconds() == h && !p.actions().isEmpty()).toList();
        var sequences = learned.stream().filter(p -> p.actions().size() >= 2).toList();
        var activities = learned.stream().filter(p -> !p.observedEffect().startsWith("action:")).toList();
        return new Forecast(null, null, visits.isEmpty() ? null : visits.getFirst(),
            sequences.isEmpty() ? null : sequences.getFirst(), activities.isEmpty() ? null : activities.getFirst(),
            null, null);
    }

    /** Cheapest option by JGOAP's A* search; each option is a chain of steps ending in its value. */
    static <T> T plan(List<Option<T>> options) {
        if (options.isEmpty()) return null;
        var planner = new ASGPlanner();
        var start = new GState();
        start.set("started", false);
        planner.setState(start);
        var goal = new GGoal("forecast");
        goal.expect("done", true);
        planner.addGoal(goal);
        var selected = new IdentityHashMap<GAction, T>();
        for (int i = 0; i < options.size(); i++) {
            var option = options.get(i);
            var steps = option.steps();
            for (int j = 0; j < steps.size(); j++) {
                var action = new GAction(steps.get(j));
                if (j == 0) {
                    action.expect("started", false);
                    action.result("started", true);
                } else action.expect(i+":"+(j-1), true);
                if (j+1 == steps.size()) {
                    action.result("done", true);
                    selected.put(action, option.value());
                } else {
                    action.result(i+":"+j, true);
                    if (j > 0) action.result(i+":"+(j-1), false);
                }
                action.cost(j == 0 ? (int) Math.round(1000*(10+option.cost()))-steps.size()+1 : 1);
                planner.addAction(action);
            }
        }
        var result = planner.plan();
        if (!result.hasGoal() || result.actionSize() == 0) throw new IllegalStateException("No plan");
        return selected.get(result.actionAt(result.actionSize()-1));
    }

    static double loss(double p) { return -Math.log(Math.clamp(p, .001, 1)); }

    static void probabilities(double[] votes, double[] output) {
        for (int k = 0; k < votes.length; k++) if (!Double.isFinite(votes[k]) || votes[k] < 0) votes[k] = 0;
        double sum = Arrays.stream(votes).sum();
        for (int k = 0; k < output.length; k++)
            output[k] = ((k < votes.length ? votes[k] : 0)+.1)/(sum+.1*output.length);
    }

    static Instance instance(InstancesHeader header, double[] x, double target) {
        var row = Arrays.copyOf(x, x.length+1);
        row[x.length] = target;
        var example = new DenseInstance(1, row);
        example.setDataset(header);
        return example;
    }

    private static double angle(Snapshot frame, String key) {
        return Double.parseDouble(frame.facts().getOrDefault("raw."+key, "0"));
    }
}
