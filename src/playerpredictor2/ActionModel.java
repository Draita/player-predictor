package playerpredictor2;

import com.yahoo.labs.samoa.instances.*;
import java.util.*;
import moa.classifiers.Classifier;
import moa.classifiers.meta.AdaptiveRandomForest;
import moa.classifiers.trees.HoeffdingTree;
import playerpredictor2.PlayerPredictor2.*;
import playerpredictor2.Sensors.Snapshot;

/** Next-second action odds from motion features and the last observed action: a Hoeffding tree and a forest. */
final class ActionModel {
    static final List<String> MOTION = List.of("speed", "vertical", "yaw_delta", "pitch_delta", "sprinting", "sneaking");
    /** What the last frame looked like to the models, shared with the challengers. */
    record Step(double[] features, int actual, boolean consecutive) {}

    final double[][] odds = new double[2][PlayerPredictor2.ACTIONS.size()];
    final long[] cpu = new long[2];
    long featureCpu;
    int updates;
    private final Classifier[] models = {new HoeffdingTree(), new AdaptiveRandomForest()};
    private final InstancesHeader header;
    private double[] previousFeatures;
    private Snapshot previous;

    ActionModel(boolean experiments) {
        var fields = new ArrayList<Attribute>();
        for (String name : MOTION) fields.add(new Attribute(name));
        for (String action : PlayerPredictor2.ACTIONS) fields.add(new Attribute("seen_" + action));
        fields.add(new Attribute("next_action", PlayerPredictor2.ACTIONS));
        header = new InstancesHeader(new Instances("actions", fields, 0));
        header.setClassIndex(fields.size()-1);
        var forest = (AdaptiveRandomForest) models[1];
        forest.ensembleSizeOption.setValue(5);
        forest.numberOfJobsOption.setValue(1);
        for (var model : models) {
            if (!experiments && model != forest) continue;
            model.setModelContext(header);
            model.prepareForUse();
        }
    }

    Step observe(Snapshot current, boolean experiments) {
        long start = PlayerPredictor2.cpu();
        int actual = PlayerPredictor2.firstAction(current.actions());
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
        featureCpu += PlayerPredictor2.cpu()-start;
        for (int i = experiments ? 0 : 1; i < models.length; i++) {
            start = PlayerPredictor2.cpu();
            if (consecutive) models[i].trainOnInstance(instance(header, previousFeatures, actual));
            probabilities(models[i].getVotesForInstance(instance(header, features, Double.NaN)), odds[i]);
            cpu[i] += PlayerPredictor2.cpu()-start;
        }
        previousFeatures = features;
        previous = current;
        return new Step(features, actual, consecutive);
    }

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
