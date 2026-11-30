package playerpredictor;

import be.ac.ulg.montefiore.run.jahmm.*;
import be.ac.ulg.montefiore.run.jahmm.learn.BaumWelchScaledLearner;
import com.yahoo.labs.samoa.instances.*;
import java.util.*;
import moa.classifiers.meta.AdaptiveRandomForest;
import playerpredictor.ActionModel.Option;
import playerpredictor.PlayerPredictor.*;
import playerpredictor.PlayerPredictor.Prediction;
import static playerpredictor.ActionModel.loss;
import static playerpredictor.ActionModel.plan;
import static playerpredictor.PlayerPredictor.ACTIONS;
import static playerpredictor.PlayerPredictor.cpu;

/**
 * Experiment arms: wide forests, HMM behaviour states, Bayes visit evidence, cost variants and Arm-gated challengers.
 * Every arm is scored on the same frames, so each one reads the shared action model but never changes it.
 * It owns the predictor under test so the benchmark drives both through one object.
 */
final class Challengers {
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

    final PlayerPredictor predictor = new PlayerPredictor(true);
    final long[] wideCpu = new long[2], hmmCpu = new long[3], bayesCpu = new long[3];
    long featureCpu, activityBayesCpu;
    final ActionModel actions = predictor.actions;
    private final AdaptiveRandomForest[] wideModels = {new AdaptiveRandomForest(), new AdaptiveRandomForest()};
    private final double[][] wideOdds = new double[2][ALL_ACTIONS.size()];
    private final int[] support = new int[ALL_ACTIONS.size()];
    private final Map<String, int[]> paired = new HashMap<>();
    private final InstancesHeader wideHeader = ActionModel.header("expanded", ALL_ACTIONS);
    private final Behavior[] behaviors = {new Behavior(2), new Behavior(3), new Behavior(4)};
    private final List<ObservationInteger> symbols = new ArrayList<>();
    private final Map<Integer, Evidence[]> evidence = new HashMap<>();
    private final Map<Integer, Evidence> activityEvidence = new HashMap<>();
    private final Map<Cell, double[]> cellActions = new HashMap<>();
    private double[] previousWide;
    private int observations;

    Challengers() {
        wideModels[1].treeLearnerOption.setValueViaCLIString("ARFHoeffdingTree -g 20");
        for (var model : wideModels) {
            model.ensembleSizeOption.setValue(5);
            model.numberOfJobsOption.setValue(1);
            model.setModelContext(wideHeader);
            model.prepareForUse();
        }
    }

    View observe(Snapshot current) {
        var view = predictor.observe(current);
        observe(current, actions.last);
        return view;
    }

    private void observe(Snapshot current, ActionModel.Step step) {
        long start = cpu();
        Cell here = RuleLearner.position(current);
        cellActions.computeIfAbsent(here, key -> new double[ACTIONS.size()])[step.actual()]++;
        symbols.add(new ObservationInteger(step.actual() != 0 ? 2 : step.features()[0] >= 1 ? 1 : 0));
        if (symbols.size() > 360) symbols.removeFirst();
        observations++;
        int wideActual = wideAction(current.actions());
        var wide = Arrays.copyOf(step.features(), wideHeader.classIndex());
        Arrays.fill(wide, 6, wide.length, 0);
        wide[6+wideActual] = 1;
        if (step.consecutive()) support[wideActual]++;
        featureCpu += cpu()-start;
        for (int i = 0; i < wideModels.length; i++) {
            start = cpu();
            if (step.consecutive())
                wideModels[i].trainOnInstance(ActionModel.instance(wideHeader, previousWide, wideActual));
            ActionModel.probabilities(
                wideModels[i].getVotesForInstance(ActionModel.instance(wideHeader, wide, Double.NaN)), wideOdds[i]);
            wideCpu[i] += cpu()-start;
        }
        previousWide = wide;
        for (int i = 0; i < behaviors.length; i++) {
            start = cpu();
            behaviors[i].update(symbols, observations);
            hmmCpu[i] += cpu()-start;
        }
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

    /** CPU nanoseconds the arm shares across all horizons: only the components it actually reads. */
    long sharedCpu(Arm arm) {
        long shared = predictor.spaceCpu;
        if (arm.usesMoa() || arm.hmm() >= 0 || arm.wide()) shared += actions.featureCpu+featureCpu;
        if (arm.wide()) shared += wideCpu[arm == Arm.FAST ? 1 : 0];
        if (arm.usesMoa()) shared += actions.cpu[arm.forest() ? 1 : 0];
        if (arm.hmm() >= 0) shared += hmmCpu[arm.hmm()];
        if (arm.bayes() >= 0) shared += bayesCpu[arm.bayes()];
        if (arm == Arm.VISIT_BAYES) shared += activityBayesCpu;
        return shared;
    }

    double[] states() { return behaviors[1].posterior.clone(); }
    double move() { return behaviors[1].move; }
    double interact() { return behaviors[1].interact; }

    private static final class Behavior {
        final int count;
        final double[] posterior;
        final BaumWelchScaledLearner learner = new BaumWelchScaledLearner();
        final ObservationInteger moving = new ObservationInteger(1), interaction = new ObservationInteger(2);
        Hmm<ObservationInteger> hmm;
        double move, interact;
        Behavior(int count) {
            this.count = count;
            posterior = new double[count];
            learner.setNbIterations(3);
            hmm = seed();
        }
        Hmm<ObservationInteger> seed() {
            double[] initial = new double[count];
            double[][] transitions = new double[count][count];
            var emissions = new ArrayList<OpdfInteger>();
            double[][] priors = {{.8,.1,.1}, {.1,.8,.1}, {.1,.1,.8}, {.1,.45,.45}};
            Arrays.fill(initial, 1./count);
            for (int i = 0; i < count; i++) {
                Arrays.fill(transitions[i], .2/(count-1));
                transitions[i][i] = .8;
                emissions.add(new OpdfInteger(priors[count == 2 && i == 1 ? 3 : i]));
            }
            return new Hmm<>(initial, transitions, emissions);
        }
        void update(List<ObservationInteger> symbols, int observations) {
            if (observations % 120 == 0 && symbols.stream().map(x -> x.value).distinct().count() == 3)
                hmm = learner.learn(seed(), List.of(symbols));
            var slice = symbols.subList(Math.max(0, symbols.size()-16), symbols.size());
            if (!predict(slice)) {
                hmm = seed();
                if (!predict(slice)) throw new IllegalStateException("Invalid state probabilities");
            }
        }
        boolean predict(List<ObservationInteger> slice) {
            var filter = new ForwardBackwardScaledCalculator(slice, hmm);
            for (int s = 0; s < count; s++) posterior[s] = filter.alphaElement(slice.size()-1, s);
            move = interact = 0;
            for (int s = 0; s < count; s++) for (int j = 0; j < count; j++) {
                double next = posterior[s]*hmm.getAij(s, j);
                move += next*hmm.getOpdf(j).probability(moving);
                interact += next*hmm.getOpdf(j).probability(interaction);
            }
            return Double.isFinite(move+interact+Arrays.stream(posterior).sum());
        }
    }

    Forecast forecast(View view, int h, Arm arm, List<Prediction> visits) {
        if (arm == Arm.PROTECTED || h > 1 && (arm == Arm.ORIGINAL || arm.wide()))
            return actions.forecast(view, h, visits);
        boolean moaOn = actions.updates > 0 && arm.usesMoa();
        boolean hmmOn = arm.hmm() >= 0 && !arm.gated();
        double[] actionOdds = actions.odds[arm.forest() ? 1 : 0];
        double interact = hmmOn ? behaviors[arm.hmm()].interact : 0;
        double move = hmmOn ? behaviors[arm.hmm()].move : 0;
        double strength = arm.strength();
        if (h == 1) {
            if (arm.wide()) {
                var p = wideOdds[arm == Arm.FAST ? 1 : 0].clone();
                var options = new ArrayList<Option<String>>();
                for (int i = 0; i < p.length; i++) {
                    double bonus = arm == Arm.RARE && i > 0 && support[i] >= 5 && p[i] >= .30
                        && support[i] <= actions.updates/10 ? 1.4 : 1;
                    double vote = i == 0 || support[i] > 0 ? p[i]*bonus : .001;
                    options.add(new Option<>(ALL_ACTIONS.get(i), List.of(ALL_ACTIONS.get(i)), loss(vote)));
                }
                return new Forecast(plan(options), p, null, null, null, null, null);
            }
            var priors = view.predictions().getOrDefault(1, List.of()).stream()
                .filter(p -> ACTIONS.contains(p.outcome())).toList();
            var options = new ArrayList<Option<String>>();
            double none = 1-priors.stream().mapToDouble(Prediction::probability).max().orElse(0);
            var probabilities = new double[ACTIONS.size()];
            for (int i = 0; i < ACTIONS.size(); i++) {
                String name = ACTIONS.get(i);
                double p = i == 0 ? none : priors.stream().filter(v -> v.outcome().equals(name))
                    .mapToDouble(Prediction::probability).max().orElse(.001);
                double blend = Math.min(1, .8*strength);
                double cost = loss(moaOn ? (1-blend)*p+blend*actionOdds[i] : p)
                    + (hmmOn ? strength*.6*loss(i == 0 ? 1-interact : interact) : 0);
                probabilities[i] = Math.exp(-cost);
                options.add(new Option<>(name, List.of(name), cost));
            }
            double total = Arrays.stream(probabilities).sum();
            Arrays.setAll(probabilities, i -> probabilities[i]/total);
            String action = arm == Arm.ORIGINAL ? (priors.isEmpty() || priors.getFirst().probability() < .5
                ? "none" : priors.getFirst().outcome()) : plan(options);
            return new Forecast(action, probabilities, null, null, null, null, null);
        }
        var learned = view.plans().stream().filter(p -> p.horizonSeconds() == h && !p.actions().isEmpty()).toList();
        var sequences = learned.stream().filter(p -> p.actions().size() >= 2).toList();
        var activities = learned.stream().filter(p -> !p.observedEffect().startsWith("action:")).toList();
        if (arm.gated()) return gatedPlan(h, arm, view, visits, sequences, activities);
        var options = new ArrayList<Option<Prediction>>();
        var allStats = evidence.get(h);
        var stats = arm.bayes() < 0 || allStats == null ? null : allStats[arm.bayes()];
        Cell here = RuleLearner.position(view.sensors());
        for (int i = 0; i < visits.size(); i++) {
            var p = visits.get(i);
            Cell to = p.destination();
            double distance = Math.hypot(Math.hypot(here.x()-to.x(), here.z()-to.z()), here.y()-to.y());
            double travel = Math.min(2, distance/Math.max(8, 4.*h));
            double adjustment = stats == null ? 0 : stats.adjust(p.technique(), view.sensors().tick());
            double cost = 2.*i/Math.max(1, visits.size()-1) - strength*adjustment;
            if (hmmOn) cost += strength*(travel-.25)*.8*loss(move);
            double[] local = cellActions.get(to);
            if (moaOn && local != null) {
                double total = Arrays.stream(local).sum();
                double affinity = 0;
                for (int k = 0; k < local.length; k++) affinity += local[k]*actionOdds[k];
                cost -= strength*.8*Math.log((affinity+.2)/(total+1));
            } else if (moaOn) cost -= strength*.8*Math.log(.2);
            options.add(new Option<>(p, List.of("approach", p.outcome()), cost));
        }
        return new Forecast(null, null, plan(options),
            learnedPlan(sequences, moaOn, actionOdds, hmmOn, interact, strength),
            learnedPlan(activities, moaOn, actionOdds, hmmOn, interact, strength), null, null);
    }

    private Forecast gatedPlan(int h, Arm arm, View view, List<Prediction> visits, List<Plan> sequences, List<Plan> activities) {
        Prediction visit = visits.stream().findFirst().orElse(null), alternative = null;
        Plan activity = activities.stream().findFirst().orElse(null), challenger = null;
        if (!visits.isEmpty()) {
            var options = new ArrayList<Option<Prediction>>();
            for (int i = 0; i < visits.size(); i++) {
                var p = visits.get(i);
                var stats = evidence.get(h);
                double cost = 2.*i/Math.max(1, visits.size()-1);
                if (arm == Arm.VISIT_BAYES && stats != null)
                    cost -= 4*stats[1].adjust(p.technique(), view.sensors().tick());
                if (arm == Arm.LONG_COST && p.etaSeconds() >= 0)
                    cost += Math.min(2, Math.max(0, p.etaSeconds()/h-.5));
                if (arm == Arm.ACTIVITY_HMM && p.etaSeconds() >= 0)
                    cost += .8*loss(behaviors[1].move)*Math.min(1, p.etaSeconds()/h);
                options.add(new Option<>(p, List.of("approach", p.outcome()), cost));
            }
            alternative = plan(options);
        }
        if (!activities.isEmpty()) {
            var options = new ArrayList<Option<Plan>>();
            for (var p : activities) {
                double duration = Math.max(0, p.durationSeconds());
                double cost = loss(p.probability()) + Math.min(2, Math.max(0, duration/h-.5));
                if (arm == Arm.ACTIVITY_HMM)
                    cost = loss(p.probability()) + .5*loss(behaviors[1].interact)*Math.exp(-duration/5);
                if (arm == Arm.VISIT_BAYES) {
                    var stats = activityEvidence.get(h);
                    cost = loss(p.probability()) - (stats == null ? 0 :
                        4*stats.adjust(p.observedEffect(), view.sensors().tick()));
                }
                var steps = new ArrayList<>(p.actions());
                steps.add(p.observedEffect());
                options.add(new Option<>(p, steps, cost));
            }
            challenger = plan(options);
        }
        return new Forecast(null, null, alternative != null && advantage(h, arm, false) ? alternative : visit,
            sequences.stream().findFirst().orElse(null), challenger != null && advantage(h, arm, true) ? challenger : activity,
            alternative, challenger);
    }

    private boolean advantage(int h, Arm arm, boolean activity) {
        var counts = paired.get(h+":"+arm+":"+activity);
        return counts != null && counts[0]+counts[1] >= 5 && counts[0] >= counts[1]+3;
    }

    void compare(int h, Arm arm, boolean activity, boolean alternative, boolean baseline) {
        if (alternative != baseline)
            paired.computeIfAbsent(h+":"+arm+":"+activity, k -> new int[2])[alternative ? 0 : 1]++;
    }

    void matureActivities(int h, long tick, Map<String, Plan> plans, java.util.function.Predicate<Plan> hit) {
        if (plans.isEmpty()) return;
        long started = cpu();
        var stats = activityEvidence.computeIfAbsent(h, key -> new Evidence(5));
        stats.decay(tick);
        stats.total++;
        plans.forEach((key, plan) -> {
            double[] row = stats.techniques.computeIfAbsent(key, ignored -> new double[3]);
            row[0] += hit.test(plan) ? 1 : 0;
            row[1] += plan.probability();
            row[2]++;
        });
        activityBayesCpu += cpu()-started;
    }

    private Plan learnedPlan(List<Plan> plans, boolean moaOn, double[] actionOdds, boolean hmmOn, double interact, double strength) {
        var options = new ArrayList<Option<Plan>>();
        for (Plan p : plans) {
            var steps = new ArrayList<>(p.actions());
            if (!p.observedEffect().startsWith("action:")) steps.add(p.observedEffect());
            int first = ACTIONS.indexOf(p.actions().getFirst());
            double cost = loss(p.probability());
            if (moaOn && first > 0) cost += strength*.6*loss(actionOdds[first]);
            if (hmmOn) cost += strength*.5*steps.size()*loss(interact);
            options.add(new Option<>(p, steps, cost));
        }
        return plan(options);
    }

    private static double logit(double p) {
        p = Math.clamp(p, .000001, .999999);
        return Math.log(p/(1-p));
    }

    void mature(int h, long now, List<Prediction> candidates, Set<Cell> visited) {
        var best = new HashMap<String, Prediction>();
        candidates.forEach(p -> best.merge(p.technique(), p,
            (a,b) -> a.probability() >= b.probability() ? a : b));
        if (best.isEmpty()) return;
        var models = evidence.computeIfAbsent(h, key -> new Evidence[]{new Evidence(2), new Evidence(5), new Evidence(10)});
        for (int i = 0; i < models.length; i++) {
            long start = cpu();
            var stats = models[i];
            stats.decay(now);
            stats.total++;
            best.forEach((key,p) -> {
                double[] row = stats.techniques.computeIfAbsent(key, k -> new double[3]);
                row[0] += visited.contains(p.destination()) ? 1 : 0;
                row[1] += p.probability();
                row[2]++;
            });
            bayesCpu[i] += cpu()-start;
        }
    }

    /** Port of the five-minute half-life, Beta(3,3), clipped logit score-200 correction. */
    private static final class Evidence {
        final Map<String,double[]> techniques = new HashMap<>();
        final int minutes;
        long tick;
        double total;
        Evidence(int minutes) { this.minutes = minutes; }
        void decay(long now) {
            if (now == tick) return;
            double factor = Math.pow(2, (tick-now)/(1200.*minutes));
            total *= factor;
            techniques.values().forEach(row -> Arrays.setAll(row, i -> row[i]*factor));
            tick = now;
        }
        double adjust(String key, long now) {
            decay(now);
            double[] row = techniques.get(key);
            return row == null ? 0 : total/(total+200)*Math.clamp(
                logit((row[0]+3)/(row[2]+6))-logit((row[1]+3)/(row[2]+6)), -1.5, 1.5);
        }
    }
}
