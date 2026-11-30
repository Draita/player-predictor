package playerpredictor2;

import static org.junit.jupiter.api.Assertions.*;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.Test;
import playerpredictor2.Sensors.Snapshot;

class PlayerPredictorTest {
    static Snapshot frame(long tick, String hand, List<String> actions) {
        return new Snapshot(tick, 0, 64, 0, Map.of("hand", hand), Map.of(), actions, null, null);
    }

    @Test
    void repeatingFactThenActionBecomesEstablishedRule() {
        // Every 2400 ticks (120 s): holding a torch for the first 1200 ticks, and "use" 900 ticks in.
        // Torch windows always see the use inside the 60 s horizon, so the torch rule should establish.
        var predictor = new PlayerPredictor();
        PlayerPredictor.View view = null;
        for (long tick = 0; tick < 24_000; tick += 20) {
            long phase = tick % 2400;
            view = predictor.observe(frame(tick, phase < 1200 ? "torch" : "none", phase == 900 ? List.of("use") : List.of()));
        }
        // Rules are only listed for conditions true at the latest snapshot, so end in the torch phase.
        view = predictor.observe(frame(24_000, "torch", List.of()));
        var rule = view.rules().stream()
            .filter(r -> r.conditions().equals(List.of("hand=torch")) && r.outcome().equals("action:use") && r.seconds() == 60)
            .findFirst();
        assertTrue(rule.isPresent(), "rule not learned: " + view.rules());
        assertEquals("ESTABLISHED", rule.get().status());
        assertTrue(rule.get().probability() > .8, "probability " + rule.get().probability());
    }

    @Test
    void ticksMustIncrease() {
        var predictor = new PlayerPredictor();
        predictor.observe(frame(100, "torch", List.of()));
        var same = assertThrows(IllegalArgumentException.class, () -> predictor.observe(frame(100, "torch", List.of())));
        assertEquals("Ticks must increase", same.getMessage());
        assertThrows(IllegalArgumentException.class, () -> predictor.observe(frame(60, "torch", List.of())));
    }

    @Test
    void youngUsefulRuleSurvivesFullTable() {
        // 8000 settled rules of weight 10 plus one young rule of weight 1. Without probation the young rule
        // is the lowest-weight entry and gets evicted; with PP2_PROBATION default (.3) it keeps its slot.
        var predictor = new PlayerPredictor();
        var saved = new ArrayList<PlayerPredictor.Saved>();
        for (int i = 0; i < 8000; i++) {
            var settled = new PlayerPredictor.Score();
            settled.count = 50; settled.hits = 25; settled.positive = 25; settled.weight = 10;
            saved.add(new PlayerPredictor.Saved(new PlayerPredictor.Key(60, List.of("old=" + i), "action:old" + i), settled));
        }
        var young = new PlayerPredictor.Score();
        young.count = 3; young.hits = 2; young.positive = 2; young.weight = 1; young.error = .1; young.baseline = .5;
        var youngKey = new PlayerPredictor.Key(60, List.of("hand=torch"), "action:use");
        saved.add(new PlayerPredictor.Saved(youngKey, young));
        predictor.restore(new PlayerPredictor.Memory(0, Set.of(), saved));

        predictor.prune();

        var kept = predictor.memory().scores();
        assertEquals(7168, kept.size());
        assertTrue(kept.stream().anyMatch(s -> s.key().equals(youngKey)), "young rule evicted");
    }
}
