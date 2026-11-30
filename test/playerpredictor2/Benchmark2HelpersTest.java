package playerpredictor2;

import static org.junit.jupiter.api.Assertions.*;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import playerpredictor2.Benchmark2.*;
import playerpredictor2.Sensors.Snapshot;

/** Matured-trial scoring is inline in Benchmark2's replay loop and has no helper to call, so it is not covered. */
class Benchmark2HelpersTest {
    static Frame frame(long tick, String dimension) {
        return new Frame(new Snapshot(tick, 0, 0, 0, Map.of(), Map.of(), List.of(), null, null), dimension);
    }

    @Test
    void matchesIsOrderedSubsequence() {
        assertTrue(Benchmark2.matches(List.of("a", "x", "b"), List.of("a", "b")));
        assertFalse(Benchmark2.matches(List.of("b", "a"), List.of("a", "b")));
    }

    @Test
    void ratioIsNullWithoutDenominator() {
        assertNull(Benchmark2.ratio(0, 0));
        assertEquals(0.75, Benchmark2.ratio(3, 4), 1e-12);
    }

    @Test
    void metricCountsPrecisionRecallBrierAndAveragePrecision() {
        var values = List.of(new Outcome(0.9, true), new Outcome(0.6, false), new Outcome(0.3, true));
        // 4 issued, 2 hits, 2 positives: precision 0.5, recall 1.0.
        var metric = Benchmark2.metric(values, 2, 2, 4);
        assertEquals(0.5, metric.precision(), 1e-12);
        assertEquals(1.0, metric.recall(), 1e-12);
        assertEquals((0.01 + 0.36 + 0.49) / 3, metric.brier(), 1e-9);
        // Sorted by p: hit@0.9 gives 1, miss@0.6 gives 0, hit@0.3 gives 2/3; divided by 2 positives.
        assertEquals((1 + 2.0 / 3) / 2, metric.averagePrecision(), 1e-9);
    }

    @Test
    void contiguousSplitsSegmentsOnGapOrDimensionChange() {
        var overworld0 = frame(0, "overworld");
        assertTrue(Benchmark2.contiguous(overworld0, frame(10, "overworld")));
        assertFalse(Benchmark2.contiguous(overworld0, frame(10, "nether")));
        assertFalse(Benchmark2.contiguous(overworld0, frame(20, "overworld")));
    }
}
