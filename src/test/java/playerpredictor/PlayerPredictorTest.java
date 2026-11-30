package playerpredictor;

import static org.junit.jupiter.api.Assertions.*;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class PlayerPredictorTest {
    @Test
    void observePredictLoopReturnsFiveNormalisedActionProbabilities() {
        var world = FloodSpaceTest.terrain((x, y, z) -> x >= 0 && x <= 40 && z >= 0 && z <= 40 && (y == 0 || y == 1),
            FloodSpaceTest.NONE, FloodSpaceTest.EVERYWHERE);
        var predictor = new PlayerPredictor();
        for (int i = 0; i < 40; i++) {
            var frame = new Snapshot(20L * i, 2 + i % 30, 0, 5, Map.of("biome", "plains"), Map.of(), List.of(), null, null);
            var view = predictor.observe(frame, world, 0);
            var forecast = predictor.predict(view, 1);
            double[] p = forecast.actionProbabilities();
            assertEquals(5, p.length);
            double sum = 0;
            for (double v : p) { assertTrue(v >= 0 && v <= 1, "probability out of range: " + v); sum += v; }
            assertEquals(1.0, sum, 1e-9);
        }
    }

    @Test
    void floodFillCaveShaftReachesForecastAsOpening() {
        var world = new FloodSpace.World() {
            public boolean solid(int x, int y, int z) {
                return y < 20 && !(x >= 0 && x <= 29 && z >= 0 && z <= 29 && y >= 5 && y <= 10)
                    && !(x == 15 && z == 15 && y >= 5);
            }
            public boolean liquid(int x, int y, int z) { return false; }
            public boolean climbable(int x, int y, int z) { return x == 15 && z == 15 && y >= 5; }
            public int door(int x, int y, int z) { return 0; }
            public boolean glass(int x, int y, int z) { return false; }
            public double breakSeconds(int x, int y, int z) { return 1; }
            public int sky(int x, int y, int z) { return y >= 20 ? DIRECT : COVER; }
        };
        var predictor = new PlayerPredictor();
        predictor.observe(frame(0, 15, 20, 15), world, 0);
        predictor.observe(frame(120, 15, 5, 15), world, 0);
        var view = predictor.observe(frame(140, 5, 5, 5), world, 0);
        assertNotNull(view.space(), "no scan");
        assertEquals("CAVE", view.space().kind());
        assertEquals(1, view.space().openings());
        var visit = predictor.predict(view, 60).visit();
        assertNotNull(visit, "no visit forecast: " + view.predictions().get(60));
        assertEquals("opening", visit.technique());
    }

    private static Snapshot frame(int tick, int x, int y, int z) {
        return new Snapshot(tick, x, y, z, Map.of(), Map.of(), List.of(), null, null);
    }
}
