package playerpredictor2;

import static org.junit.jupiter.api.Assertions.*;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import playerpredictor2.Sensors.Snapshot;

class PlayerPredictor2Test {
    @Test
    void observePredictLoopReturnsFiveNormalisedActionProbabilities() {
        var world = FloodSpaceTest.terrain((x, y, z) -> x >= 0 && x <= 40 && z >= 0 && z <= 40 && (y == 0 || y == 1),
            FloodSpaceTest.NONE, FloodSpaceTest.EVERYWHERE);
        var predictor = new PlayerPredictor2();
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
}
