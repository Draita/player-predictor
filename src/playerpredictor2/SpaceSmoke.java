package playerpredictor2;

import java.util.List;
import java.util.Map;
import playerpredictor2.Sensors.Snapshot;

/** Terrain fixtures exercise the real flood fill and its forecast connection. */
public final class SpaceSmoke {
    public static void main(String[] args) {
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
        var predictor = new PlayerPredictor2();
        predictor.observe(frame(0, 15, 20, 15), world, 0);
        predictor.observe(frame(120, 15, 5, 15), world, 0);
        var view = predictor.observe(frame(140, 5, 5, 5), world, 0);
        if (view.space() == null || !view.space().kind().equals("CAVE") || view.space().openings() != 1)
            throw new AssertionError("Expected cave and shaft: " + view.space());
        if (predictor.predict(view, 60).visit() == null || !predictor.predict(view, 60).visit().technique().equals("opening"))
            throw new AssertionError("Flood-fill opening did not reach prediction: " + view.predictions().get(60));
        System.out.println("Flood-fill cave shaft reached Player Predictor 2 as an opening forecast");
    }

    private static Snapshot frame(int t, int x, int y, int z) {
        return new Snapshot(t, x, y, z, Map.of(), Map.of(), List.of(), null, null);
    }
}
