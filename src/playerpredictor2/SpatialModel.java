package playerpredictor2;

import java.util.*;
import playerpredictor2.PlayerPredictor.View;
import playerpredictor2.Sensors.Snapshot;

/** Flood-fill room memory, trail and openings feeding the original predictor. */
final class SpatialModel {
    long cpu;
    private final PlayerPredictor original = new PlayerPredictor(PlayerPredictor2.HORIZONS, PlayerPredictor.TECHNIQUES);
    private final FloodSpace.Memory rooms = new FloodSpace.Memory();
    private final List<FloodSpace.Vec> trail = new ArrayList<>();

    /** Without a world the original predictor runs blind: no scan and no openings. */
    View observe(Snapshot current, FloodSpace.World world, int blockBudget) {
        if (world == null) {
            original.scan = null;
            original.openings(List.of());
        } else {
            var here = FloodSpace.Vec.cell(current.x(), current.y(), current.z());
            trail.add(here);
            if (trail.size() > FloodSpace.TRAIL) trail.removeFirst();
            FloodSpace.observe(rooms, world, here, current.tick(), trail, blockBudget);
            original.scan = rooms.scan;
            original.openings(FloodSpace.exits(rooms));
            if (rooms.left != null) {
                original.leftThrough(rooms.left, current.tick());
                rooms.left = null;
            }
        }
        long start = PlayerPredictor2.cpu();
        View view = original.observe(current);
        cpu += PlayerPredictor2.cpu()-start;
        return view;
    }
}
