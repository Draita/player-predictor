package playerpredictor;

import java.util.List;
import java.util.Map;
import playerpredictor.PlayerPredictor.Cell;

/** The observation contract, independent of any game engine. */
public record Snapshot(long tick, int x, int y, int z, Map<String,String> facts,
                       Map<String,Integer> inventory, List<String> actions, Cell gaze, Cell raycast) {
    public Snapshot {
        facts = Map.copyOf(facts);
        inventory = Map.copyOf(inventory);
        actions = List.copyOf(actions);
    }
}
