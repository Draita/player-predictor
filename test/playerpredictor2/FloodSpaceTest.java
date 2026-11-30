package playerpredictor2;

import static org.junit.jupiter.api.Assertions.*;

import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

class FloodSpaceTest {
    interface Air { boolean at(int x, int y, int z); }

    /** Air is passable; everything else is solid. Roof is COVER except skylight cells (DIRECT). Unloaded columns are solid and unexplored. */
    static FloodSpace.World terrain(Air air, Air skylight, Air loaded) {
        return new FloodSpace.World() {
            public boolean solid(int x, int y, int z) { return !air.at(x, y, z); }
            public boolean liquid(int x, int y, int z) { return false; }
            public boolean climbable(int x, int y, int z) { return false; }
            public int door(int x, int y, int z) { return 0; }
            public boolean glass(int x, int y, int z) { return false; }
            public double breakSeconds(int x, int y, int z) { return 1; }
            public boolean loaded(int x, int z) { return loaded.at(x, 0, z); }
            public int sky(int x, int y, int z) { return skylight.at(x, y, z) ? DIRECT : COVER; }
        };
    }

    static final Air NONE = (x, y, z) -> false;
    static final Air EVERYWHERE = (x, y, z) -> true;

    @Test
    void closedRoomIsRoomWithoutOpenings() {
        var world = terrain((x, y, z) -> x >= 0 && x <= 3 && z >= 0 && z <= 3 && (y == 0 || y == 1), NONE, EVERYWHERE);
        var scan = FloodSpace.scan(world, 2, 0, 2, List.of(), 0);
        assertEquals("ROOM", scan.kind());
        assertTrue(scan.complete());
        assertTrue(scan.openings().isEmpty());
        assertEquals(16, scan.visited());
    }

    @Test
    void caveWithOneSkylightIsCaveWithOneOpening() {
        // 21x21 floor is over the 400-cell room limit; one floor cell has open sky, so the fill exits through it once.
        var world = terrain((x, y, z) -> x >= 0 && x <= 20 && z >= 0 && z <= 20 && (y == 0 || y == 1),
            (x, y, z) -> x == 10 && z == 10 && y == 0, EVERYWHERE);
        var scan = FloodSpace.scan(world, 5, 0, 5, List.of(), 0);
        assertEquals("CAVE", scan.kind());
        assertTrue(scan.complete());
        assertEquals(1, scan.openings().size());
        var opening = scan.openings().getFirst();
        assertEquals(10, opening.pos().bx());
        assertEquals(10, opening.pos().bz());
    }

    @Test
    void unloadedNeighboursLeaveScanIncompleteAndUnknown() {
        // Columns x >= 6 are unloaded: solid for pathing, never entered, counted as unexplored.
        var world = terrain((x, y, z) -> x >= 0 && x <= 10 && z >= 0 && z <= 10 && (y == 0 || y == 1), NONE, (x, y, z) -> x <= 5);
        var scan = FloodSpace.scan(world, 2, 0, 2, List.of(), 0);
        assertEquals("UNKNOWN", scan.kind());
        assertFalse(scan.complete());
        assertTrue(scan.unexplored() > 0);
    }

    @Test
    void exitsAreListedOnlyForEnclosedSpaces() {
        var cave = terrain((x, y, z) -> x >= 0 && x <= 20 && z >= 0 && z <= 20 && (y == 0 || y == 1),
            (x, y, z) -> x == 10 && z == 10 && y == 0, EVERYWHERE);
        var memory = new FloodSpace.Memory();
        FloodSpace.observe(memory, cave, FloodSpace.Vec.cell(5, 0, 5), 0, new ArrayList<>(), 0);
        assertEquals(1, FloodSpace.exits(memory).size());

        var open = terrain((x, y, z) -> x >= 0 && x <= 3 && z >= 0 && z <= 3 && (y == 0 || y == 1), NONE, EVERYWHERE);
        var roomMemory = new FloodSpace.Memory();
        FloodSpace.observe(roomMemory, open, FloodSpace.Vec.cell(2, 0, 2), 0, new ArrayList<>(), 0);
        assertTrue(FloodSpace.exits(roomMemory).isEmpty());
    }
}
