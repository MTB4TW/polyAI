package players;

import core.Types;
import core.actions.Action;
import core.actions.unitactions.Attack;
import core.actions.unitactions.Capture;
import core.actions.unitactions.Move;
import core.actors.City;
import core.actors.units.Unit;
import core.game.Board;
import core.game.GameState;
import core.game.PythonEnv;
import players.heuristics.PolyfishScorer;
import utils.Vector2d;

/**
 * Puzzles for the polyfish port (players.PolyfishAgent, players.heuristics.PolyfishScorer): it captures when it can,
 * prefers a kill to a chip, steps onto the enemy capital before killing, and ends the turn when nothing scores above
 * END_TURN. Run from pol_env/Tribes with the engine on the classpath:
 *   java -cp out:lib/json.jar:<test classes> players.PolyfishAgentTest levels/phase2_pool_1v1/train/map_2p_010000.csv
 */
public final class PolyfishAgentTest {

    private static String duelLevel;
    private static int checks = 0;

    private PolyfishAgentTest() {}

    public static void main(String[] args) {
        if (args.length < 1) throw new IllegalArgumentException("usage: PolyfishAgentTest <two-tribe level csv>");
        duelLevel = args[0];
        testCapturesWhenItCan();
        testPrefersKillToChip();
        testStepsOntoTheCapitalBeforeKilling();
        testEndsTurnWhenNothingScores();
        testIgnoresUnexploredEnemies();
        System.out.println("PolyfishAgentTest: PASS (" + checks + " checks)");
    }

    /** A cleared board: all plain, no units, no stars, both tribes see everything, tribe 0 to move. */
    private static PythonEnv emptyDuel() {
        PythonEnv env = new PythonEnv();
        env.initFromLevel(duelLevel, 4321L, Types.GAME_MODE.CAPITALS);
        GameState gs = env.getGameState();
        Board b = gs.getBoard();
        for (int i = 0; i < 2; i++) for (Unit u : gs.getUnits(i)) gs.killUnit(u);
        for (int x = 0; x < b.getSize(); x++)
            for (int y = 0; y < b.getSize(); y++)
                if (b.getTerrainAt(x, y) != Types.TERRAIN.CITY) { b.setTerrainAt(x, y, Types.TERRAIN.PLAIN); b.setResourceAt(x, y, null); }
        for (int i = 0; i < 2; i++) {
            for (boolean[] row : gs.getTribe(i).getObsGrid()) java.util.Arrays.fill(row, true);
            gs.getTribe(i).setStars(0);
        }
        return env;
    }

    private static Unit place(GameState gs, int tribe, Types.UNIT type, int x, int y) {
        City home = (City) gs.getActor(gs.getTribe(tribe).getCapitalID());
        Unit u = Types.UNIT.createUnit(new Vector2d(x, y), 0, false, -1, tribe, type);
        gs.getBoard().addUnit(home, u);
        u.setStatus(Types.TURN_STATUS.FRESH);
        return u;
    }

    /** A free tile at distance >= 4 from both capitals, not on the board's edge. */
    private static Vector2d openSpot(GameState gs) {
        Board b = gs.getBoard();
        for (int x = 1; x < b.getSize() - 1; x++)
            for (int y = 1; y < b.getSize() - 1; y++) {
                Vector2d p = new Vector2d(x, y);
                boolean ok = true;
                for (int i = 0; i < 2; i++) {
                    Vector2d c = gs.getActor(gs.getTribe(i).getCapitalID()).getPosition();
                    if (Vector2d.chebychevDistance(p, c) < 4) ok = false;
                }
                if (ok) return p;
            }
        throw new AssertionError("no open spot on this map");
    }

    private static Action act(PythonEnv env) {
        env.recomputePlayerActions(0);
        return new PolyfishAgent(7L).act(env.getGameState(), null);
    }

    private static void testCapturesWhenItCan() {
        // Our warrior stands on the enemy capital; a weakened enemy warrior next to it could also be killed.
        PythonEnv env = emptyDuel();
        GameState gs = env.getGameState();
        Vector2d cap = gs.getActor(gs.getTribe(1).getCapitalID()).getPosition();
        place(gs, 0, Types.UNIT.WARRIOR, cap.x, cap.y);
        int nx = cap.x + (cap.x + 1 < gs.getBoard().getSize() ? 1 : -1);
        Unit weak = place(gs, 1, Types.UNIT.WARRIOR, nx, cap.y);
        weak.setCurrentHP(1);
        Action a = act(env);
        assertTrue(a instanceof Capture, "captures the enemy capital instead of killing: " + a);
        assertEq(PolyfishScorer.CAPTURE_CITY, PolyfishScorer.score(gs, a), "capture scores 100.1");
        env.stepByIndex(gs.getAllAvailableActions().indexOf(a));
        assertEq(0, gs.getActor(gs.getTribe(1).getCapitalID()).getTribeId(), "the enemy capital is ours");
    }

    private static void testPrefersKillToChip() {
        // Our warrior next to a 1-HP enemy warrior (a kill) and a full-health enemy defender (a chip).
        PythonEnv env = emptyDuel();
        GameState gs = env.getGameState();
        Vector2d p = openSpot(gs);
        place(gs, 0, Types.UNIT.WARRIOR, p.x, p.y);
        Unit weak = place(gs, 1, Types.UNIT.WARRIOR, p.x + 1, p.y);
        weak.setCurrentHP(1);
        Unit strong = place(gs, 1, Types.UNIT.DEFENDER, p.x - 1, p.y);
        Action a = act(env);
        assertTrue(a instanceof Attack, "attacks: " + a);
        assertEq(weak.getActorId(), ((Attack) a).getTargetId(), "kills the weak warrior rather than chipping the defender");
        double kill = PolyfishScorer.score(gs, a), chip = Double.NaN;
        for (Action o : gs.getAllAvailableActions())
            if (o instanceof Attack && ((Attack) o).getTargetId() == strong.getActorId()) chip = PolyfishScorer.score(gs, o);
        assertEq(PolyfishScorer.ATTACK_KILL, kill, "a kill in the open scores 75");
        assertTrue(chip == PolyfishScorer.ATTACK_CHIP || chip == PolyfishScorer.ATTACK_DAMAGE, "the defender is a chip/damage: " + chip);
        assertTrue(kill > chip, "kill > chip");
    }

    private static void testStepsOntoTheCapitalBeforeKilling() {
        // Our rider two tiles from the enemy capital, next to a 1-HP enemy warrior: polyfish steps onto the capital (99)
        // before killing (75), since a capital step is the setup for the win-condition capture.
        PythonEnv env = emptyDuel();
        GameState gs = env.getGameState();
        Board b = gs.getBoard();
        Vector2d cap = gs.getActor(gs.getTribe(1).getCapitalID()).getPosition();
        int dx = cap.x + 2 < b.getSize() ? 1 : -1;
        place(gs, 0, Types.UNIT.RIDER, cap.x + 2 * dx, cap.y);
        int wy = cap.y + 1 < b.getSize() ? cap.y + 1 : cap.y - 1;
        Unit weak = place(gs, 1, Types.UNIT.WARRIOR, cap.x + 2 * dx, wy);
        weak.setCurrentHP(1);
        Action a = act(env);
        assertTrue(a instanceof Move, "moves: " + a);
        Vector2d d = ((Move) a).getDestination();
        assertTrue(d.x == cap.x && d.y == cap.y, "onto the enemy capital: " + d);
        assertEq(PolyfishScorer.STEP_ENEMY_CAPITAL, PolyfishScorer.score(gs, a), "capital step scores 99");
    }

    private static void testEndsTurnWhenNothingScores() {
        // No units and no stars: only negative or zero-score actions are left, so the agent ends its turn.
        PythonEnv env = emptyDuel();
        Action a = act(env);
        assertEq(Types.ACTION.END_TURN, a.getActionType(), "ends the turn: " + a);
    }

    private static void testIgnoresUnexploredEnemies() {
        // An enemy unit next to our city on a tile we have not explored does not count as a threat to the summon.
        PythonEnv env = emptyDuel();
        GameState gs = env.getGameState();
        Vector2d home = gs.getActor(gs.getTribe(0).getCapitalID()).getPosition();
        int ex = home.x + (home.x + 2 < gs.getBoard().getSize() ? 2 : -2);
        place(gs, 1, Types.UNIT.WARRIOR, ex, home.y);
        gs.getTribe(0).setStars(10);
        advanceTicks(gs, 3);  // past polyfish's no-summon opening (turns 0 and 1)
        env.recomputePlayerActions(0);
        Action spawn = null;
        for (Action o : gs.getAllAvailableActions()) if (o.getActionType() == Types.ACTION.SPAWN) { spawn = o; break; }
        assertTrue(spawn != null, "a spawn is available");
        double seen = PolyfishScorer.score(gs, spawn);
        gs.getTribe(0).getObsGrid()[ex][home.y] = false;
        double unseen = PolyfishScorer.score(gs, spawn);
        assertTrue(Math.abs(seen - unseen - 15.0) < 1e-9, "the +15 threat bonus needs the enemy on an explored tile: " + (seen - unseen));
    }

    private static void advanceTicks(GameState gs, int n) {
        try {
            java.lang.reflect.Method m = GameState.class.getDeclaredMethod("incTick");
            m.setAccessible(true);
            for (int i = 0; i < n; i++) m.invoke(gs);
        } catch (ReflectiveOperationException e) {
            throw new AssertionError(e);
        }
    }

    private static void assertTrue(boolean ok, String what) {
        checks++;
        if (!ok) throw new AssertionError(what);
    }

    private static void assertEq(Object expected, Object actual, String what) {
        checks++;
        if (expected == null ? actual != null : !expected.equals(actual))
            throw new AssertionError(what + ": expected " + expected + " but was " + actual);
    }
}
