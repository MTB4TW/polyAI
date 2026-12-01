/*
 * Greedy Polyfish opponent for Tribes. The turn loop follows GreedyHeuristicAgent in
 * polyfish-rs/src/ai/heuristic_mcts.rs of Polyfish by HenBOMB and the Polyfish contributors
 * (https://github.com/HenBOMB/polyfish, commit 5ee3497, Apache License 2.0,
 * https://www.apache.org/licenses/LICENSE-2.0); the scoring is players.heuristics.PolyfishScorer. Rewritten in Java
 * for Tribes, with the end-of-turn rule changed as described below.
 */
package players;

import core.Types;
import core.actions.Action;
import core.actions.tribeactions.EndTurn;
import core.game.GameState;
import players.heuristics.PolyfishScorer;
import utils.ElapsedCpuTimer;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Plays one action per act() call: the legal action with the highest PolyfishScorer score (polyfish's greedy
 * teacher with TEMPERATURE_MOVE_THRESHOLD = 0, i.e. argmax, recomputed after every action). Ties are broken by a
 * seeded random choice, so games are reproducible from the agent seed.
 *
 * End of turn: polyfish removes EndTurn from the candidates whenever another move exists, so it plays until nothing
 * is left. In Tribes that would make it disband units, destroy buildings and buy early units (all scored below
 * EndTurn's 0), so here the turn ends as soon as no action scores above END_TURN (0). Everything polyfish ranks
 * above EndTurn is still played, suicide attacks (1) included.
 */
public class PolyfishAgent extends Agent {

    private Random rnd;

    public PolyfishAgent(long seed) {
        super(seed);
        rnd = new Random(seed);
    }

    @Override
    public void reset(long seed) {
        super.reset(seed);
        rnd = new Random(seed);
    }

    @Override
    public Agent copy() {
        return new PolyfishAgent(seed);
    }

    @Override
    public Action act(GameState gs, ElapsedCpuTimer ect) {
        return actAmong(gs, gs.getAllAvailableActions());
    }

    /** The best-scoring action among candidates, or END_TURN when none scores above it. */
    public Action actAmong(GameState gs, List<Action> candidates) {
        double best = PolyfishScorer.END_TURN;
        ArrayList<Action> bestActions = new ArrayList<>();
        Action endTurn = null;
        for (Action a : candidates) {
            if (a.getActionType() == Types.ACTION.END_TURN) { endTurn = a; continue; }
            double s = PolyfishScorer.score(gs, a);
            if (s > best + 1e-9) { best = s; bestActions.clear(); bestActions.add(a); }
            else if (bestActions.size() > 0 && Math.abs(s - best) <= 1e-9) bestActions.add(a);
        }
        if (bestActions.isEmpty()) return endTurn != null ? endTurn : new EndTurn(gs.getActiveTribeID());
        return bestActions.get(bestActions.size() == 1 ? 0 : rnd.nextInt(bestActions.size()));
    }
}
