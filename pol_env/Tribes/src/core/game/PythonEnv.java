package core.game;

import core.Types;
import core.actions.Action;
import core.actions.cityactions.Build;
import core.actions.cityactions.ClearForest;
import core.actions.cityactions.CityAction;
import core.actions.cityactions.GrowForest;
import core.actions.cityactions.LevelUp;
import core.actions.cityactions.ResourceGathering;
import core.actions.cityactions.Spawn;
import core.actions.tribeactions.ResearchTech;
import core.actions.unitactions.Capture;
import core.actions.unitactions.Examine;
import core.actions.unitactions.Move;
import core.actors.City;
import core.actors.Tribe;
import core.actors.units.Battleship;
import core.actors.units.Boat;
import core.actors.units.Ship;
import core.actors.units.Unit;
import org.json.JSONArray;
import org.json.JSONObject;
import gui.GUI;
import gui.WindowInput;
import players.ActionController;
import players.KeyController;
import players.Agent;
import players.DoNothingAgent;

import java.util.ArrayList;
import java.util.Random;

/**
 * Minimal bridge for Python interop. Exposes init, list-actions, step-by-index, observation JSON, and status.
 */
public class PythonEnv {

    private GameState gs;
    private Random rnd;
    private GUI gui;
    private Game viewerGame;
    private boolean soloNoOpponentMode = false;
    private String loadedLevelFile = null;
    private Agent opponentAgent = null;
    private String opponentType = "simple";
    // Search opponents ("mcts", "rhea"): settings, read when the agent is (re)built at every initFromLevel.
    // Budget: forward-model calls per move (the engine's AlgParams.num_fmcalls default, as in Run/tournament.json).
    public static final int DEFAULT_SEARCH_FM_CALLS = 2000;
    // Search depth (MCTS tree+rollout length, RHEA individual length) and RHEA population: tournament.json values.
    public static final int SEARCH_DEPTH = 20;
    public static final int RHEA_POP_SIZE = 1;
    // Most actions a search opponent may take in one turn before its turn is ended for it (it never throws).
    public static final int SEARCH_MAX_ACTIONS_PER_TURN = 100;
    private int searchFmCalls = DEFAULT_SEARCH_FM_CALLS;
    // false (default): the search plans on gs.copy(tribe), the fogged view core.game.Game gives every agent.
    // true: it plans on the full state (a privileged, harder opponent).
    private boolean searchFullInformation = false;
    private Random searchCopySource = null;
    private int searchForcedEndTurns = 0;
    private int searchInfeasibleActions = 0;
    // Tribe the Python learner plays (combat seat swap, POLYVISION_COMBAT_LEAGUE_SWAP_PROB). 0 is the default and
    // keeps the original behaviour: stepByIndex plays the Java opponent's turns itself. With 1, the opponent
    // (tribe 0) moves first and Python asks for its turns with playOpponentTurn().
    private int controlledTribeId = 0;
    // Combat only, opt-in (POLYVISION_FOG_MEMORY=1): one FogMemory per tribe; null when off.
    private boolean fogMemoryEnabled = false;
    private boolean fogMemorySeeMoves = true;
    // Combat unit status (POLYVISION_UNIT_STATUS=1): unit JSON gains "maxHP", ATTACK actions gain the engine's
    // attack outcome. Off by default; when off every output is unchanged.
    private boolean combatDetail = false;
    // Combat tribe inputs (POLYVISION_TRIBE_INPUTS=1): each tribe's JSON gains "tribesMet" (the tribes it has met).
    private boolean tribesMetDetail = false;
    private FogMemory[] fogMemories = null;

    /**
     * Initialize from a CSV level file path (relative to CWD or absolute), seed, and game mode.
     */
    public void initFromLevel(String filename, long seed, Types.GAME_MODE gameMode) {
        this.rnd = new Random(seed);
        this.gs = new GameState(rnd, gameMode);
        this.gs.init(filename);
        this.loadedLevelFile = filename;

        // Start the turn for tribe 0, mirroring Game.processTurn preconditions
        Tribe t0 = gs.getTribe(0);
        gs.initTurn(t0);
        gs.computePlayerActions(t0);

        if (gs.getTribes() != null && gs.getTribes().length > 1) {
            setOpponentAgent(opponentType, seed);
        }
        resetFogMemory();
    }

    /**
     * Combat only: turn the fog memory (core.game.FogMemory) on or off. When on, every tribe remembers the enemy
     * units it has seen and infers where unseen ones can be; observationJson() then carries a "fogMemory" block for
     * the active tribe and the tactical search places remembered units it is sure about. Off by default; when off
     * nothing is tracked and every output is unchanged. Takes effect from the next initFromLevel.
     * @param seeMoves follow a watched move (the unit was visible, or had just attacked us) into the fog
     */
    /** Combat only: add max HP to units and the deterministic attack outcome to ATTACK actions in the JSON. */
    public void setCombatDetail(boolean enabled) { this.combatDetail = enabled; }

    public boolean getCombatDetail() { return combatDetail; }

    /** Combat tribe inputs: add each tribe's met tribes ("tribesMet") to the tribe JSON. */
    public void setTribesMetDetail(boolean enabled) { this.tribesMetDetail = enabled; }

    public void setFogMemory(boolean enabled, boolean seeMoves) {
        this.fogMemoryEnabled = enabled;
        this.fogMemorySeeMoves = seeMoves;
        if (gs != null) resetFogMemory();
    }

    public boolean getFogMemory() { return fogMemoryEnabled; }

    private void resetFogMemory() {
        fogMemories = null;
        if (!fogMemoryEnabled || gs == null || gs.getTribes() == null || gs.getTribes().length < 2) return;
        fogMemories = new FogMemory[gs.getTribes().length];
        for (int i = 0; i < fogMemories.length; i++) {
            fogMemories[i] = new FogMemory(i, fogMemorySeeMoves);
            fogMemories[i].reset(gs);
        }
    }

    /** Fog memory of a tribe (tests and diagnostics), or null when it is off. */
    public FogMemory getFogMemoryOf(int tribeId) {
        return fogMemories == null ? null : fogMemories[tribeId];
    }

    /** The fog-memory block for a tribe as JSON (what observationJson adds), or "{}" when it is off. */
    public String fogMemoryJson(int tribeId) {
        return fogMemories == null ? "{}" : fogMemories[tribeId].toJson(gs).toString();
    }

    /**
     * Diagnostic/test-support API to access the internal GameState instance for test assertions.
     * Never exposed as a policy-visible observation input.
     */
    public GameState getGameState() {
        return this.gs;
    }

    public int getActiveTribeID() {
        return gs.getActiveTribeID();
    }

    public void setActiveTribeID(int tribeId) {
        gs.getBoard().setActiveTribeID(tribeId);
        // Recompute actions for the new active tribe
        Tribe newActiveTribe = gs.getTribe(tribeId);
        gs.computePlayerActions(newActiveTribe);
    }

    /**
     * Diagnostic/test-support API to force action recomputation for a tribe after state modification in tests.
     * Never exposed as a policy-visible observation input.
     */
    public void recomputePlayerActions(int tribeId) {
        Tribe t = gs.getTribe(tribeId);
        if (t != null) {
            gs.forceComputePlayerActions(t);
        }
    }

    public int getTick() {
        return gs.getTick();
    }

    /**
     * Enables/disables single-tribe continuation mode.
     * When enabled and a map has exactly one tribe, END_TURN will keep the game
     * advancing instead of stopping at immediate SCORE-mode game-over.
     */
    public void setSoloNoOpponentMode(boolean enabled) {
        this.soloNoOpponentMode = enabled;
    }

    public boolean getSoloNoOpponentMode() {
        return soloNoOpponentMode;
    }

    public void setOpponentAgent(String type, long seed) {
        this.opponentType = type;
        if ("simple".equalsIgnoreCase(type)) {
            this.opponentAgent = new players.SimpleAgent(seed);
        } else if ("random".equalsIgnoreCase(type)) {
            this.opponentAgent = new players.RandomAgent(seed);
        } else if ("donothing".equalsIgnoreCase(type)) {
            this.opponentAgent = new players.DoNothingAgent(seed);
        } else if ("mcts".equalsIgnoreCase(type)) {
            // As Run.getAgent(MCTS) with tournament.json (Search Depth 20, Rollouts false, Force End false).
            players.mcts.MCTSParams p = new players.mcts.MCTSParams();
            p.stop_type = p.STOP_FMCALLS;
            p.num_fmcalls = searchFmCalls;
            p.heuristic_method = p.DIFF_HEURISTIC;
            p.PRIORITIZE_ROOT = true;
            p.ROLLOUT_LENGTH = SEARCH_DEPTH;
            p.FORCE_TURN_END = p.ROLLOUT_LENGTH + 1;
            p.ROLOUTS_ENABLED = false;
            this.opponentAgent = new players.mcts.MCTSPlayer(seed, p);
        } else if ("rhea".equalsIgnoreCase(type)) {
            // As Run.getAgent(RHEA) with tournament.json (Search Depth 20, Population Size 1).
            players.rhea.RHEAParams p = new players.rhea.RHEAParams();
            p.stop_type = p.STOP_FMCALLS;
            p.num_fmcalls = searchFmCalls;
            p.heuristic_method = p.DIFF_HEURISTIC;
            p.INDIVIDUAL_LENGTH = SEARCH_DEPTH;
            p.FORCE_TURN_END = p.INDIVIDUAL_LENGTH + 1;
            p.POP_SIZE = RHEA_POP_SIZE;
            this.opponentAgent = new players.rhea.RHEAAgent(seed, p);
        } else if ("polyfish".equalsIgnoreCase(type)) {
            // Greedy port of polyfish's move scorer (players.PolyfishAgent); plays its own fogged view like MCTS/RHEA.
            this.opponentAgent = new players.PolyfishAgent(seed);
        } else {
            this.opponentAgent = null;
        }
        // Copies the search makes draw their randomness from here, so its games are reproducible from the seed.
        this.searchCopySource = playsOwnView() ? new Random(seed * 0x9E3779B97F4A7C15L + 0x5DEECE66DL) : null;
        this.searchForcedEndTurns = 0;
        this.searchInfeasibleActions = 0;
    }

    /** The opponent is a forward-model search (MCTS or RHEA). */
    public boolean isSearchOpponent() {
        return "mcts".equalsIgnoreCase(opponentType) || "rhea".equalsIgnoreCase(opponentType);
    }

    /**
     * The opponent acts on its own copy of the state, fogged for its tribe unless full information is on, refreshed
     * after every action (MCTS, RHEA and polyfish). SimpleAgent and the others act on the live state.
     */
    public boolean playsOwnView() {
        return isSearchOpponent() || "polyfish".equalsIgnoreCase(opponentType);
    }

    /** Forward-model calls per move for search opponents; takes effect at the next setOpponentAgent/initFromLevel. */
    public void setSearchOpponentBudget(int fmCalls) {
        if (fmCalls < 1) throw new IllegalArgumentException("search budget must be >= 1 forward-model call");
        this.searchFmCalls = fmCalls;
    }

    public int getSearchOpponentBudget() { return searchFmCalls; }

    /** Search opponents plan on the full state (true) or on their own fogged view (false, the default). */
    public void setSearchOpponentFullInformation(boolean full) { this.searchFullInformation = full; }

    public boolean getSearchOpponentFullInformation() { return searchFullInformation; }

    /** Turns this game the search opponent did not end itself within SEARCH_MAX_ACTIONS_PER_TURN actions. */
    public int getSearchForcedEndTurns() { return searchForcedEndTurns; }

    /** Actions the search opponent returned that were not feasible in the real state (replaced by END_TURN). */
    public int getSearchInfeasibleActions() { return searchInfeasibleActions; }

    /** The opponent's construction, for evaluation configs (JSON). */
    public String opponentConfigJson() {
        JSONObject o = new JSONObject();
        o.put("type", opponentType);
        if ("mcts".equalsIgnoreCase(opponentType)) {
            o.put("agent", "players.mcts.MCTSPlayer");
            o.put("heuristic", "DIFF_HEURISTIC");
            o.put("rollouts", false);
            o.put("rollout_length", SEARCH_DEPTH);
            o.put("prioritize_root", true);
            o.put("k", new players.mcts.MCTSParams().K);
        } else if ("rhea".equalsIgnoreCase(opponentType)) {
            players.rhea.RHEAParams d = new players.rhea.RHEAParams();
            o.put("agent", "players.rhea.RHEAAgent");
            o.put("heuristic", "DIFF_HEURISTIC");
            o.put("individual_length", SEARCH_DEPTH);
            o.put("population_size", RHEA_POP_SIZE);
            o.put("mutation_rate", d.MUTATION_RATE);
        } else if ("polyfish".equalsIgnoreCase(opponentType)) {
            o.put("agent", "players.PolyfishAgent");
            o.put("scorer", "players.heuristics.PolyfishScorer (port of HenBOMB/polyfish score_move, Apache-2.0)");
            o.put("turn", "greedy argmax per action, seeded tie-break; turn ends when no action scores above END_TURN (0)");
            o.put("full_information", searchFullInformation);
            o.put("observation", searchFullInformation
                    ? "full state copy (sees every unit and tile)"
                    : "fogged copy gs.copy(tribe): unseen tiles are FOG and unseen enemy units/cities are removed, as core.game.Game gives agents");
            o.put("max_actions_per_turn", SEARCH_MAX_ACTIONS_PER_TURN);
            o.put("seeding", "agent seeded with the episode seed; state copies seeded from it");
        } else if ("simple".equalsIgnoreCase(opponentType)) {
            o.put("agent", "players.SimpleAgent");
            o.put("observation", "full live state (PythonEnv passes the game state itself)");
        }
        if (isSearchOpponent()) {
            o.put("budget_type", "forward_model_calls_per_move");
            o.put("budget", searchFmCalls);
            o.put("full_information", searchFullInformation);
            o.put("observation", searchFullInformation
                    ? "full state copy (sees every unit and tile)"
                    : "fogged copy gs.copy(tribe): unseen tiles are FOG and unseen enemy units/cities are removed, as core.game.Game gives agents");
            o.put("max_actions_per_turn", SEARCH_MAX_ACTIONS_PER_TURN);
            o.put("seeding", "agent seeded with the episode seed; state copies seeded from it");
        }
        return o.toString();
    }

    public Agent getOpponentAgent() {
        return opponentAgent;
    }

    public boolean isDone() {
        return gs.isGameOver();
    }

    public String getGameMode() {
        return gs.getGameMode().toString();
    }

    public int[] getScores() {
        Tribe[] tribes = gs.getTribes();
        int[] scores = new int[tribes.length];
        for (int i = 0; i < tribes.length; i++) scores[i] = tribes[i].getScore();
        return scores;
    }

    /**
     * Returns each available action encoded as a JSON string: {idx, type, repr}
     */
    public java.util.List<String> listActionsJson() {
        ArrayList<Action> acts = gs.getAllAvailableActions();
        ArrayList<String> out = new ArrayList<>(acts.size());
        for (int i = 0; i < acts.size(); i++) {
            JSONObject jo = buildActionJsonObject(acts.get(i), i);
            out.add(jo.toString());
        }
        return out;
    }

    /**
     * Returns all available actions encoded as one JSON array string.
     * Each array element is the same action-object payload used by listActionsJson(),
     * preserving the exact order.
     */
    public String listActionsJsonBatch() {
        ArrayList<Action> acts = gs.getAllAvailableActions();
        JSONArray arr = new JSONArray();
        for (int i = 0; i < acts.size(); i++) {
            arr.put(buildActionJsonObject(acts.get(i), i));
        }
        return arr.toString();
    }

    private JSONObject buildActionJsonObject(Action a, int idx) {
        JSONObject jo = new JSONObject();
        jo.put("idx", idx);
        jo.put("type", a.getActionType().toString());
        jo.put("repr", a.toString());
        jo.put("schema_version", 1);
        addStructuredActionFields(jo, a);
        return jo;
    }

    private void addStructuredActionFields(JSONObject jo, Action a) {
        if (a == null) return;
        jo.put("star_cost", computeActionStarCost(a));
        DiplomacyJson.addActionFields(jo, a, gs);  // 2.15 rules Diplomacy actions only

        if (a instanceof Move) {
            Move m = (Move) a;
            jo.put("unit_id", m.getUnitId());
            Unit u = safeGetUnit(m.getUnitId());
            if (u != null) {
                jo.put("src_x", u.getPosition().x);
                jo.put("src_y", u.getPosition().y);
            }
            if (m.getDestination() != null) {
                jo.put("dst_x", m.getDestination().x);
                jo.put("dst_y", m.getDestination().y);
                jo.put("target_x", m.getDestination().x);
                jo.put("target_y", m.getDestination().y);
            }
            return;
        }

        if (a instanceof Capture) {
            Capture c = (Capture) a;
            jo.put("unit_id", c.getUnitId());
            jo.put("capture_type", c.getCaptureType() != null ? c.getCaptureType().toString() : JSONObject.NULL);
            jo.put("target_city_id", c.getTargetCity());
            Unit u = safeGetUnit(c.getUnitId());
            if (u != null) {
                jo.put("src_x", u.getPosition().x);
                jo.put("src_y", u.getPosition().y);
            }
            City city = safeGetCity(c.getTargetCity());
            if (city != null) {
                jo.put("target_x", city.getPosition().x);
                jo.put("target_y", city.getPosition().y);
                jo.put("target_city_tile", city.getPosition().x * gs.getBoard().getSize() + city.getPosition().y);
            } else if (u != null) {
                // Village capture target is current unit tile.
                jo.put("target_x", u.getPosition().x);
                jo.put("target_y", u.getPosition().y);
                jo.put("target_city_tile", u.getPosition().x * gs.getBoard().getSize() + u.getPosition().y);
            }
            return;
        }

        if (a instanceof Spawn) {
            Spawn s = (Spawn) a;
            addCityFields(jo, s);
            jo.put("unit_type", s.getUnitType() != null ? s.getUnitType().toString() : JSONObject.NULL);
            City city = safeGetCity(s.getCityId());
            if (city != null) {
                jo.put("src_x", city.getPosition().x);
                jo.put("src_y", city.getPosition().y);
                jo.put("target_x", city.getPosition().x);
                jo.put("target_y", city.getPosition().y);
            }
            return;
        }

        if (a instanceof ResourceGathering) {
            ResourceGathering rg = (ResourceGathering) a;
            addCityFields(jo, rg);
            jo.put("resource_type", rg.getResource() != null ? rg.getResource().toString() : JSONObject.NULL);
            putTargetFieldsFromCityAction(jo, rg);
            return;
        }

        if (a instanceof Build) {
            Build b = (Build) a;
            addCityFields(jo, b);
            jo.put("building_type", b.getBuildingType() != null ? b.getBuildingType().toString() : JSONObject.NULL);
            putTargetFieldsFromCityAction(jo, b);
            return;
        }

        if (a instanceof ClearForest) {
            ClearForest cf = (ClearForest) a;
            addCityFields(jo, cf);
            putTargetFieldsFromCityAction(jo, cf);
            return;
        }

        if (a instanceof GrowForest) {
            GrowForest gf = (GrowForest) a;
            addCityFields(jo, gf);
            putTargetFieldsFromCityAction(jo, gf);
            return;
        }

        if (a instanceof LevelUp) {
            LevelUp lu = (LevelUp) a;
            addCityFields(jo, lu);
            jo.put("levelup_choice", lu.getBonus() != null ? lu.getBonus().toString() : JSONObject.NULL);
            putTargetFieldsFromCityAction(jo, lu);
            City city = safeGetCity(lu.getCityId());
            if (city != null) {
                jo.put("src_x", city.getPosition().x);
                jo.put("src_y", city.getPosition().y);
                if (!jo.has("target_x")) {
                    jo.put("target_x", city.getPosition().x);
                    jo.put("target_y", city.getPosition().y);
                }
            }
            return;
        }

        if (a instanceof ResearchTech) {
            ResearchTech rt = (ResearchTech) a;
            jo.put("tribe_id", rt.getTribeId());
            jo.put("tech_type", rt.getTech() != null ? rt.getTech().toString() : JSONObject.NULL);
            return;
        }

        if (a instanceof Examine) {
            Examine ex = (Examine) a;
            jo.put("unit_id", ex.getUnitId());
            Unit u = safeGetUnit(ex.getUnitId());
            if (u != null) {
                jo.put("src_x", u.getPosition().x);
                jo.put("src_y", u.getPosition().y);
                jo.put("target_x", u.getPosition().x);
                jo.put("target_y", u.getPosition().y);
            }
            return;
        }

        if (a instanceof core.actions.unitactions.Attack) {
            core.actions.unitactions.Attack att = (core.actions.unitactions.Attack) a;
            jo.put("unit_id", att.getUnitId());
            jo.put("target_unit_id", att.getTargetId());
            Unit attacker = safeGetUnit(att.getUnitId());
            if (attacker != null) {
                jo.put("src_x", attacker.getPosition().x);
                jo.put("src_y", attacker.getPosition().y);
            }
            Unit defender = safeGetUnit(att.getTargetId());
            if (defender != null) {
                jo.put("dst_x", defender.getPosition().x);
                jo.put("dst_y", defender.getPosition().y);
                jo.put("target_x", defender.getPosition().x);
                jo.put("target_y", defender.getPosition().y);
            }
            if (combatDetail && attacker != null && defender != null) {
                // Engine damage formula (deterministic): what this attack does, as the tactical search computes it.
                utils.Pair<Integer, Integer> r = core.actions.unitactions.command.AttackCommand.computeAttackResults(attacker, defender, gs, false);
                boolean kills = r.getFirst() >= defender.getCurrentHP();
                boolean retaliates = !kills && utils.Vector2d.chebychevDistance(attacker.getPosition(), defender.getPosition()) <= defender.RANGE;
                int retaliation = retaliates ? r.getSecond() : 0;
                jo.put("attack_damage", r.getFirst());
                jo.put("attack_retaliation", retaliation);
                jo.put("attack_kills", kills);
                jo.put("attack_attacker_dies", retaliates && retaliation >= attacker.getCurrentHP());
            }
            return;
        }

        if (a instanceof core.actions.unitactions.Recover) {
            core.actions.unitactions.Recover rec = (core.actions.unitactions.Recover) a;
            jo.put("unit_id", rec.getUnitId());
            Unit u = safeGetUnit(rec.getUnitId());
            if (u != null) {
                jo.put("src_x", u.getPosition().x);
                jo.put("src_y", u.getPosition().y);
                jo.put("target_x", u.getPosition().x);
                jo.put("target_y", u.getPosition().y);
            }
            return;
        }

        if (a instanceof core.actions.unitactions.MakeVeteran) {
            core.actions.unitactions.MakeVeteran mv = (core.actions.unitactions.MakeVeteran) a;
            jo.put("unit_id", mv.getUnitId());
            Unit u = safeGetUnit(mv.getUnitId());
            if (u != null) {
                jo.put("src_x", u.getPosition().x);
                jo.put("src_y", u.getPosition().y);
                jo.put("target_x", u.getPosition().x);
                jo.put("target_y", u.getPosition().y);
            }
            return;
        }

        if (a instanceof core.actions.tribeactions.BuildRoad) {
            core.actions.tribeactions.BuildRoad br = (core.actions.tribeactions.BuildRoad) a;
            if (br.getPosition() != null) {
                jo.put("src_x", br.getPosition().x);
                jo.put("src_y", br.getPosition().y);
                jo.put("target_x", br.getPosition().x);
                jo.put("target_y", br.getPosition().y);
            }
            return;
        }

        // Action families the Python wrapper offers only when asked (POLYVISION_COMBAT_EXTRA_ACTIONS): their tiles.
        if (a instanceof core.actions.cityactions.BurnForest || a instanceof core.actions.cityactions.Destroy) {
            addCityFields(jo, (CityAction) a);
            putTargetFieldsFromCityAction(jo, (CityAction) a);
            return;
        }
        if (a instanceof core.actions.unitactions.Disband || a instanceof core.actions.unitactions.HealOthers) {
            int unitId = ((core.actions.unitactions.UnitAction) a).getUnitId();
            jo.put("unit_id", unitId);
            Unit u = safeGetUnit(unitId);
            if (u != null) {
                jo.put("src_x", u.getPosition().x);
                jo.put("src_y", u.getPosition().y);
                jo.put("target_x", u.getPosition().x);
                jo.put("target_y", u.getPosition().y);
            }
            return;
        }
        if (a instanceof core.actions.unitactions.Convert) {
            core.actions.unitactions.Convert cv = (core.actions.unitactions.Convert) a;
            jo.put("unit_id", cv.getUnitId());
            jo.put("target_unit_id", cv.getTargetId());
            Unit u = safeGetUnit(cv.getUnitId());
            Unit t = safeGetUnit(cv.getTargetId());
            if (u != null) {
                jo.put("src_x", u.getPosition().x);
                jo.put("src_y", u.getPosition().y);
            }
            if (t != null) {
                jo.put("target_x", t.getPosition().x);
                jo.put("target_y", t.getPosition().y);
            }
            return;
        }
        if (a instanceof core.actions.tribeactions.SendStars) {
            core.actions.tribeactions.SendStars ss = (core.actions.tribeactions.SendStars) a;
            jo.put("tribe_id", ss.getTribeId());
            jo.put("target_tribe_id", ss.getTargetID());
            jo.put("num_stars", ss.getNumStars());
            return;
        }
        if (a instanceof core.actions.tribeactions.DeclareWar) {
            core.actions.tribeactions.DeclareWar dw = (core.actions.tribeactions.DeclareWar) a;
            jo.put("tribe_id", dw.getTribeId());
            jo.put("target_tribe_id", dw.getTargetID());
        }
    }

    private int computeActionStarCost(Action a) {
        if (a == null) return 0;
        int diplomacyCost = DiplomacyJson.starCost(a, gs);  // 2.15 rules Diplomacy actions only
        if (diplomacyCost >= 0) return diplomacyCost;
        if (a instanceof Spawn) {
            Spawn s = (Spawn) a;
            return s.getUnitType() != null ? s.getUnitType().getCost() : 0;
        }
        if (a instanceof Build) {
            Build b = (Build) a;
            return b.getBuildingType() != null ? b.getBuildingType().getCost() : 0;
        }
        if (a instanceof ResearchTech) {
            ResearchTech rt = (ResearchTech) a;
            if (rt.getTech() != null) {
                Tribe t = gs.getTribe(rt.getTribeId());
                if (t != null) {
                    return rt.getTech().getCost(t.getNumCities(), t.getTechTree());
                }
            }
            return 0;
        }
        if (a instanceof ResourceGathering) {
            ResourceGathering rg = (ResourceGathering) a;
            return rg.getResource() != null ? rg.getResource().getCost() : 0;
        }
        if (a instanceof GrowForest) {
            return core.TribesConfig.GROW_FOREST_COST;
        }
        if (a instanceof core.actions.cityactions.BurnForest) {
            return core.TribesConfig.burnForestCost();
        }
        if (a instanceof core.actions.tribeactions.BuildRoad) {
            return core.TribesConfig.roadCost();
        }
        if (a instanceof core.actions.tribeactions.SendStars) {
            return ((core.actions.tribeactions.SendStars) a).getNumStars();  // the stars given away
        }
        if (a instanceof core.actions.unitactions.Upgrade) {
            core.actions.unitactions.Upgrade u = (core.actions.unitactions.Upgrade) a;
            Unit unit = safeGetUnit(u.getUnitId());
            if (unit != null) {
                if (unit.getType() == Types.UNIT.BOAT) return Types.UNIT.SHIP.getCost();
                if (unit.getType() == Types.UNIT.SHIP) return Types.UNIT.BATTLESHIP.getCost();
            }
            return 0;
        }
        return 0;
    }

    private void addCityFields(JSONObject jo, CityAction action) {
        int cityId = action.getCityId();
        jo.put("city_id", cityId);
        City city = safeGetCity(cityId);
        if (city != null) {
            jo.put("city_x", city.getPosition().x);
            jo.put("city_y", city.getPosition().y);
            jo.put("src_x", city.getPosition().x);
            jo.put("src_y", city.getPosition().y);
            jo.put("city_tile", city.getPosition().x * gs.getBoard().getSize() + city.getPosition().y);
        }
    }

    private void putTargetFieldsFromCityAction(JSONObject jo, CityAction action) {
        if (action.getTargetPos() == null) return;
        int tx = action.getTargetPos().x;
        int ty = action.getTargetPos().y;
        jo.put("target_x", tx);
        jo.put("target_y", ty);
        jo.put("target_tile", tx * gs.getBoard().getSize() + ty);
    }

    private Unit safeGetUnit(int unitId) {
        try {
            Object actor = gs.getActor(unitId);
            if (actor instanceof Unit) return (Unit) actor;
        } catch (Exception ignored) {}
        return null;
    }

    private City safeGetCity(int cityId) {
        try {
            Object actor = gs.getActor(cityId);
            if (actor instanceof City) return (City) actor;
        } catch (Exception ignored) {}
        return null;
    }

    public int actionCount() {
        return gs.getAllAvailableActions().size();
    }

    // ---------------------------------------------------------------------------------------------
    // Search support for oracle/lookahead diagnostics (tools/evaluate_search_policy.py).
    // These methods only operate on copies of the state; the live game is never modified.
    // fullInformation=false copies with the active tribe's fog applied (fogged tiles become FOG),
    // so a search sees only what the player can see. fullInformation=true is a privileged oracle.
    // ---------------------------------------------------------------------------------------------

    private GameState searchCopy(boolean fullInformation) {
        return fullInformation ? gs.copy() : gs.copy(gs.getActiveTribeID());
    }

    /** Heuristic features of the current state (see Phase1SptHeuristic.FEATURE_NAMES). */
    public double[] heuristicFeatures(int turnsRemaining, boolean fullInformation) {
        double[] zeros = new double[players.heuristics.Phase1SptHeuristic.NUM_FEATURES];
        players.heuristics.Phase1SptHeuristic h = new players.heuristics.Phase1SptHeuristic(
                gs.getActiveTribeID(), zeros, turnsRemaining, gs.getTick());
        return h.features(searchCopy(fullInformation));
    }

    /**
     * One-step lookahead: for every action in the current action list (same indices as listActionsJson /
     * stepByIndex), the heuristic value of the state after applying it. END_TURN is scored as the current state
     * (stopping now), so a non-END_TURN action is preferred only if it strictly improves the value.
     * Infeasible actions in the (possibly fogged) copy score -Infinity.
     */
    public double[] lookaheadScores(double[] weights, int turnsRemaining, boolean fullInformation) {
        return lookaheadScoresImpl(weights, turnsRemaining, fullInformation, false, 0L);
    }

    /**
     * Same as lookaheadScores, but reproducible and cheap to transfer. State copies are created with an unseeded
     * java.util.Random, so actions with random outcomes (EXAMINE ruins, LEVEL_UP with EXPLORER, ...) score
     * differently on every call. Here the copy for action i is reseeded with seed * 1000003 + i before the action is
     * applied, so equal (state, seed) give equal scores. The scores are returned as big-endian IEEE-754 doubles in
     * one byte[] (a single Py4J transfer instead of one round trip per element).
     */
    public byte[] lookaheadScoresSeededPacked(double[] weights, int turnsRemaining, boolean fullInformation, long seed) {
        double[] scores = lookaheadScoresImpl(weights, turnsRemaining, fullInformation, true, seed);
        java.nio.ByteBuffer buf = java.nio.ByteBuffer.allocate(8 * scores.length);
        for (double v : scores) buf.putDouble(v);
        return buf.array();
    }

    private double[] lookaheadScoresImpl(double[] weights, int turnsRemaining, boolean fullInformation,
                                         boolean seeded, long seed) {
        ArrayList<Action> acts = gs.getAllAvailableActions();
        int me = gs.getActiveTribeID();
        players.heuristics.Phase1SptHeuristic h =
                new players.heuristics.Phase1SptHeuristic(me, weights, turnsRemaining, gs.getTick());
        double base = h.evaluateState(searchCopy(fullInformation));
        double[] out = new double[acts.size()];
        for (int i = 0; i < acts.size(); i++) {
            Action a = acts.get(i);
            if (a.getActionType() == Types.ACTION.END_TURN) {
                out[i] = base;
                continue;
            }
            try {
                GameState s = searchCopy(fullInformation);
                if (seeded) s.getRandomGenerator().setSeed(seed * 1000003L + i);
                if (!a.isFeasible(s)) {
                    out[i] = Double.NEGATIVE_INFINITY;
                    continue;
                }
                s.advance(a, true);
                out[i] = h.evaluateState(s);
            } catch (RuntimeException e) {
                out[i] = Double.NEGATIVE_INFINITY;
            }
        }
        return out;
    }

    /**
     * Combat tactical search (players.heuristics.CombatTactics) for the active tribe, on a copy with its fog.
     * @param allowed raw action indices the caller may choose (the wrapper's legal set)
     * @return the raw index of the first action of the best tactical sequence, or -1 when no tactical sequence
     *         improves on stopping now (leave the decision to the policy)
     */
    public int tacticalChooseIndex(double[] weights, int[] allowed, int depth, int beam, int radius, long seed) {
        if (allowed == null || allowed.length == 0) return -1;
        players.heuristics.CombatTactics t = new players.heuristics.CombatTactics(gs.getActiveTribeID(), weights, radius);
        GameState root = searchCopy(false);
        if (fogMemories != null) players.heuristics.CombatTactics.addRememberedUnits(root, fogMemories[gs.getActiveTribeID()]);
        root.getRandomGenerator().setSeed(seed);
        return t.chooseIndex(root, gs.getAllAvailableActions(), allowed, depth, beam, seed);
    }

    /**
     * Play-time analysis by the combat tactical search for the active tribe on its fogged view (see
     * CombatTactics.analyze): best line and what it achieves, the value of stopping now, and the value of the line
     * that starts with `forced` (the policy's planned move), optionally one turn deeper (the opponent's reply).
     * Read-only: the live game is not changed. Used by tools/search_variants.py; training never calls it.
     */
    public double[] tacticalAnalyze(double[] weights, int[] allowed, int forced, int depth, int beam, int radius, long seed,
                                    int replyActions) {
        players.heuristics.CombatTactics t = new players.heuristics.CombatTactics(gs.getActiveTribeID(), weights, radius);
        GameState root = searchCopy(false);
        if (fogMemories != null) players.heuristics.CombatTactics.addRememberedUnits(root, fogMemories[gs.getActiveTribeID()]);
        root.getRandomGenerator().setSeed(seed);
        return t.analyze(root, gs.getAllAvailableActions(), allowed == null ? new int[0] : allowed, forced, depth, beam, seed,
                         replyActions);
    }

    /**
     * For each action in the current list: {damage dealt, retaliation taken, kills the target (0/1), attacker dies
     * (0/1), target unit id} for ATTACK actions (engine damage formula, deterministic), NaN otherwise. Flattened,
     * 5 values per action. Read-only.
     */
    public double[] attackPreviews() {
        ArrayList<Action> acts = gs.getAllAvailableActions();
        double[] out = new double[acts.size() * 5];
        java.util.Arrays.fill(out, Double.NaN);
        for (int i = 0; i < acts.size(); i++) {
            Action a = acts.get(i);
            if (a.getActionType() != Types.ACTION.ATTACK) continue;
            core.actions.unitactions.Attack at = (core.actions.unitactions.Attack) a;
            core.actors.Actor x = gs.getActor(at.getUnitId()), y = gs.getActor(at.getTargetId());
            if (!(x instanceof Unit) || !(y instanceof Unit)) continue;
            Unit attacker = (Unit) x, target = (Unit) y;
            utils.Pair<Integer, Integer> r = core.actions.unitactions.command.AttackCommand.computeAttackResults(attacker, target, gs, false);
            boolean kills = r.getFirst() >= target.getCurrentHP();
            double distance = utils.Vector2d.chebychevDistance(attacker.getPosition(), target.getPosition());
            boolean retaliates = !kills && distance <= target.RANGE;
            out[i * 5] = r.getFirst();
            out[i * 5 + 1] = retaliates ? r.getSecond() : 0;
            out[i * 5 + 2] = kills ? 1 : 0;
            out[i * 5 + 3] = retaliates && r.getSecond() >= attacker.getCurrentHP() ? 1 : 0;
            out[i * 5 + 4] = target.getActorId();
        }
        return out;
    }

    /**
     * Diagnostic: the tactical search's next-turn danger term (quick value minus full value) for the active tribe
     * on its fogged view, with or without the remembered units the fog memory would add.
     */
    public double tacticalDanger(boolean withMemory) {
        players.heuristics.CombatTactics t = new players.heuristics.CombatTactics(gs.getActiveTribeID(), null, 3);
        GameState root = searchCopy(false);
        if (withMemory && fogMemories != null) players.heuristics.CombatTactics.addRememberedUnits(root, fogMemories[gs.getActiveTribeID()]);
        return t.quickValue(root) - t.value(root);
    }

    /**
     * Within-turn MCTS (players.heuristics.Phase1TurnMCTS) from the current state, valued by Phase1SptHeuristic.
     * @param allowed raw action indices the caller may choose (the wrapper's legal set); must be non-empty
     * @return the chosen raw action index (an element of allowed)
     */
    public int mctsChooseIndex(double[] weights, int turnsRemaining, boolean fullInformation, int[] allowed,
                               int iterations, double c, int maxDepth, int rolloutSteps, long seed) {
        if (allowed == null || allowed.length == 0) throw new IllegalArgumentException("allowed must be non-empty");
        players.heuristics.Phase1SptHeuristic h = new players.heuristics.Phase1SptHeuristic(
                gs.getActiveTribeID(), weights, turnsRemaining, gs.getTick());
        players.heuristics.Phase1TurnMCTS mcts =
                new players.heuristics.Phase1TurnMCTS(h, seed, c, maxDepth, rolloutSteps);
        return mcts.search(searchCopy(fullInformation), gs.getAllAvailableActions(), allowed, iterations);
    }

    /**
     * Applies the action by its index in the last listActionsJson() call and recomputes actions.
     */
    public void stepByIndex(int idx) {
        ArrayList<Action> acts = gs.getAllAvailableActions();
        if (idx < 0 || idx >= acts.size()) throw new IllegalArgumentException("Invalid action index: " + idx);
        Action selected = acts.get(idx);

        boolean singleTribe = gs.getTribes() != null && gs.getTribes().length == 1;
        boolean selectedEndTurn = selected != null && selected.getActionType() == Types.ACTION.END_TURN;
        boolean soloContinuation = soloNoOpponentMode && singleTribe && selectedEndTurn;

        if (!singleTribe && !soloNoOpponentMode) {
            advanceCombatAction(selected);
        } else {
            gs.advance(selected, !soloContinuation);
        }

        // In pure single-tribe maps, SCORE mode ends immediately after END_TURN.
        // For wrapper-driven T10 training, keep turns progressing when explicitly requested.
        if (soloContinuation) {
            gs.incTick();
            gs.setGameIsOver(false);
            Tribe active = gs.getActiveTribe();
            if (active != null) {
                active.setWinner(Types.RESULT.INCOMPLETE);
                gs.invalidateComputedActions();
                gs.initTurn(active);
                gs.computePlayerActions(active);
            }
        } else if (!gs.isGameOver() && opponentAgent != null && controlledTribeId == 0 && gs.getActiveTribeID() != 0) {
            playOpponentTurn();
        }
    }

    /** Pushed units start their next turn fresh, as in the game (GameState.pushedUnitsStartFresh; play tool only). */
    public void setPushedUnitsStartFresh(boolean v) {
        GameState.pushedUnitsStartFresh = v;
    }

    /** Combat seat swap: the tribe Python plays (0 or 1). Kept across initFromLevel calls. */
    public void setControlledTribe(int tribeId) {
        if (tribeId < 0) throw new IllegalArgumentException("controlled tribe must be >= 0");
        this.controlledTribeId = tribeId;
    }

    public int getControlledTribe() {
        return controlledTribeId;
    }

    /**
     * Plays the Java opponent agent (e.g. SimpleAgent) until the controlled tribe is active or the game is over.
     * No-op without a Java opponent ("external": Python plays it).
     */
    public void playOpponentTurn() {
        if (opponentAgent == null) return;
        if (playsOwnView()) {
            playSearchOpponentTurn();
            return;
        }
        int maxOpponentActions = 100;
        while (!gs.isGameOver() && gs.getActiveTribeID() != controlledTribeId && maxOpponentActions-- > 0) {
            Action oppAct = opponentAgent.act(gs, null);
            if (oppAct != null) {
                advanceCombatAction(oppAct);
            } else {
                advanceCombatAction(new core.actions.tribeactions.EndTurn(gs.getActiveTribeID()));
            }
        }
        if (!gs.isGameOver() && gs.getActiveTribeID() != controlledTribeId) {
            throw new IllegalStateException("Opponent exceeded action budget without ending its turn");
        }
    }

    /**
     * MCTS/RHEA/polyfish turn, as core.game.Game plays an agent: it acts on a copy of the state (fogged for its tribe unless
     * full information is on) refreshed after every action, with its player id set; after
     * SEARCH_MAX_ACTIONS_PER_TURN actions, or when no unit or city has an action left, the turn ends.
     */
    private void playSearchOpponentTurn() {
        int actions = 0;
        while (!gs.isGameOver() && gs.getActiveTribeID() != controlledTribeId) {
            int tribe = gs.getActiveTribeID();
            Action oppAct;
            if (actions > 2 * SEARCH_MAX_ACTIONS_PER_TURN) {
                throw new IllegalStateException("Search opponent turn did not end (END_TURN not accepted)");
            }
            if (actions >= SEARCH_MAX_ACTIONS_PER_TURN) {
                searchForcedEndTurns++;
                oppAct = null;
            } else {
                ArrayList<Integer> ids = new ArrayList<>();
                for (int i = 0; i < gs.getTribes().length; i++) ids.add(i);
                opponentAgent.setPlayerIDs(tribe, ids);
                GameState view = searchFullInformation ? gs.copy() : gs.copy(tribe);
                view.setCopyRandomSource(searchCopySource);
                oppAct = opponentAgent.act(view, null);
                if (oppAct != null && oppAct.getActionType() != Types.ACTION.END_TURN && !oppAct.isFeasible(gs)) {
                    searchInfeasibleActions++;
                    oppAct = null;
                }
            }
            if (oppAct == null) oppAct = new core.actions.tribeactions.EndTurn(tribe);
            advanceCombatAction(oppAct);
            actions++;
            if (!gs.isGameOver() && gs.getActiveTribeID() == tribe && oppAct.getActionType() != Types.ACTION.END_TURN
                    && !gs.existAvailableActions(gs.getTribe(tribe))) {
                advanceCombatAction(new core.actions.tribeactions.EndTurn(tribe));
            }
        }
    }

    private void advanceCombatAction(Action action) {
        // Game normally advances the round clock outside GameState.advance().
        // The Python bridge owns that loop here. Increment before initTurn(0)
        // so subsequent rounds pay income instead of resetting INITIAL_STARS.
        if (action.getActionType() == Types.ACTION.END_TURN && action.isFeasible(gs)
                && gs.getActiveTribeID() == gs.getTribes().length - 1) {
            gs.incTick();
        }
        if (fogMemories != null) for (FogMemory fm : fogMemories) fm.beforeAction(gs, action);
        gs.advance(action, true);
        if (fogMemories != null) for (FogMemory fm : fogMemories) fm.afterAction(gs);
    }

    private String observationJsonFromState(GameState state) {
        if (state == null) {
            return "{}";
        }

        JSONObject game = new JSONObject();

        // Board INFO (2D arrays)
        JSONObject board = new JSONObject();
        JSONArray terrain2D = new JSONArray();
        JSONArray resource2D = new JSONArray();
        JSONArray unit2D = new JSONArray();
        JSONArray city2D = new JSONArray();
        JSONArray building2D = new JSONArray();
        JSONArray network2D = new JSONArray();
        JSONArray road2D = new JSONArray();

        Board b = state.getBoard();
        for (int i = 0; i < b.getSize(); i++) {
            JSONArray terrain = new JSONArray();
            JSONArray resource = new JSONArray();
            JSONArray units = new JSONArray();
            JSONArray cities = new JSONArray();
            JSONArray buildings = new JSONArray();
            JSONArray networks = new JSONArray();
            JSONArray roads = new JSONArray();

            for (int j = 0; j < b.getSize(); j++) {
                terrain.put(b.getTerrainAt(i, j).getKey());
                resource.put(b.getResourceAt(i, j) != null ? b.getResourceAt(i, j).getKey() : -1);
                units.put(b.getUnitIDAt(i, j));
                cities.put(b.getCityIdAt(i, j));
                buildings.put(b.getBuildingAt(i, j) != null ? b.getBuildingAt(i, j).getKey() : -1);
                networks.put(b.getNetworkTilesAt(i, j));
                roads.put(b.isRoad(i, j) ? 1 : 0);
            }

            terrain2D.put(terrain);
            resource2D.put(resource);
            unit2D.put(units);
            city2D.put(cities);
            building2D.put(buildings);
            network2D.put(networks);
            road2D.put(roads);
        }

        // Unit INFO
        JSONObject unit = new JSONObject();
        for (Unit u : getAllUnits(b)) {
            JSONObject uInfo = new JSONObject();
            uInfo.put("type", u.getType().getKey());
            if (u.getType() == Types.UNIT.BOAT) {
                uInfo.put("baseLandType", ((Boat) u).getBaseLandUnit().getKey());
            } else if (u.getType() == Types.UNIT.SHIP) {
                uInfo.put("baseLandType", ((Ship) u).getBaseLandUnit().getKey());
            } else if (u.getType() == Types.UNIT.BATTLESHIP) {
                uInfo.put("baseLandType", ((Battleship) u).getBaseLandUnit().getKey());
            }
            uInfo.put("x", u.getPosition().x);
            uInfo.put("y", u.getPosition().y);
            uInfo.put("kill", u.getKills());
            uInfo.put("isVeteran", u.isVeteran());
            uInfo.put("cityID", u.getCityId());
            uInfo.put("tribeId", u.getTribeId());
            uInfo.put("currentHP", u.getCurrentHP());
            if (combatDetail) uInfo.put("maxHP", u.getMaxHP());
            uInfo.put("status", u.getStatus() != null ? u.getStatus().toString() : "FRESH");
            DiplomacyJson.addUnitFields(uInfo, u);  // 2.15 rules Cloak only
            unit.put(String.valueOf(u.getActorId()), uInfo);
        }

        // City INFO
        JSONObject city = new JSONObject();
        for (City c : getAllCities(b)) {
            JSONObject cInfo = new JSONObject();
            cInfo.put("x", c.getPosition().x);
            cInfo.put("y", c.getPosition().y);
            cInfo.put("tribeID", c.getTribeId());
            cInfo.put("population_need", c.getPopulation_need());
            cInfo.put("bound", c.getBound());
            cInfo.put("level", c.getLevel());
            cInfo.put("isCapital", c.isCapital());
            cInfo.put("population", c.getPopulation());
            cInfo.put("production", c.getProduction());
            cInfo.put("hasWalls", c.hasWalls());
            cInfo.put("pointsWorth", c.getPointsWorth());
            JSONArray buildingList = new JSONArray();
            for (core.actors.Building bld : c.getBuildings()) {
                JSONObject bInfo = new JSONObject();
                bInfo.put("x", bld.position.x);
                bInfo.put("y", bld.position.y);
                bInfo.put("type", bld.type.getKey());
                if (bld.type.isTemple()) {
                    core.actors.Temple t = (core.actors.Temple) bld;
                    bInfo.put("level", t.getLevel());
                    bInfo.put("turnsToScore", t.getTurnsToScore());
                }
                buildingList.put(bInfo);
            }
            cInfo.put("buildings", buildingList);
            cInfo.put("units", c.getUnitsID());
            city.put(String.valueOf(c.getActorId()), cInfo);
        }

        // Tribes INFO (subset)
        JSONObject tribesINFO = new JSONObject();
        Tribe[] tribes = state.getTribes();
        for (Tribe t : tribes) {
            JSONObject tribeInfo = new JSONObject();
            tribeInfo.put("citiesID", t.getCitiesID());
            tribeInfo.put("capitalID", t.getCapitalID());
            tribeInfo.put("type", t.getType().getKey());
            tribeInfo.put("star", t.getStars());
            tribeInfo.put("winner", t.getWinner().getKey());
            tribeInfo.put("score", t.getScore());
            tribeInfo.put("extraUnits", t.getExtraUnits());
            tribeInfo.put("nKills", t.getnKills());
            tribeInfo.put("nPacifistCount", t.getnPacifistCount());
            if (tribesMetDetail) tribeInfo.put("tribesMet", new JSONArray(t.getTribesMet()));

            JSONObject techJson = new JSONObject();
            JSONArray researchedArr = new JSONArray();
            if (t.getTechTree() != null) {
                for (boolean res : t.getTechTree().getResearched()) {
                    researchedArr.put(res);
                }
                techJson.put("everythingResearched", t.getTechTree().isEverythingResearched());
            }
            techJson.put("researched", researchedArr);
            tribeInfo.put("technology", techJson);
            tribeInfo.put("techTree", techJson);
            DiplomacyJson.addTribeFields(tribeInfo, t, state);  // 2.15 rules only

            tribesINFO.put(String.valueOf(t.getActorId()), tribeInfo);
        }

        board.put("terrain", terrain2D);
        board.put("resource", resource2D);
        board.put("unitID", unit2D);
        board.put("cityID", city2D);
        board.put("network", network2D);
        board.put("road", road2D);
        board.put("building", building2D);
        board.put("actorIDcounter", b.getActorIDcounter());

        game.put("board", board);
        game.put("unit", unit);
        game.put("city", city);
        game.put("tribes", tribesINFO);
        game.put("tick", state.getTick());
        game.put("gameIsOver", state.isGameOver());
        game.put("activeTribeID", state.getActiveTribeID());
        game.put("gameMode", state.getGameMode().getKey());

        return game.toString();
    }

    /**
     * Returns an observation JSON similar to GameSaver output but in-memory.
     * This variant applies active-player fog-of-war.
     */
    public String observationJson() {
        int povPlayer = gs.getActiveTribeID();
        GameState pov = gs.copy(povPlayer);
        if (fogMemories == null) return observationJsonFromState(pov);
        JSONObject obs = new JSONObject(observationJsonFromState(pov));
        obs.put("fogMemory", fogMemories[povPlayer].toJson(gs));
        return obs.toString();
    }

    /**
     * Per-tribe totals from the true (not fog-limited) game state, for the combat shaping potential.
     * Never part of the policy observation. Keys per tribe id: cities, score, kills, units, unitValue
     * (sum of unit star costs), giants (super units), tiles (territory tiles owned through cities) and
     * roads (road tiles inside that territory). Used only in combat mode.
     */
    /**
     * Full true (not fog-limited) combat state for reward shaping: per-tribe totals, every unit (id, tribe,
     * type, position, HP, movement, range, star cost), every city (id, tribe, position, capital, level,
     * population, population needed) and the territory (tile -> city id, -1 if none) and road grids.
     * Combat only; never part of the policy observation.
     */
    public String combatStateJson() {
        Board board = gs.getBoard();
        Tribe[] tribes = gs.getTribes();
        int size = board.getSize();
        JSONObject out = new JSONObject();
        JSONObject totals = new JSONObject();
        JSONArray cities = new JSONArray();
        for (int i = 0; i < tribes.length; i++) {
            JSONObject t = new JSONObject();
            t.put("cities", tribes[i].getNumCities());
            t.put("score", tribes[i].getScore());
            t.put("kills", tribes[i].getnKills());
            totals.put(String.valueOf(i), t);
            for (int cityId : tribes[i].getCitiesID()) {
                if (!(gs.getActor(cityId) instanceof City)) continue;
                City c = (City) gs.getActor(cityId);
                JSONObject jc = new JSONObject();
                jc.put("id", cityId);
                jc.put("tribe", c.getTribeId());
                jc.put("x", c.getPosition().x);
                jc.put("y", c.getPosition().y);
                jc.put("capital", c.isCapital());
                jc.put("level", c.getLevel());
                jc.put("population", c.getPopulation());
                jc.put("populationNeed", c.getPopulation_need());
                cities.put(jc);
            }
        }
        JSONArray units = new JSONArray();
        JSONArray tileCity = new JSONArray();
        JSONArray road = new JSONArray();
        for (int x = 0; x < size; x++) {
            JSONArray tc = new JSONArray();
            JSONArray rd = new JSONArray();
            for (int y = 0; y < size; y++) {
                Unit u = board.getUnitAt(x, y);
                if (u != null) {
                    JSONObject ju = new JSONObject();
                    ju.put("id", u.getActorId());
                    ju.put("tribe", u.getTribeId());
                    ju.put("type", u.getType().toString());
                    ju.put("x", x);
                    ju.put("y", y);
                    ju.put("hp", u.getCurrentHP());
                    ju.put("maxHp", u.getMaxHP());
                    ju.put("mov", u.MOV);
                    ju.put("range", u.RANGE);
                    ju.put("cost", u.getType().getCost());
                    units.put(ju);
                }
                int cityId = board.getCityIdAt(x, y);
                tc.put(cityId >= 0 && gs.getActor(cityId) instanceof City ? cityId : -1);
                rd.put(board.isRoad(x, y));
            }
            tileCity.put(tc);
            road.put(rd);
        }
        out.put("size", size);
        out.put("tick", gs.getTick());
        out.put("tribes", totals);
        out.put("cities", cities);
        out.put("units", units);
        out.put("tileCity", tileCity);
        out.put("road", road);
        return out.toString();
    }

    public String combatTotalsJson() {
        Board board = gs.getBoard();
        Tribe[] tribes = gs.getTribes();
        int n = tribes.length, size = board.getSize();
        int[] units = new int[n], unitValue = new int[n], giants = new int[n], tiles = new int[n], roads = new int[n];
        for (int x = 0; x < size; x++) {
            for (int y = 0; y < size; y++) {
                Unit u = board.getUnitAt(x, y);
                if (u != null && u.getTribeId() >= 0 && u.getTribeId() < n) {
                    units[u.getTribeId()]++;
                    unitValue[u.getTribeId()] += u.getType().getCost();
                    if (u.getType() == Types.UNIT.SUPERUNIT) giants[u.getTribeId()]++;
                }
                int cityId = board.getCityIdAt(x, y);
                if (cityId >= 0 && gs.getActor(cityId) instanceof City) {
                    int owner = gs.getActor(cityId).getTribeId();
                    if (owner >= 0 && owner < n) {
                        tiles[owner]++;
                        if (board.isRoad(x, y)) roads[owner]++;
                    }
                }
            }
        }
        JSONObject out = new JSONObject();
        for (int i = 0; i < n; i++) {
            JSONObject t = new JSONObject();
            t.put("cities", tribes[i].getNumCities());
            t.put("score", tribes[i].getScore());
            t.put("kills", tribes[i].getnKills());
            t.put("units", units[i]);
            t.put("unitValue", unitValue[i]);
            t.put("giants", giants[i]);
            t.put("tiles", tiles[i]);
            t.put("roads", roads[i]);
            out.put(String.valueOf(i), t);
        }
        return out.toString();
    }

    /**
     * Diagnostic-only full-visibility observation built from runtime state.
     * This bypasses POV fog and should not be used for training.
     */
    public String observationJsonFull() {
        return observationJsonFromState(gs);
    }

    /**
     * Opens a Java GUI window using the existing viewer components. Safe to call multiple times.
     */
    public void openGui() {
        if (gui != null) return;

        // Build a minimal Game just for GUI plumbing (players, pause state, etc.)
        viewerGame = new Game();
        int n = gs.getTribes().length;
        java.util.ArrayList<Agent> players = new java.util.ArrayList<>();
        long agentSeed = 0L;
        for (int i = 0; i < n; i++) players.add(new DoNothingAgent(agentSeed));

        // Initialize viewerGame from the same loaded CSV map whenever available.
        // This prevents accidental procedural generation with unsupported single-tribe defaults.
        if (loadedLevelFile != null && !loadedLevelFile.isEmpty()) {
            viewerGame.init(players, loadedLevelFile, 0L, gs.getGameMode());
        } else {
            // Backward-compatible fallback if GUI is opened before initFromLevel().
            Types.TRIBE[] tribes = new Types.TRIBE[n];
            for (int i = 0; i < n; i++) tribes[i] = gs.getTribe(i).getType();
            long levelSeed = 0L;
            viewerGame.init(players, levelSeed, tribes, 0L, gs.getGameMode());
        }

        KeyController ki = new KeyController(true);
        WindowInput wi = new WindowInput();
        ActionController ac = new ActionController();
        gui = new GUI(viewerGame, "Tribes Viewer", ki, wi, ac, false);

        // Force zoomed out so the whole board fits initially
        try {
            int boardSize = gs.getBoard().getSize();
            int viewSize = core.Constants.GUI_GAME_VIEW_SIZE > 0 ? core.Constants.GUI_GAME_VIEW_SIZE : 600;
            int cell = Math.max(2, viewSize / Math.max(1, boardSize));
            core.Constants.CELL_SIZE = cell;
            gui.repaint();
        } catch (Exception ignored) {}
    }

    /**
     * Renders the current GameState in the Java GUI window; call openGui() beforehand.
     */
    public void renderGui() {
        if (gui == null) openGui();
        // Render from the active tribe POV so fog-of-war is visible in the viewer.
        gui.update(gs.copy(gs.getActiveTribeID()), null);
    }

    /**
     * Closes the Java GUI window if open.
     */
    public void closeGui() {
        if (gui != null) {
            gui.dispose();
            gui = null;
            viewerGame = null;
        }
    }

    private static ArrayList<City> getAllCities(Board board) {
        Tribe[] tribes = board.getTribes();
        ArrayList<City> cityActors = new ArrayList<>();
        for (Tribe t : tribes) {
            ArrayList<Integer> cities = t.getCitiesID();
            for (Integer cityId : cities) {
                cityActors.add((City) board.getActor(cityId));
            }
        }
        return cityActors;
    }

    private static ArrayList<Unit> getAllUnits(Board board) {
        Tribe[] tribes = board.getTribes();
        ArrayList<Unit> unitActors = new ArrayList<>();
        for (Tribe t : tribes) {
            ArrayList<Integer> cities = t.getCitiesID();
            for (Integer cityId : cities) {
                City c = (City) board.getActor(cityId);
                for (Integer unitId : c.getUnitsID()) {
                    Unit unit = (Unit) board.getActor(unitId);
                    unitActors.add(unit);
                }
            }
            for (Integer unitId : t.getExtraUnits()) {
                Unit unit = (Unit) board.getActor(unitId);
                unitActors.add(unit);
            }
        }
        return unitActors;
    }
}


