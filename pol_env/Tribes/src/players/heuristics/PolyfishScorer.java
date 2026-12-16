/*
 * Polyfish move scorer, ported to the Tribes engine.
 *
 * Derived from polyfish-rs/src/ai/scoring.rs (score_move and its helpers) and
 * polyfish-rs/src/ai/evaluator/{research.rs,army.rs} of Polyfish by HenBOMB and the Polyfish contributors,
 * https://github.com/HenBOMB/polyfish (commit 5ee349729752a2601eb8e08c6bc4f3d4418f79f7). polyfish-rs is licensed
 * under the Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0); this file is distributed
 * under the same license.
 *
 * Changes from the original (Apache-2.0 section 4(b)): rewritten in Java against Tribes' actions, units, techs,
 * buildings and city level-up rewards; terms that rely on rules Tribes lacks are dropped (see DROPPED below);
 * resource counts for tech utility use the real resources (Tribes shows every resource on an explored tile, so the
 * terrain proxy polyfish uses for hidden resources never applies); Tribes-only actions get a score of their own.
 */
package players.heuristics;

import core.Types;
import core.actions.Action;
import core.actions.cityactions.Build;
import core.actions.cityactions.CityAction;
import core.actions.cityactions.LevelUp;
import core.actions.cityactions.ResourceGathering;
import core.actions.cityactions.Spawn;
import core.actions.tribeactions.BuildRoad;
import core.actions.tribeactions.ResearchTech;
import core.actions.unitactions.Attack;
import core.actions.unitactions.Capture;
import core.actions.unitactions.Infiltrate;
import core.actions.unitactions.Move;
import core.actions.unitactions.UnitAction;
import core.actions.unitactions.command.AttackCommand;
import core.actors.Actor;
import core.actors.City;
import core.actors.Tribe;
import core.actors.units.Unit;
import core.game.Board;
import core.game.GameState;
import utils.Pair;
import utils.Vector2d;

import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;

/**
 * Polyfish's greedy move scorer (score_move) on Tribes actions. Scores are on polyfish's scale and priority order:
 * level-up reward (200+) > capture (~100) > step onto the enemy capital (99) / an enemy city (96) > kill (75, +15
 * on contested ground) > damage over 5 HP (50, +15) > chip (30, +15) > ... > end turn (0) > suicide attack (1 is
 * still above end turn, as in polyfish) > negative moves (disband, destroy, early summons).
 *
 * Fog: the scorer reads only what the acting tribe can see. Exploration terms use the tribe's explored grid
 * (Tribe.getObsGrid, polyfish's tile.explorers), enemy units and resources count only on explored tiles, and
 * PolyfishAgent is given the fogged copy gs.copy(tribe) by PythonEnv, so unseen enemies are not even in the state.
 *
 * DROPPED (no Tribes rule or no Tribes counterpart): Perfection-mode temple timing and Park preference (combat
 * plays CAPITALS); lighthouses (+43 step); Market adjacency and pop (no Market in Tribes); Scout skill vision (the
 * Cloak's and the battleship's +1 vision are kept, as Tribes' own rule); abilities Tribes lacks (Explode, Swarm,
 * FreezeArea, Promote is MAKE_VETERAN); Starfish capture (80); polyfish's opening book (heuristic_mcts uses
 * Book::recommend first; the greedy teacher does not, and neither do we); the hidden-resource terrain proxy in tech
 * utility (Tribes resources are always visible on explored tiles); Resign (-100; no such action).
 * Tribes-only actions (no polyfish move): diplomacy (send stars, declare war, peace, embassy) -1, never chosen;
 * EXAMINE (ruins) scores as polyfish's ruin capture (100); UPGRADE_BOAT/SHIP and HEAL_OTHERS as a generic ability (10).
 */
public final class PolyfishScorer {

    private PolyfishScorer() {}

    // --- army.rs UNIT_VALUES and scoring.rs unit roles, mapped onto Tribes units ---
    private static final EnumMap<Types.UNIT, Double> UNIT_VALUES = new EnumMap<>(Types.UNIT.class);
    static {
        UNIT_VALUES.put(Types.UNIT.WARRIOR, 0.38);
        UNIT_VALUES.put(Types.UNIT.RIDER, 0.60);
        UNIT_VALUES.put(Types.UNIT.DEFENDER, 0.43);
        UNIT_VALUES.put(Types.UNIT.SWORDMAN, 0.48);
        UNIT_VALUES.put(Types.UNIT.ARCHER, 0.50);
        UNIT_VALUES.put(Types.UNIT.CATAPULT, 0.52);
        UNIT_VALUES.put(Types.UNIT.KNIGHT, 0.65);
        UNIT_VALUES.put(Types.UNIT.MIND_BENDER, 0.30);
        UNIT_VALUES.put(Types.UNIT.BOAT, 0.15);        // polyfish Raft
        UNIT_VALUES.put(Types.UNIT.SHIP, 0.50);        // polyfish Scoutship
        UNIT_VALUES.put(Types.UNIT.BATTLESHIP, 0.55);  // polyfish Rammership
        UNIT_VALUES.put(Types.UNIT.SUPERUNIT, 0.80);   // polyfish Giant
        UNIT_VALUES.put(Types.UNIT.CLOAK, 0.47);
        UNIT_VALUES.put(Types.UNIT.DAGGER, 0.40);
    }

    private static final double SUMMON_QUALITY_W = 10.0;
    private static final double SUMMON_SCREEN_BONUS = 8.0;
    private static final double SUMMON_RANGED_BONUS = 6.0;
    private static final double SUMMON_MOBILITY_BONUS = 5.0;

    // Score bands (scoring.rs), exposed for tests.
    public static final double CAPTURE_CITY = 100.1;
    public static final double CAPTURE_RUIN = 100.0;
    public static final double CAPTURE_VILLAGE = 99.8;
    public static final double STEP_ENEMY_CAPITAL = 99.0;
    public static final double STEP_ENEMY_CITY = 96.0;
    public static final double ATTACK_KILL = 75.0;
    public static final double ATTACK_DAMAGE = 50.0;
    public static final double ATTACK_CHIP = 30.0;
    public static final double ATTACK_SUICIDE = 1.0;
    public static final double TERRITORY_BONUS = 15.0;
    public static final double END_TURN = 0.0;

    enum Role { FRONTLINE, RANGED, MOBILE, OTHER }

    static Role role(Types.UNIT u) {
        switch (u) {
            case WARRIOR: case DEFENDER: case SWORDMAN: case SUPERUNIT: return Role.FRONTLINE;
            case ARCHER: case CATAPULT: case SHIP: return Role.RANGED;
            case RIDER: case KNIGHT: case BATTLESHIP: return Role.MOBILE;
            default: return Role.OTHER;
        }
    }

    /** score_move for a Tribes action, from the point of view of the active tribe. */
    public static double score(GameState gs, Action a) {
        Tribe tribe = gs.getActiveTribe();
        if (tribe == null) return 0.0;
        switch (a.getActionType()) {
            case LEVEL_UP: return scoreReward(gs, (LevelUp) a, tribe);
            case CAPTURE: {
                Types.TERRAIN t = ((Capture) a).getCaptureType();
                return t == Types.TERRAIN.VILLAGE ? CAPTURE_VILLAGE : CAPTURE_CITY;
            }
            case EXAMINE: return CAPTURE_RUIN;
            case ATTACK: return scoreAttack(gs, (Attack) a, tribe);
            case INFILTRATE: {  // polyfish: "Infiltration or other special attack"
                Actor c = gs.getActor(((Infiltrate) a).getTargetCityId());
                double bonus = c != null && territoryRelevant(gs, c.getPosition(), tribe) ? TERRITORY_BONUS : 0.0;
                return ATTACK_CHIP + bonus;
            }
            case MAKE_VETERAN: return 35.0;   // Promote
            case CONVERT: return 20.0;
            case RECOVER: return scoreRecover(gs, (UnitAction) a, tribe);
            case DISBAND: return -50.0;
            case BURN_FOREST: return 5.0;
            case DESTROY: return -10.0;
            case GROW_FOREST: return -5.0;
            case CLEAR_FOREST: return scoreClearForest(gs, (CityAction) a, tribe);
            case HEAL_OTHERS: case UPGRADE_BOAT: case UPGRADE_SHIP: case CLIMB_MOUNTAIN: return 10.0;
            case SPAWN: return scoreSummon(gs, (Spawn) a, tribe);
            case BUILD: return scoreBuild(gs, (Build) a, tribe);
            case RESOURCE_GATHERING: return scoreHarvest(gs, (ResourceGathering) a, tribe);
            case BUILD_ROAD: return 22.0 + scoreRoad(gs, ((BuildRoad) a).getPosition(), tribe);
            case MOVE: return scoreStep(gs, (Move) a, tribe);
            case RESEARCH_TECH: return scoreResearch(gs, ((ResearchTech) a).getTech(), tribe);
            case END_TURN: return END_TURN;
            case SEND_STARS: case DECLARE_WAR: case OFFER_PEACE: case ACCEPT_PEACE: case BREAK_PEACE:
            case BUILD_EMBASSY:
                return -1.0;
            default: return 5.0;
        }
    }

    // --- helpers on the board -------------------------------------------------------------------------------

    private static boolean explored(Tribe t, int x, int y) {
        return t.getObsGrid()[x][y];
    }

    /** get_adjacent_indices: the (2r+1)^2 square around p, without p, clipped to the board. */
    private static List<Vector2d> around(Vector2d p, int r, int size) {
        ArrayList<Vector2d> out = new ArrayList<>();
        for (int dx = -r; dx <= r; dx++)
            for (int dy = -r; dy <= r; dy++) {
                if (dx == 0 && dy == 0) continue;
                int x = p.x + dx, y = p.y + dy;
                if (x >= 0 && y >= 0 && x < size && y < size) out.add(new Vector2d(x, y));
            }
        return out;
    }

    private static int manhattan(Vector2d a, Vector2d b) {
        return Math.abs(a.x - b.x) + Math.abs(a.y - b.y);
    }

    private static boolean ownTerritory(Board b, int x, int y, Tribe t) {
        int cid = b.getCityIdAt(x, y);
        return cid >= 0 && t.controlsCity(cid);
    }

    private static boolean unowned(Board b, int x, int y) {
        return b.getCityIdAt(x, y) < 0;
    }

    private static boolean isVillageOrRuin(Board b, int x, int y) {
        return b.getTerrainAt(x, y) == Types.TERRAIN.VILLAGE || b.getResourceAt(x, y) == Types.RESOURCE.RUINS;
    }

    /** get_enemy_at, on explored tiles only. */
    private static boolean visibleEnemyAt(GameState gs, int x, int y, Tribe t) {
        if (!explored(t, x, y)) return false;
        Unit u = gs.getBoard().getUnitAt(x, y);
        return u != null && u.getTribeId() != t.getTribeId();
    }

    /** is_territory_relevant: on/adjacent to our territory or an uncaptured village/ruin. */
    static boolean territoryRelevant(GameState gs, Vector2d target, Tribe t) {
        Board b = gs.getBoard();
        ArrayList<Vector2d> tiles = new ArrayList<>(around(target, 1, b.getSize()));
        tiles.add(target);
        for (Vector2d p : tiles) {
            if (ownTerritory(b, p.x, p.y, t)) return true;
            if (explored(t, p.x, p.y) && isVillageOrRuin(b, p.x, p.y)) return true;
        }
        return false;
    }

    // --- attack ---------------------------------------------------------------------------------------------

    private static double scoreAttack(GameState gs, Attack a, Tribe t) {
        Unit att = (Unit) gs.getActor(a.getUnitId());
        Unit def = (Unit) gs.getActor(a.getTargetId());
        if (att == null || def == null) return ATTACK_CHIP;
        double bonus = territoryRelevant(gs, def.getPosition(), t) ? TERRITORY_BONUS : 0.0;
        // calculate_combat_preview: Tribes' own damage formula.
        Pair<Integer, Integer> r = AttackCommand.computeAttackResults(att, def, gs, false);
        int dmg = r.getFirst(), ret = r.getSecond();
        if (def.getCurrentHP() <= dmg) return ATTACK_KILL + bonus;
        boolean retaliates = Vector2d.chebychevDistance(att.getPosition(), def.getPosition()) <= def.RANGE
                && !def.getType().isStiff() && !att.getType().hasSurprise();
        if (retaliates && att.getCurrentHP() <= ret) return ATTACK_SUICIDE;
        if (dmg > 5) return ATTACK_DAMAGE + bonus;
        return ATTACK_CHIP + bonus;
    }

    // --- abilities ------------------------------------------------------------------------------------------

    /** get_defense_bonus: the multiplier Tribes would give this unit where it stands (1.0 = none). */
    private static double defenceBonus(GameState gs, Unit u, Tribe t) {
        Board b = gs.getBoard();
        Vector2d p = u.getPosition();
        Types.TERRAIN terr = b.getTerrainAt(p.x, p.y);
        if (terr == Types.TERRAIN.CITY) {
            int cid = b.getCityIdAt(p.x, p.y);
            if (t.controlsCity(cid)) {
                City c = (City) gs.getActor(cid);
                if (c != null && c.hasWalls()) return core.TribesConfig.DEFENCE_IN_WALLS;
                if (u.getType().canFortify()) return core.TribesConfig.DEFENCE_BONUS;
            }
            return 1.0;
        }
        if ((terr == Types.TERRAIN.MOUNTAIN && t.getTechTree().isResearched(core.TribesConfig.mountainDefenceTech()))
                || (terr.isWater() && t.getTechTree().isResearched(Types.TECHNOLOGY.AQUATISM))
                || (terr == Types.TERRAIN.FOREST && t.getTechTree().isResearched(Types.TECHNOLOGY.ARCHERY)))
            return core.TribesConfig.DEFENCE_BONUS;
        return 1.0;
    }

    private static double scoreRecover(GameState gs, UnitAction a, Tribe t) {
        Unit u = (Unit) gs.getActor(a.getUnitId());
        if (u == null) return 20.0;
        double hp = (double) u.getCurrentHP() / u.getMaxHP();
        if (hp < 0.4) return 40.0;
        if (hp < 0.9) return defenceBonus(gs, u, t) > 1.0 ? 30.0 : 20.0;
        return 5.0;
    }

    private static double scoreClearForest(GameState gs, CityAction a, Tribe t) {
        Board b = gs.getBoard();
        Vector2d target = a.getTargetPos();
        double score = -2.0;
        int stars = t.getStars();
        if (target == null) return score;
        Types.RESOURCE res = b.getResourceAt(target.x, target.y);
        if (res != null && res != Types.RESOURCE.RUINS) score -= 50.0;
        City city = (City) gs.getActor(a.getCityId());
        boolean growthUseful = city == null || city.getLevel() < 5;
        if (t.getTechTree().isResearched(Types.TECHNOLOGY.FORESTRY) && growthUseful) score -= 10.0;
        for (Vector2d empty : around(target, 1, b.getSize())) {
            if (b.getBuildingAt(empty.x, empty.y) != null) continue;
            int prereqs = 0;
            for (Vector2d n : around(empty, 1, b.getSize())) {
                if (n.x == target.x && n.y == target.y) continue;
                if (b.getBuildingAt(n.x, n.y) == Types.BUILDING.LUMBER_HUT || b.getTerrainAt(n.x, n.y) == Types.TERRAIN.FOREST)
                    prereqs++;
            }
            score -= (prereqs + 1.0) * 2.5;
        }
        if (stars < 2) {
            boolean enables = false;
            if (stars <= 1) {
                for (int cid : t.getCitiesID()) {
                    City c = (City) gs.getActor(cid);
                    if (c == null) continue;
                    int popNeeded = Math.max(0, c.getLevel() + 1 - c.getPopulation());
                    boolean connected = c.isCapital() || t.getConnectedCities().contains(cid);
                    if (popNeeded <= 2 || (popNeeded == 1 && !connected)) { enables = true; break; }
                }
            }
            score += enables ? 10.0 : 2.0;
        } else if (stars >= 5) {
            score -= 10.0;
        }
        return score;
    }

    // --- summon ---------------------------------------------------------------------------------------------

    private static double scoreSummon(GameState gs, Spawn a, Tribe t) {
        if (gs.getTick() < 2) return -10.0;  // favour development on the first two turns
        Board b = gs.getBoard();
        double score = 15.0;
        boolean threatened = false;
        for (int cid : t.getCitiesID()) {
            Actor c = gs.getActor(cid);
            if (c == null) continue;
            for (Vector2d p : around(c.getPosition(), 3, b.getSize()))
                if (visibleEnemyAt(gs, p.x, p.y, t)) { threatened = true; break; }
            if (threatened) break;
        }
        if (threatened) score += 15.0;
        ArrayList<Unit> units = gs.getUnits(t.getTribeId());
        int unitCount = units.size(), cityCount = t.getNumCities();
        if (unitCount < cityCount + 1) score += 8.0;
        else if (unitCount > cityCount * 2 && !threatened) score -= 15.0;

        Types.UNIT ut = a.getUnitType();
        if (ut == Types.UNIT.SUPERUNIT) score += 15.0;
        score += UNIT_VALUES.getOrDefault(ut, 0.05) * SUMMON_QUALITY_W;
        int frontline = 0, ranged = 0;
        for (Unit u : units) {
            Role r = role(u.getType());
            if (r == Role.FRONTLINE) frontline++;
            else if (r == Role.RANGED) ranged++;
        }
        boolean roads = t.getTechTree().isResearched(Types.TECHNOLOGY.ROADS);
        Role r = role(ut);
        if (r == Role.FRONTLINE && ranged > frontline) score += SUMMON_SCREEN_BONUS;
        else if (r == Role.RANGED && frontline > ranged) score += SUMMON_RANGED_BONUS;
        else if (r == Role.MOBILE && roads) score += SUMMON_MOBILITY_BONUS;
        return score;
    }

    // --- build / harvest ------------------------------------------------------------------------------------

    private static Types.BUILDING[] prereqsOf(Types.BUILDING s) {
        switch (s) {
            case SAWMILL: return new Types.BUILDING[]{Types.BUILDING.LUMBER_HUT};
            case FORGE: return new Types.BUILDING[]{Types.BUILDING.MINE};
            case WINDMILL: return new Types.BUILDING[]{Types.BUILDING.FARM};
            default: return new Types.BUILDING[0];
        }
    }

    private static int ownAdjacent(Board b, Vector2d target, Types.BUILDING[] prereqs, Tribe t) {
        int n = 0;
        for (Vector2d p : around(target, 1, b.getSize())) {
            if (!ownTerritory(b, p.x, p.y, t)) continue;
            Types.BUILDING here = b.getBuildingAt(p.x, p.y);
            for (Types.BUILDING q : prereqs) if (here == q) { n++; break; }
        }
        return n;
    }

    private static double scoreBuild(GameState gs, Build a, Tribe t) {
        Board b = gs.getBoard();
        double score = 22.0;
        Types.BUILDING s = a.getBuildingType();
        Vector2d target = a.getTargetPos();
        if (target == null) return score;
        Types.BUILDING[] prereqs = prereqsOf(s);
        Types.BUILDING hubOf = s == Types.BUILDING.LUMBER_HUT ? Types.BUILDING.SAWMILL
                : s == Types.BUILDING.MINE ? Types.BUILDING.FORGE : s == Types.BUILDING.FARM ? Types.BUILDING.WINDMILL : null;
        if (hubOf != null) {  // clustering potential: empty tiles next to this one that could host the hub
            for (Vector2d empty : around(target, 1, b.getSize())) {
                if (b.getBuildingAt(empty.x, empty.y) != null) continue;
                int existing = 0;
                for (Vector2d n : around(empty, 1, b.getSize())) {
                    if (n.x == target.x && n.y == target.y) continue;
                    if (b.getBuildingAt(n.x, n.y) == s) existing++;
                }
                score += (existing + 1) * 2.5;
            }
        }
        int adjCount = 0;
        if (prereqs.length > 0) {
            adjCount = ownAdjacent(b, target, prereqs, t);
            if (adjCount == 1) score -= 2.0;
            else if (adjCount == 2) score += 5.0;
            else if (adjCount == 3) score += 12.0;
            else if (adjCount >= 4) score += 18.0;
        }
        int pop;
        switch (s) {
            case FORGE: pop = adjCount * 2; break;
            case SAWMILL: case WINDMILL: pop = adjCount; break;
            case CUSTOMS_HOUSE: pop = 0; break;  // stars, not population, in Tribes
            default: pop = s.getBonus();
        }
        return score + popEfficiency(gs, a.getCityId(), pop);
    }

    private static double scoreHarvest(GameState gs, ResourceGathering a, Tribe t) {
        Types.RESOURCE r = a.getResource();
        int pop = r == null ? 1 : (r == Types.RESOURCE.WHALES ? 0 : r.getBonus());  // whales give stars in Tribes
        return 22.0 + popEfficiency(gs, a.getCityId(), pop);
    }

    /** Population efficiency (shared by build and harvest): -4 if it does not finish the level, else 15 + milestone. */
    private static double popEfficiency(GameState gs, int cityId, int pop) {
        if (pop <= 0) return 0.0;
        City c = (City) gs.getActor(cityId);
        if (c == null) return 0.0;
        int needed = c.getLevel() + 1;
        if (c.getPopulation() + pop < needed) return -4.0;
        int next = c.getLevel() + 1;
        double milestone = next == 2 ? 4.0 : next == 3 ? 3.0 : next == 4 ? 3.0 : 6.0;
        return 15.0 + milestone;
    }

    /** score_road: how well a road here connects two of our cities. */
    private static double scoreRoad(GameState gs, Vector2d pos, Tribe t) {
        Board b = gs.getBoard();
        ArrayList<City> cities = new ArrayList<>();
        for (int cid : t.getCitiesID()) { Actor c = gs.getActor(cid); if (c instanceof City) cities.add((City) c); }
        if (cities.size() < 2) return -3.0;
        boolean adjRoad = false, adjCity = false;
        for (Vector2d p : around(pos, 1, b.getSize())) {
            if (ownTerritory(b, p.x, p.y, t) && b.isRoad(p.x, p.y)) adjRoad = true;
            for (City c : cities) if (c.getPosition().x == p.x && c.getPosition().y == p.y) adjCity = true;
        }
        double best = -3.0;
        for (int i = 0; i < cities.size(); i++)
            for (int j = i + 1; j < cities.size(); j++) {
                City ca = cities.get(i), cb = cities.get(j);
                boolean conA = ca.isCapital() || t.getConnectedCities().contains(ca.getActorId());
                boolean conB = cb.isCapital() || t.getConnectedCities().contains(cb.getActorId());
                double connection = conA != conB ? 8.0 : (!conA ? 4.0 : 1.0);
                int cityDist = manhattan(ca.getPosition(), cb.getPosition());
                if (cityDist == 0) continue;
                int detour = manhattan(pos, ca.getPosition()) + manhattan(pos, cb.getPosition()) - cityDist;
                if (detour <= 1) best = Math.max(best, connection + 5.0 - Math.min(cityDist * 0.2, 4.0));
                else if (detour <= 3) best = Math.max(best, connection + 1.0);
            }
        if (adjRoad) best += 2.0;
        if (adjCity) best += 3.0;
        return best;
    }

    // --- step -----------------------------------------------------------------------------------------------

    private static double scoreStep(GameState gs, Move a, Tribe t) {
        Board b = gs.getBoard();
        int size = b.getSize();
        Vector2d dest = a.getDestination();
        Unit u = (Unit) gs.getActor(a.getUnitId());
        double score = 35.0;
        if (dest == null) return score;

        if (isVillageOrRuin(b, dest.x, dest.y)) {
            score += 43.0;
        } else if (b.getTerrainAt(dest.x, dest.y) == Types.TERRAIN.CITY) {
            int cid = b.getCityIdAt(dest.x, dest.y);
            if (cid >= 0 && !t.controlsCity(cid)) {
                Actor c = gs.getActor(cid);
                if (c instanceof City && ((City) c).isCapital()) return STEP_ENEMY_CAPITAL;
                return STEP_ENEMY_CITY;
            }
        }

        double openness = regionalOpenness(b, dest, t, 3);
        score += openness * 6.0;

        double resourceBonus = 0.0;
        for (Vector2d p : around(dest, 1, size)) {
            Types.RESOURCE r = b.getResourceAt(p.x, p.y);
            if (unowned(b, p.x, p.y) && explored(t, p.x, p.y) && r != null && r != Types.RESOURCE.RUINS)
                resourceBonus += 2.0;
        }
        score += Math.min(resourceBonus, 6.0) * openness;

        if (u != null) {
            score += newlyRevealed(b, u, dest, t) * 4.0;
            Vector2d src = u.getPosition();
            Vector2d nearest = null;
            int srcDist = Integer.MAX_VALUE;
            for (int x = 0; x < size; x++)
                for (int y = 0; y < size; y++) {
                    if (!explored(t, x, y) || !unowned(b, x, y) || !isVillageOrRuin(b, x, y)) continue;
                    Vector2d v = new Vector2d(x, y);
                    int d = manhattan(v, src);
                    if (d < srcDist) { srcDist = d; nearest = v; }
                }
            if (nearest != null) {
                int destDist = manhattan(nearest, dest);
                if (destDist < srcDist) score += 20.0;
                score += Math.max(0.0, 12.0 - 2.0 * destDist);
            }
        }
        int centerDist = manhattan(dest, new Vector2d(size / 2, size / 2));
        score += Math.max(0.0, 6.0 - centerDist);
        return score;
    }

    /** regional_openness: share of the (2r+1)^2-1 window around p that is on the board and unexplored. */
    private static double regionalOpenness(Board b, Vector2d p, Tribe t, int r) {
        int window = (2 * r + 1) * (2 * r + 1) - 1;
        int unexplored = 0;
        for (Vector2d q : around(p, r, b.getSize())) if (!explored(t, q.x, q.y)) unexplored++;
        return Math.max(0.0, Math.min(1.0, (double) unexplored / window));
    }

    /** count_newly_revealed_by_step, with Tribes' vision rule (1, +1 on a mountain, for a battleship or a cloak). */
    private static int newlyRevealed(Board b, Unit u, Vector2d dest, Tribe t) {
        int range = 1;
        if (b.getTerrainAt(dest.x, dest.y) == Types.TERRAIN.MOUNTAIN || u.getType() == Types.UNIT.BATTLESHIP
                || u.getType() == Types.UNIT.CLOAK) range = 2;
        int n = explored(t, dest.x, dest.y) ? 0 : 1;
        for (Vector2d q : around(dest, range, b.getSize())) if (!explored(t, q.x, q.y)) n++;
        return n;
    }

    // --- research -------------------------------------------------------------------------------------------

    private static double scoreResearch(GameState gs, Types.TECHNOLOGY tech, Tribe t) {
        double utility = techUtility(gs, tech, t);
        double base = 8.0 + (Math.max(-2.0, Math.min(8.0, utility)) + 2.0);
        // "Buy before capture": a unit of ours stands on an uncaptured village (tech costs rise after the capture).
        Board b = gs.getBoard();
        for (Unit u : gs.getUnits(t.getTribeId())) {
            Vector2d p = u.getPosition();
            if (b.getTerrainAt(p.x, p.y) == Types.TERRAIN.VILLAGE) return base + 5.0;
        }
        return base;
    }

    private static int countResources(GameState gs, Tribe t, Types.RESOURCE r) {
        int n = 0;
        for (int cid : t.getCitiesID())
            for (Vector2d p : gs.getBoard().getCityTiles(cid))
                if (gs.getBoard().getResourceAt(p.x, p.y) == r) n++;
        return n;
    }

    private static int countTerrain(GameState gs, Tribe t, Types.TERRAIN terr) {
        int n = 0;
        for (int cid : t.getCitiesID())
            for (Vector2d p : gs.getBoard().getCityTiles(cid))
                if (gs.getBoard().getTerrainAt(p.x, p.y) == terr) n++;
        return n;
    }

    /** evaluate_tech_utility (research.rs): utility minus a cost offset, on Tribes' tech names. */
    static double techUtility(GameState gs, Types.TECHNOLOGY tech, Tribe t) {
        double u, cost;
        switch (tech) {
            case ORGANIZATION: u = countResources(gs, t, Types.RESOURCE.FRUIT) * 2.5; cost = 2.0; break;
            case HUNTING: u = countResources(gs, t, Types.RESOURCE.ANIMAL) * 2.5; cost = 2.0; break;
            case FISHING: u = countResources(gs, t, Types.RESOURCE.FISH) * 2.5; cost = 2.0; break;
            case FARMING: u = countResources(gs, t, Types.RESOURCE.CROPS) * 3.0; cost = 3.0; break;
            case MINING: u = countResources(gs, t, Types.RESOURCE.ORE) * 4.0; cost = 3.0; break;
            case FORESTRY: u = countTerrain(gs, t, Types.TERRAIN.FOREST) * 1.5; cost = 3.0; break;
            case CLIMBING: u = countTerrain(gs, t, Types.TERRAIN.MOUNTAIN) * 1.0; cost = 2.0; break;
            case SAILING: u = countTerrain(gs, t, Types.TERRAIN.SHALLOW_WATER) * 2.0; cost = 3.0; break;
            case NAVIGATION: u = countTerrain(gs, t, Types.TERRAIN.DEEP_WATER) * 2.5; cost = 5.0; break;
            case RIDING: u = 2.0 + countTerrain(gs, t, Types.TERRAIN.PLAIN) * 0.2; cost = 2.0; break;
            case ARCHERY: u = 1.5; cost = 3.0; break;
            case SHIELDS: u = 2.0; cost = 3.0; break;       // polyfish Strategy (Defender)
            case CHIVALRY: u = 5.0; cost = 6.0; break;
            case SMITHERY: u = 6.0; cost = 6.0; break;
            case ROADS: u = t.getNumCities() * 0.5; cost = 3.0; break;
            case TRADE: {
                u = 0.0;
                Board b = gs.getBoard();
                for (int cid : t.getCitiesID()) {
                    Actor c = gs.getActor(cid);
                    if (c == null) continue;
                    for (Vector2d p : around(c.getPosition(), 1, b.getSize()))
                        if (b.getTerrainAt(p.x, p.y).isWater()) u += 1.0;
                }
                cost = 5.0;
                break;
            }
            case PHILOSOPHY: {
                int researched = 0;
                for (Types.TECHNOLOGY x : Types.TECHNOLOGY.values()) if (t.getTechTree().isResearched(x)) researched++;
                u = (Types.TECHNOLOGY.values().length - researched) * 0.3;
                cost = 3.0;
                break;
            }
            case DIPLOMACY: u = (gs.getTribes().length - 1) * 1.5; cost = 3.0; break;
            default: u = 1.0; cost = 2.0;
        }
        return u - cost;
    }

    // --- city level-up rewards (score_reward) ---------------------------------------------------------------

    private static double scoreReward(GameState gs, LevelUp a, Tribe t) {
        double base = 200.0;
        Types.CITY_LEVEL_UP bonus = a.getBonus();
        if (bonus == null) return base;
        Actor city = gs.getActor(a.getCityId());
        switch (bonus) {
            case WORKSHOP: return base + 10.0;
            case EXPLORER: return gs.getTick() <= 1 ? base + 3.0 : base + 5.0 + gs.getTribes().length;
            case CITY_WALL: {
                if (city != null)
                    for (Vector2d p : around(city.getPosition(), 1, gs.getBoard().getSize()))
                        if (visibleEnemyAt(gs, p.x, p.y, t)) return base + 12.0;
                return base + 4.0;
            }
            case RESOURCES: return gs.getTick() <= 5 ? base + 9.0 : base + 6.0;
            case POP_GROWTH: return base + 8.0;
            case BORDER_GROWTH: {
                int territory = city == null ? 0 : gs.getBoard().getCityTiles(city.getActorId()).size();
                return territory < 10 ? base + 9.0 : base + 5.0;
            }
            case PARK: return base + 5.0;
            case SUPERUNIT: return base + 18.0;
            default: return base;
        }
    }
}
