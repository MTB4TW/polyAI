# polybots-engine patch: export and import a slot's state

`polybots-engine-0.2.0-export-import.patch` (against polybots-engine v0.2.0, commit `73c9bc3`; Apache-2.0) adds two
methods to `engine_fast.Batch` (cpu backend):

- `export_state(slot) -> str`: the slot's whole game as the engine's own JSON checkpoint (`Game::export`).
- `import_state(slot, text)`: put a game given as such a checkpoint in a slot (`Game::import`), played for every seat
  as after `reset`. A checkpoint the engine does not take leaves the slot refused (status 4, `reason`).

The engine had both functions but no Python binding. `Batch.load` (the game's multiplayer format) is not enough for the
turn search: a loaded slot plays only the loading account's turns, so the opponent's reply cannot be played in it.

Used by `tools/search_polybots.py --worlds N` (`tools/world_sampler.py`), which builds each world from our own view
and imports it. The search never calls `export_state` on the real game. It only exports dummy games, which are fresh
resets that serve as the checkpoint's frame.

## Second patch: explorer walks in real game states

`polybots-engine-0.2.0-scout-wire.patch` (apply after the export/import patch) teaches the multiplayer state reader
(`src/wire.rs`) the queued action of wire kind 30, an explorer's walk waiting behind a pending choice. Without it
`Batch.load` refuses such a state ("queued action of kind 30") and the real-game bot (`tools/real_game_bot.py`) freezes
on that turn. See CHANGELOG 119. Apply both in the builds below:
`git apply .../polybots-engine-0.2.0-export-import.patch .../polybots-engine-0.2.0-scout-wire.patch`.

## Build (Mac), without touching the shared `.venv`

This copies a clone of polybots-engine in `~/repos/polybots-engine-src` (the README's install step makes one).
`maturin` comes from `.venv/bin/pip install maturin`.

```bash
cp -R ~/repos/polybots-engine-src /tmp/pe-patched && cd /tmp/pe-patched && git checkout -q . \
  && git apply ~/repos/polyAI/tools/engine_patches/polybots-engine-0.2.0-export-import.patch \
     ~/repos/polyAI/tools/engine_patches/polybots-engine-0.2.0-scout-wire.patch
cd /tmp/pe-patched/python && PATH="$HOME/.cargo/bin:$HOME/repos/polyAI/.venv/bin:$PATH" maturin build --release -o /tmp/pe-wheels
~/repos/polyAI/.venv/bin/pip install --no-deps --target ~/engine-fast-patched /tmp/pe-wheels/engine_fast-0.2.0-*.whl
```

### Linux VM (no clone yet)

The VM needs Rust and `maturin`. The repo's `cluster/` bootstrap installs Rust for the stock engine, and `pip install
maturin` covers the rest.

```bash
git clone https://github.com/polybots-dev/polybots-engine ~/pe-patched && cd ~/pe-patched && git checkout -q 73c9bc3
git apply ~/polyAI/tools/engine_patches/polybots-engine-0.2.0-export-import.patch \
  ~/polyAI/tools/engine_patches/polybots-engine-0.2.0-scout-wire.patch
cd python && ~/polyAI/.venv/bin/pip install -q maturin && PATH="$HOME/.cargo/bin:$HOME/polyAI/.venv/bin:$PATH" \
  maturin build --release -o ~/pe-wheels
~/polyAI/.venv/bin/pip install --no-deps --target ~/engine-fast-patched ~/pe-wheels/engine_fast-0.2.0-*.whl
PYTHONPATH=~/engine-fast-patched ~/polyAI/.venv/bin/python -c "import engine_fast as e; print(hasattr(e.Batch(games=1), 'import_state'))"   # True
```

Check that the commit is `73c9bc3` (v0.2.0), the commit the patch was made against and the one reviewed in
docs/polybots-engine.md.

Then run the world search with `PYTHONPATH=~/engine-fast-patched`. It also needs the Java wrapper
(`pol_env/Tribes/out` built with JDK 11, with `core/RulesVersion.class`) and the champion's weights
(`KEVINZ_BOT_SRC`, or `KEVINZ_CHAMPION_WEIGHTS`) for the reply model. Everything else keeps the stock engine. Installing
the wheel into the `.venv` instead is also safe: the patch only adds methods. The build takes about 30 s with the
engine's `python/target` cache, or 2 min without it.

Checked on the Mac (2026-12-02): export takes ~0.5 ms and import ~0.7 ms for an 11×11 game (~90 KB of JSON). After
import, the views and legal moves are identical to the source slot's, and 200 further random moves stay identical.
