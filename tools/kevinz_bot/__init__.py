"""Play kevinz917/superhuman-polytopia-bot's published bots (Apache-2.0) against PolyAI agents. See docs/kevinz-bot.md.

- `engine`: their Rust engine (engine-rs, the game's rules 2.17.3 = version 123, Bardur only) behind the
  `engine_fast` interface that pol_env/Tribes/py/polybots_env.py and tools/arena_bot.py read, so our combat
  policies play in it through the arena translation.
- `client`: starts `server.py` in their own virtualenv (JAX) and asks it for whole turns of their policy, with or
  without their turn search. `KevinzSeat` plays one seat of an `EngineGame` with it.
- `server.py`: runs in their virtualenv only; loads their checkpoint and plays turns on states we send it.

Their code and weights are never copied into this repository: they are read at run time from a local clone
(KEVINZ_BOT_SRC, default ~/repos/kevinz-bot/src) and its virtualenv (KEVINZ_BOT_PYTHON).
"""
