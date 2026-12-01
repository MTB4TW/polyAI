# Third-party notices

## kevinz917/superhuman-polytopia-bot

https://github.com/kevinz917/superhuman-polytopia-bot, Apache License 2.0, by kevinz917 and contributors (Plato T3
trained by Jack Yuan, per their README). Used at commit `03b8dd2680e2fbff716e1a14d9857e951b87f0ea`.

`tools/kevinz_bot/` plays their published bots (champion, hero-1v1, plato) against PolyAI agents on their Rust
engine (engine-rs). Their code, engine and weights are **not** copied into this repository. They are read at run
time from a local clone (`KEVINZ_BOT_SRC`) and run in its own virtualenv (`KEVINZ_BOT_PYTHON`); see
docs/kevinz-bot.md. What our adapter restates from their source are interface facts: the layout of their packed
observation and action catalog (`engine-rs/src/kernels.rs`, `src/polytopia_bot/rl/actions.py`), the research-cost
formula, and the search settings their Studio serves (`src/polytopia_bot/studio/service.py`). Their engine was in
turn derived from Polyfish (https://github.com/HenBOMB/Polyfish, Apache-2.0), as their THIRD_PARTY_NOTICES.md says.

`tools/kevinz_distill/` distils their champion into PolyAI checkpoints (docs/distillation.md): their policy labels
positions with its move probabilities and value at run time, and our network is trained on those labels. A
distilled checkpoint (and anything trained from it) owes its starting strength to their model; records of such
checkpoints say so. Their weights are still never copied into this repository, and the label data stays out of it.

*The Battle of Polytopia* is © Midjiwan AB. Neither project is affiliated with or endorsed by Midjiwan.
