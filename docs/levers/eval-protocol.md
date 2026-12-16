# process/eval-protocol: evaluation protocol and tools (CHANGELOG-style entry)

No trainer, environment, reward, observation, action-space or network change: docs and tools only, so no contract
version bump and no CHANGELOG number. Proposed entry for CHANGELOG.md (to be copied in by whoever merges):

### Added: frozen S0 polybots evaluation protocol, parallel runner, win rate vs wall-clock hours

- `docs/polybots-eval-protocol.md`: S0 = `tools/evaluate_polybots.py --opponents champion_polybots rush
  --seed-start 5001 --seeds 200 --seats 1 2 --learner-tribe oumaji --policy argmax --unit-safety off`
  (400 games per opponent, win-rate SE about 2.3 pts at 30%), the 80-game screen S0-quick80 (seeds 5001-5040),
  paired comparison, allowed seeds (never 101-600, 1001-1360, 20000-29999, never a test pool), where folders go,
  and running it off the training box (this Mac after training, Modal CPU, AWS). Polybots diagnostic, not canonical.
- `tools/eval_protocol.py`: runs S0 (or `--quick`) on a list of checkpoints with N niced local processes, one
  torch/BLAS thread each, seeds split in contiguous blocks and merged into one folder per checkpoint (single-run
  row order and `index`), with `--baseline` writing `paired.json` in evaluate_polybots.py's format. Refuses the
  reserved seeds, a checkpoint without its sidecar, and a baseline played with another tribe/policy/engine/filter.
- `tools/winrate_vs_hours.py`: win rate vs the champion against training wall-clock hours per run (sidecar
  `training_wallclock_seconds` if present, else checkpoint mtime minus the run start from the tfevents file name /
  run folder name / earliest file; the source is printed per row), "hours to X%", table, JSON, PNG (matplotlib) or
  dependency-free SVG chart.
- `tools/tests/test_eval_protocol.py` (8 tests, no games played).

Measured (polybots diagnostic, smoke only, checkpoint runs/init/winter_B_250k/model_checkpoint_250000):
- One evaluator thread vs the default (all cores): identical rows on 8 games (seeds 5001-5002, both opponents,
  both seats); 33 vs 160 CPU-seconds.
- `eval_protocol.py --seeds 4 --workers 2` (16 games, S0-custom8): the 8 games shared with a direct
  single-process run matched row for row (all fields but duration and index); vs champion 2/8 wins, vs rush 8/8.
