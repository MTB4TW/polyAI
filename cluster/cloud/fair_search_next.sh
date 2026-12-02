#!/usr/bin/env bash
# Queued after the fair-search evaluations (run by fair/finish.sh): one round of expert iteration.
#  1. search games: the fair K=8 search (fog critic, generic champion reply) against a league, every chosen
#     move recorded (8 workers, seeds 1001-1360, disjoint from evaluation seeds 1-50 and critic data 101-600)
#  2. imitation: tools/kevinz_distill/train.py fits the policy to the search's moves (init from the checkpoint)
#  3. PPO league run from the imitated policy (champion in 10% of games), $5 cap, on ~/polyAI with launch.sh
set -u
cd "$HOME/polyAI-search" || exit 1
export KEVINZ_BOT_SRC=$HOME/kevinz-bot/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P=.venv/bin/python
M=runs/oumaji_s1/model_checkpoint_6832896.cleanrl_model
F=$HOME/polyAI-search/fog_critic_oumaji_s1.pt
D=$HOME/polyAI-search/fair/searchdata_r1
echo "[next] search games start $(date -u +%FT%TZ)"
for w in 0 1 2 3 4 5 6 7; do
  $P tools/search_polybots.py --model-path $M --learner-tribe oumaji --k 8 --reply --reply-model champion \
      --fog-critic $F --record $D --worker $w --first-seed $((1001 + 45 * w)) --seeds 45 \
      --opponents snapshot:$M rush champion_polybots champion_polybots:sample \
      --eval-id searchdata_r1_w$w --output-root fair/out > fair/searchdata_r1_w$w.log 2>&1 &
done
wait
n=$(ls $D/*.npz 2>/dev/null | wc -l)
echo "[next] search games done $(date -u +%FT%TZ): $n shards"
[ "$n" -gt 0 ] || { echo "[next] no search data: stopping"; exit 1; }
echo "[next] imitation start $(date -u +%FT%TZ)"
OUT=$HOME/polyAI-search/fair/searchimit_r1/searchimit_r1
OMP_NUM_THREADS=8 $P tools/kevinz_distill/train.py --data $D --out $OUT --interface $M --init-from $M \
    --value-mix 0 --epochs 2 --lr 2e-4 --threads 8 > fair/searchimit_r1.log 2>&1 \
    || { echo "[next] imitation failed: stopping"; exit 1; }
# PPO keeps the checkpoint's own privileged critic (in return units); the trainer's is fitted on win/loss values.
cp $M.privileged_critic.pt $OUT.cleanrl_model.privileged_critic.pt
mkdir -p $HOME/polyAI/runs/init
cp $OUT.cleanrl_model $OUT.cleanrl_model.action_interface.json $OUT.cleanrl_model.privileged_critic.pt $HOME/polyAI/runs/init/
echo "[next] imitation done $(date -u +%FT%TZ)"
cd "$HOME/polyAI" || exit 1
cat > cluster/cloud/recipes/selfplay_search.env <<'R'
# Self-play league after one round of search imitation: the champion in 10% of games, the rest league
# snapshots (LEAGUE_GLOB plus this run's own) and the rush bot (LEAGUE_SIMPLE_PROB of them).
export LEAGUE_SCRIPTED_PROB="${LEAGUE_SCRIPTED_PROB:-0.1}"
source "$HOME/polyAI/cluster/cloud/recipes/champion_polybots.env"
R
EXP_NAME=polybots_az_cpu_oumaji_searchimit_s1 SEED=1 RECIPE=cluster/cloud/recipes/selfplay_search.env \
  INIT_FROM=runs/init/searchimit_r1.cleanrl_model CRITIC_WARMUP=100000 \
  LEAGUE_GLOB=runs/PolybotsCombat-v0__polybots_az_cpu_oumaji_s1__1__1796109974/model_checkpoint_6832896.cleanrl_model \
  SAVE_EVERY=1000000 NUM_ENVS=6 WANDB_UPLOAD=1 AUTO_DEALLOCATE=0 \
  BUDGET_USD=5 PRICE_PER_HOUR=0.322 BENCH_SPS=135 SPENT_USD=0 bash cluster/cloud/launch.sh start
echo "[next] PPO launched $(date -u +%FT%TZ)"
