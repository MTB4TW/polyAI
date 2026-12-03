#!/usr/bin/env bash
# Pipeline check (coordinator, 23:20 UTC): does the trainer's init/save/train path change B0 with no learning?
set -u
cd ~/polyAI
source .venv/bin/activate
export PATH=$(ls -d /usr/lib/jvm/java-11-openjdk-*/bin | head -1):$PATH OMP_NUM_THREADS=1 KEVINZ_BOT_SRC=$HOME/kevinz-bot/src
B0=runs/init/b0_oumaji_s1.cleanrl_model
rm -rf /tmp/pipecheck_evals
common="INIT_FROM=$B0 LEAGUE_GLOB=$B0 RECIPE=cluster/cloud/recipes/champion_mix.env TRACK=0 SEED=1 NUM_ENVS=6"
echo "== step 1: one iteration, policy frozen (critic warm-up)"
env $common EXP_NAME=pipecheck_step0 TOTAL_TIMESTEPS=768 CRITIC_WARMUP=100000 EXTRA_PPO_ARGS="--update-epochs 4" \
    bash cluster/cloud/train.sh > logs/pipecheck_step0.log 2>&1; echo "train rc=$?"
S0=$(ls runs/PolybotsCombat-v0__pipecheck_step0__1__*/pipecheck_step0.cleanrl_model | tail -1)
python ~/compare_ckpt.py "$S0" "$B0" 2>&1 | grep -E "^keys|^tensors|^sidecar|^LOGITS"
echo "== step 2: lr 0, no warm-up, 150k steps"
env $common EXP_NAME=pipecheck_lr0 TOTAL_TIMESTEPS=150000 CRITIC_WARMUP=0 LR=0 SAVE_EVERY=1000000 EXTRA_PPO_ARGS="--update-epochs 4" \
    bash cluster/cloud/train.sh > logs/pipecheck_lr0.log 2>&1; echo "train rc=$?"
S1=$(ls runs/PolybotsCombat-v0__pipecheck_lr0__1__*/pipecheck_lr0.cleanrl_model | tail -1)
python ~/compare_ckpt.py "$S1" "$B0" 2>&1 | grep -E "^keys|^tensors|^sidecar|^LOGITS"
for opp in champion_polybots:sample rush; do
    slug=$(echo $opp | tr : _)
    python tools/evaluate_polybots.py --model-path "$S1" --opponents $opp --learner-tribe oumaji --map 1 --size 11 \
        --max-turns 20 --policy argmax --seats 1 2 --seeds 50 --eval-id polybots_diag_qc_pipecheck_lr0_$slug \
        --baseline outputs/evaluations/polybots_diag_qc_B0_$slug > logs/pipecheck_eval_$slug.out 2>&1 &
done
wait
for opp in champion_polybots_sample rush; do python -c "
import json; d='outputs/evaluations/polybots_diag_qc_pipecheck_lr0_$opp'
s=json.load(open(d+'/summary.json'))['by_opponent']; p=json.load(open(d+'/paired.json'))['by_opponent']
for k,v in s.items(): print('$opp', 'W', v['win_rate'], 'L', v['loss_rate'], 'T', v['timeout_rate'], 'paired', p[k]['difference'], 'changed games', p[k]['candidate_only_wins'] + p[k]['baseline_only_wins'])"; done
grep -E "^SPS:" logs/pipecheck_lr0.log | tail -1 | cut -c1-80
echo DONE
