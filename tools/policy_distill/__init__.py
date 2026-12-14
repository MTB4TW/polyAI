"""Distillation of one of our own checkpoints (e.g. coach-v1 s11) into another network (tools/policy_distill).

generate.py records teacher-labelled games on polybots-engine in the shard format of tools/kevinz_distill, so
tools/kevinz_distill/train.py fits any --network-arch to them. See docs/policy-distill.md.
"""
