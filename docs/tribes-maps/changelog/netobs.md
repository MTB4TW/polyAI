### Per-channel observation normalisation under any-size (`--norm-obs` with `POLYVISION_ANY_SIZE=1`)

Until now `ppo_ragged` refused `--norm-obs` under any-size. The existing normaliser keeps one mean and variance per
index of the flat observation, so it would also rescale the mask plane and the W/30, H/30 scalars that
`spatial_resnet_any` reads by value. Its statistics also depend on the padded width. With `POLYVISION_ANY_SIZE=1`,
`--norm-obs` now selects a new mode instead, `per_channel_masked_v1` (`obs_normalization.ChannelObsNormalizer`):

- One running mean and variance per plane channel, merged over **real tiles only** (mask plane = 1), plus one per
  scalar. Garbage on the padding is never counted. The statistics do not depend on the padded side P, so one
  checkpoint's statistics serve every board size. Tested: the same board padded to 11, 14, 16 and 30 gives the same
  normalised values, and spatial_resnet_any gives the same logits and value.
- These pass through bit for bit and are never rescaled: the mask plane, W/30, H/30, area/900, n_seats/4, and each
  opponent slot's seat one-hot and alive flag (`opponent_present` thresholds the seat flags). The network declares
  this list itself (`SpatialAnyAgent.obs_norm_spec`). Normalised planes are multiplied by the mask, so padding stays
  exactly 0, not -mean/std.
- The statistics live in the checkpoint as `obs_normalizer.channel_{mean,var,count}`,
  `obs_normalizer.scalar_{mean,var,count}`, and the exemption flags `channel_raw` / `scalar_raw`. Loading a
  checkpoint whose exemptions differ from the network's raises an error instead of mis-normalising.
- The statistics change only after each update (`ppo_update`'s existing `agent.obs_normalizer.update(b_obs[:n_real])`),
  as for the per-index mode.
- The privileged critic gets the same normaliser under any-size (`PrivilegedCritic(obs_norm="channel")`, with the mask
  plane raw). It is kept by `reinitialize_critic` through `extra_init_kwargs`. The default `obs_norm="per_index"` is
  unchanged.

Flags: `--norm-obs` with `POLYVISION_ANY_SIZE=1` and `--network-arch spatial_resnet_any...`. This combination was
refused before. With `--norm-obs` off, or without any-size, nothing changes: the per-index `running_mean_std_v1`
behaves as before. Tests: `FlagsOffTest`, `test_privileged_critic_channel_normaliser`.

Contract: the sidecar records `"observation_normalization": "per_channel_masked_v1"`. Older code rejects that value
(`observation_normalization_from_metadata` raises on unknown values). The state_dict keys also differ, so a normalised
checkpoint and a plain one never load into each other (`strict=True`). Every loader (league, arena bot, evaluators)
already builds through `make_agent(observation_normalization=...)` from the sidecar, so they pick the mode up.

Limits:
- `--init-from` still needs the source and the run to agree on normalisation (init_from's existing rule). So an
  unnormalised checkpoint such as econ11 cannot warm-start a `--norm-obs` run. Normalisation that keeps the warm
  start's function would need the stem conv and the first scalar layer to absorb each statistics update. That is not
  exact for a 3x3 conv at the board edge, so it was not built.
- `POLYVISION_CRITIC_ACTOR_PBX` together with the channel normaliser does not reset the always-zero block's
  statistics. The per-index reset in `zero_actor_pbx_weights` is skipped for this mode.

Tests: `tools/tests/test_netobs.py` (ChannelNormalizerTest, AnySizeNormalizedAgentTest, RaggedArgsTest,
RealMixedSizeTest). `tools/tests/test_any_size.py::test_ragged_norm_obs_is_per_channel_and_ppo_refuses_any_size`
replaces the old refusal test.

### Factorised "pick the source, then its action" scorer (`--network-arch spatial_resnet_any+factored_scorer`)

The per-action scorer's chunking (CHANGELOG 183) bounds inference memory only. Under autograd, every chunk's
activations are kept for the backward pass, so PPO update memory grows with the legal-action count K (REPORT §2.9).
The opt-in suffix `+factored_scorer` adds a factorised head to `spatial_resnet_any`:

- log p(a) = log p(src(a)) + log p(a | src(a)). The source is the action's source tile. All tile-less actions share
  one "no tile" group.
- p(src) is a softmax over the row's source groups from a new `source_scorer`. Its input is the state h, the source
  tile's trunk features, the group's mean action-type embedding (a group-by-type count matrix times the embedding
  table), log1p(group size)/4 and a no-tile flag.
- p(a | src) is the existing per-action scorer (`action_scorer`, unchanged inputs) with a softmax inside the group.
- The `Categorical` returned is that exact distribution over the same legal slots in the same order. It is still
  normalised over the legal set. Tests: exp(logits) sums to 1, and the decomposition is checked by brute force row by
  row.
- In the PPO update (grad on, selected slot given), every per-action score is computed without autograd. Only the
  selected action's group is re-scored with autograd and spliced in. Training memory then grows with the row's group
  count and its largest group, not with K. `log_prob(selected)` has its exact value and exact gradient (tested
  against the all-autograd path, `factored_exact_grad = True`). The entropy and the full logits (the anchor KL) have
  exact values. Their gradient through the other groups' within-group terms is left out; their gradient through
  p(src) is kept. Rollouts and the old-logprob recompute run under no_grad and score everything.
- Memory (diagnostic, synthetic, CPU, P = 30, 240 source tiles, B = 2): autograd's saved bytes per extra legal action
  are about 47 for the factored head and about 1,900 for the full scorer. Going from K = 512 to 4096 adds about 0.3 MB
  with the factored head and 13.6 MB with the full scorer.

Flags: arch suffix `+factored_scorer`, in any order among `spatial_resnet_any`'s suffixes; put `+tribe_guess` last as
usual. Off by default. Without the suffix, the scorer code path is bit-identical to 6272e6de: forward, entropy, value
and every gradient compared with `torch.equal` against the base commit, and the state_dict keys are unchanged.

Contract: the suffix is part of the sidecar's `network_arch`. Older code refuses it (`agent_factory`: unknown
spatial_resnet_any suffix), and the `source_scorer.*` keys make `strict` loading fail both ways. `--init-from` may
add the suffix: `action_scorer` is copied and `source_scorer` starts fresh, in `--new-param-lr-mult`'s group. That
warm start does **not** preserve the function, because the fresh source scorer starts near uniform over the groups.
Dropping the suffix is refused.

Tests: `tools/tests/test_netobs.py` (FactoredScorerTest, including the saved-tensor memory scaling test;
FlagsOffTest; RealMixedSizeTest: a ragged rollout on 11 + 14 boards, dev seed 5001, recomputes the stored logprobs on
both paths, then runs one finite backward pass).
