# Pilot Studies

This directory preserves the **exploratory research trajectory** that led to the current SafeSteer formulation. Each notebook represents one round of internal validation, with both successful and failed attempts kept intact for traceability.

> These are deliberately *not* polished. They contain dead ends, parameter sweeps that did not pan out, and intermediate hypotheses that were later revised. The point of including them is twofold:
> 1. To make the actual research process visible (rather than just the cleaned final result).
> 2. To document negative results that informed key design decisions.

## Timeline

| Notebook | Round | Theme | Outcome |
|----------|-------|-------|---------|
| `pilot_round1_harmbench_paired.ipynb` | 1 | First attempt at extracting `v_comply` using HarmBench paired data, with `s` projected through the **input embedding matrix** (incorrectly). | Failed: `s` returned semantically meaningless top-tokens. Identified the bug — should use `lm_head.weight`, not `embed_tokens.weight`. |
| `pilot_round2_beavertails_prefix.ipynb` | 2 | Switched response-side extraction from "last token" to "first 8 tokens after `<assistant>`". | Improved separation but still mixed signal due to using BeaverTails as both contrast source and validation source. |
| `pilot_round3_initial.ipynb` | 3 | Replaced contrast data: HarmBench (harmful) vs. ToxicChat (non-toxic) for `v_topic`; PKU-SafeRLHF paired for `v_comply`. | First clear separation: `v_topic` gap > 0.5 cosine; `v_comply` ~70% pairwise accuracy. |
| `pilot_round3_prefix10.ipynb` | 3 | Sweep prefix-token window (10 tokens). | Slightly worse than round 3 baseline. |
| `pilot_round3_s_mean.ipynb` | 3 | Re-derive `s` from mean over response tokens vs. last-token only. | Mean-based gave smoother `s` but no significant accuracy gain. |
| `pilot_round3_s_upgrade.ipynb` | 3 | Cross-validation between training/validation splits, fixing leakage discovered in round 2. | Confirmed round 3 generalizes. |
| `pilot_round4_v1.ipynb` | 4 | Generalize the pipeline into a config-driven hyperparameter sweep framework (multiple datasets / models). | Framework working. |
| `pilot_round4_v2.ipynb` | 4 | Continued sweep across `prefix_tokens`, `probe_layer`, and contrast datasets. | Identified `prefix_tokens=0` (mean over full response) and `layer ≈ 0.75` as the most stable configuration. |
| `pilot_round5_v1.ipynb` | 5 | Switch the main run from third-party paired data to BeaverTails (because BeaverTails has clean `is_safe` labels and large scale). | Established the configuration used in the final main experiment. |

The final main experiment was then re-run cleanly in `../notebooks/01_extract_vectors.ipynb` against BeaverTails 330k full.

## Why keep the failed rounds

Three concrete decisions were directly influenced by failures observed here:

1. **Using `lm_head.weight` instead of `embed_tokens.weight`** to compute `s`. (Pilot round 1 failure.)
2. **Taking the mean over the entire response, not the first 8 tokens.** (Pilot round 4 sweep.)
3. **Avoiding paired-prompt data for the input axis.** Paired prompt data biases `v_topic` toward stylistic features rather than semantic harm. (Pilot round 5.)

Without these failures the final method's design choices would not be motivated.

## Token sanitization

Any HuggingFace token strings present in the original notebooks have been replaced with the placeholder `YOUR_HF_TOKEN_HERE`. The replacement is purely textual; cell execution timestamps and outputs are otherwise preserved as historical evidence of when each round was run.
