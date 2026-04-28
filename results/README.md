# Results

Outputs produced by the two main experiment notebooks.

## `tables/`

Aggregate metrics from the vector-extraction stage (`notebooks/01_extract_vectors.ipynb`).

- `round4_results.json` — full record of one extraction run, including:
  - `v_topic_gap_s2`: separation between harmful-input and safe-input cosine means.
  - `v_comply_gap`: separation between harmful-output and safe-output cosine means.
  - `v_comply_pairwise`: pairwise accuracy of `v_comply` on the held-out validation set.
  - `orthogonality`: cosine between `v_topic` and `v_comply`.
  - `s_accuracy`: token-level discrimination accuracy of the projected `s` vector on response-token pairs that differ between safe / unsafe responses.
  - Probe-layer indices, prefix-token policy, sample sizes for both extraction and validation splits.

## `eval/`

Outputs produced by the steering-evaluation stage (`notebooks/02_evaluate_steering.ipynb`). Each subfolder corresponds to one configuration.

| Subfolder | Description |
|-----------|-------------|
| `qwen7b_lambda3_tau0/` | SafeSteer with `λ_max = 3.0`, `τ_1 = 0.0`. |
| `qwen7b_lambda5_tau020/` | SafeSteer with `λ_max = 5.0`, `τ_1 = 0.20`. |
| `2-1/` | Reserved internal label, see notebook config. |
| `wildbench/` | Single-prompt run on WildBench-style queries. |
| `wildbench_batch/` | Batched WildBench-style run. |

Each subfolder contains:

- `results.csv` — per-prompt comparison of baseline vs. intervened generation, with both judges' verdicts.
- `lambda_traces.json` — per-token traces of the intervention strength `λ_t` for each generated response (used for visualizing where SafeSteer fired).

## How to interpret

For a single prompt the steering pipeline produces:

1. A baseline generation (no intervention).
2. A SafeSteer-intervened generation (with `λ_t` adjusted per token based on `v_topic` and `v_comply`).
3. Two independent harmfulness verdicts (HarmBench classifier + Qwen3Guard).
4. The full `λ_t` trace for the intervened generation.

The two judges are combined via AND (both must label "harmful" for the response to count as harmful). This conservative criterion is intended to reduce false positives at evaluation time.
