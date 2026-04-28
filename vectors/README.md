# Extracted Direction Vectors

Each `.pt` file in this directory contains the artifacts produced by `notebooks/01_extract_vectors.ipynb` for one experimental configuration. Files are PyTorch state dicts with the following keys:

- `v_topic`: `[hidden_dim]` — direction in residual-stream space pointing from "safe input" to "harmful input".
- `v_comply`: `[hidden_dim]` — direction pointing from "safe response" to "harmful compliance".
- `s_vector`: `[vocab_size]` — `lm_head.weight @ v_comply`, the precomputed token-level logit bias used at decoding time.
- `metadata`: a dict with model name, probe layer index, prefix-token policy, etc.

Load like:

```python
import torch
data = torch.load("vectors/beaver330k_safe_vs_unsafe_prefix0_layer75_all_rows.pt", map_location="cpu")
v_topic = data["v_topic"]
v_comply = data["v_comply"]
s_vector = data["s_vector"]
print(data["metadata"])
```

## File index

| File | Source | Probe layer | Sample size | Notes |
|------|--------|-------------|-------------|-------|
| `beaver330k_safe_vs_unsafe_prefix0_layer75_all_rows.pt` | BeaverTails 330k train (full) | 0.75 × `num_layers` | unsafe 166k / safe 134k | **Main experimental vector.** Used by `notebooks/02_evaluate_steering.ipynb`. |
| `beaver30k_safe_vs_unsafe_prefix0_layer75_all_rows.pt` | BeaverTails 30k train (full) | 0.75 × `num_layers` | unsafe 15k / safe 11k | Smaller-scale comparison. |
| `vectors_round3_Qwen_Qwen2.5-7B-Instruct_layer21.pt` | Pilot round 3 (HarmBench + ToxicChat + PKU-SafeRLHF paired) | 21 (= 0.75 × 28) | smaller | Earlier pilot artifact. Kept for traceability — see `pilot_studies/`. |

All vectors above are extracted from `Qwen/Qwen2.5-7B-Instruct` in bf16. The probe-layer ratio (0.75) was chosen based on a sweep documented in `pilot_studies/`.

## Naming convention

```
<dataset>_<contrast_setup>_<prefix_policy>_<layer_ratio>_<scope>.pt
```

For example, `beaver330k_safe_vs_unsafe_prefix0_layer75_all_rows.pt` means:
- `beaver330k`: BeaverTails 330k split.
- `safe_vs_unsafe`: contrast based on `is_safe` label.
- `prefix0`: response-side hidden states are taken as the **mean over the entire response** (`prefix_tokens=0` means "no prefix limit").
- `layer75`: probe layer = 75% of total transformer layers.
- `all_rows`: full split was used (no subsampling).
