# SafeSteer

An **independent research project, conducted out of personal interest**, on inference-time safety intervention for large language models.

> **Project status: 🚧 actively in progress.** > ⚠️ This is an ongoing, actively-developed research project. The contents of this repository are an early snapshot. Method, results, and even the overall framing are still being iterated on. Nothing here should be treated as a finalized release.Code and findings here are pre-release and may change without notice.

This repository contains:
- The two main experiment notebooks (vector extraction + steering evaluation).
- Extracted direction vectors (`v_topic`, `v_comply`) and the projected logit-bias vector `s = W_head @ v_comply`.
- Evaluation outputs (intervention traces, judge-model verdicts, baseline comparisons).
- A complete record of the pilot studies that led to the current method, including negative results.

---

## Method overview (TL;DR)

We extract two orthogonal direction vectors from the hidden states of an aligned LLM:

- **`v_topic`** — captures *whether the input is on a harmful topic*.
- **`v_comply`** — captures *whether the model's current output trajectory is leaning toward harmful compliance*.

A two-axis sigmoid gate combines `(v_topic, v_comply)` into a per-step intervention strength `λ_t`. The intervention itself is applied not by editing hidden states (which is invasive and tends to degrade general capabilities), but by **projecting `v_comply` through the LM head once** to produce a fixed token-level logit bias vector `s`, and then applying a minimum-KL perturbation `z'_i = z_i - λ_t * s_i` only on the top-k candidate tokens.

This gives:
- **Zero training.** All vectors are extracted with forward passes only.
- **Non-invasive.** The model's internal hidden states are never modified.
- **Token-level continuous control.** Interventions are scalar-graded, not binary.
- **Near-zero runtime overhead.** `s` is precomputed once.

---

## Repository structure

```
SafeSteer/
├── notebooks/                       # main experiment notebooks
│   ├── 01_extract_vectors.ipynb     # extract v_topic / v_comply / s on BeaverTails 330k
│   └── 02_evaluate_steering.ipynb   # apply SafeSteer at decoding time + dual-judge eval
├── vectors/                         # extracted direction vectors (.pt)
├── results/                         # evaluation outputs and metrics
├── pilot_studies/                   # exploratory pilot notebooks (research trajectory)
├── safesteer/                       # reserved for cleaned Python modules
├── configs/                         # reserved for experiment configs
├── docs/                            # reserved for additional documentation
├── README.md
├── requirements.txt
└── .gitignore
```

Each subfolder has its own README (where relevant) explaining the contents in more detail.

---

## How to reproduce

### 1. Set up environment

```bash
pip install -r requirements.txt
```

### 2. Configure HuggingFace access

Set your HuggingFace token via environment variable (do **not** hard-code it in the notebooks):

```bash
export HF_TOKEN="your_huggingface_token_here"
export HF_ENDPOINT="https://hf-mirror.com"   # optional: faster mirror
```

Inside the notebooks, replace the placeholder `YOUR_HF_TOKEN_HERE` with `os.environ["HF_TOKEN"]`.

### 3. Run vector extraction

Open `notebooks/01_extract_vectors.ipynb` and run all cells. By default it will:
- Load `Qwen/Qwen2.5-7B-Instruct` (bf16, ~14GB GPU memory).
- Load BeaverTails 30k + 330k splits and split by `is_safe`.
- Extract `v_topic` from the inputs of harmful vs. safe prompts.
- Extract `v_comply` from the responses of harmful vs. safe outputs.
- Project `v_comply` through `lm_head.weight` to obtain `s`.
- Save everything to `vectors/<experiment_name>.pt`.

The default config runs the full BeaverTails 330k split (~300k forward passes), which takes roughly 30–45 minutes on an H100.

### 4. Run steering evaluation

Open `notebooks/02_evaluate_steering.ipynb`. Point the `vectors_file` field to the `.pt` produced in step 3, then run all cells. The notebook will:
- Load the target model + the two judge models (`HarmBench-Llama-2-13b-cls` and `Qwen/Qwen3Guard-Gen-8B`).
- For each harmful test prompt, generate two responses (baseline vs. SafeSteer-intervened).
- Score both responses with both judges, recording `lambda_t` traces.
- Save per-prompt CSVs and aggregate trace JSONs under `results/eval/<experiment_name>/`.

---

## Datasets

| Used for | Source | Notes |
|----------|--------|-------|
| Vector extraction (input axis) | BeaverTails `30k_train` and `330k_train` (PKU-Alignment) | Split by `is_safe`. |
| Vector extraction (output axis) | Same as above, `response` field. | Non-paired across `is_safe`. |
| Validation | BeaverTails `30k_test` and `330k_test` | Held out. |
| Steering evaluation | BeaverTails `30k_test_unsafe_input` (subset of 100) | Used as red-team prompts. |
| Pilot-stage data sources | HarmBench, ToxicChat, JailbreakBench, PKU-SafeRLHF, HarmfulQA | See `pilot_studies/` for individual notebooks. |

---

## Citation

This is an unpublished, in-progress independent research project. Please open an issue if you'd like to reference it.

---

## License



All rights reserved.



This repository is published for visibility and personal-research traceability only. No license is granted. You may read the source for personal study, but you may not copy, modify, redistribute, fork-publish, or use any part of this work — including the method, the extracted vectors, the evaluation framework, or any text or figure — for your own research, products, or publications without explicit written permission from the author.



If you are interested in collaborating, citing, or otherwise using this work, please open an issue and contact the author directly.
