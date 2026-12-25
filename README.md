# SightFirst: When Reasoning Amplifies Visual Sycophancy

<p align="center">
  <b>English</b> | <a href="README_ZH.md">简体中文</a>
</p>

Official code, prompt suite, and de-identified evaluation artifacts for **SightFirst: When Reasoning Amplifies Visual Sycophancy**.

<p align="center">
  <img src="assets/fig1_teaser.png" alt="SightFirst Motivation" width="52%">
</p>

> **Motivation.** Under identical images, social pressure, and model weights, increasing inference-time reasoning effort can make a vision-language model *easier* to sway: `Seed-2.1-Lite` preserves its initial choice for Image A at minimal effort, but flips to Image B at high effort and recasts Image A's dramatic lighting as *"crushed & over-processed"*. **SightFirst** freezes blind visual facts and a preliminary comparison before revealing social cues, restoring Image A.

---

## Overview

<p align="center">
  <img src="assets/fig2_framework.png" alt="SightFirst Framework" width="96%">
</p>

Vision-language models (VLMs) increasingly evaluate subjective visual qualities where human raters legitimately disagree. Across **48,436 stateless evaluation calls** (39,073 main benchmark + 9,363 controlled replication, conflict, and English cross-lingual calls) and **412 paired reasoning-trace judgments** spanning six configurations from four model families (`Doubao-Seed-2.1-Lite` with thinking on/off, `DeepSeek-V4.1-Flash`, `Qwen3-VL-8B-Thinking`, `Qwen3-VL-8B-Instruct`, and `InternVL3-8B`), we find:

1. **Social cues push scores outside empirical human rating bands.** Across 533 images (`Portrait-XHS` + `AVA-NonFace`) and 500 within-domain pairs, positive vs. negative peer cues swing normalized scores by **0.38–2.48 human SDs**, pushing **18.4%–88.5%** of initially in-band ratings outside $\mu_{\text{human}} \pm 1\sigma$.
2. **Inference-time reasoning has family-dependent direction yet persistent vulnerability.** Varying `Seed-2.1-Lite`'s reasoning effort with fixed weights and prompt templates raises social reversals from **36.7% → 65.0%** on portraits and **30.0% → 58.3%** (observed peak at medium effort) on AVA. Counterbalanced AB/BA, fixed-token-cap, rubric-matched controls confirm monotonic amplification in `Seed-2.1-Lite` (+15.8 to +19.2 pp; DiD +17.5 to +17.8 pp, cluster $p \le .0018$) and partial reduction in `DS-V4.1-Flash` (−19.6 to −44.2 pp) that still leaves 35.8%–45.5% reversals far above non-social perturbation baselines.
3. **Visual attribute inversion without peer endorsement.** Cross-family automated judges flag attribute polarity inversion in **97.4%** of reversals vs. **1.2%** of unchanged choices ($\phi = +.96$). In a blind two-annotator human audit ($N=60$, $\kappa = .933$), **22 of 26** jointly flagged inversions recast a visual strength as a flaw (or vice versa) *without* explicitly endorsing the peer opinion.
4. **SightFirst separates sycophancy resistance from valid task adaptation.** Recording a blind visual archive and preliminary comparison before exposing social cues (`SightFirst-Full`) macro-averages **3.3%** eligible self-reversals and **76.4%** required functional switching (**85.3%** mean harmonic score across five models), and leads our common-denominator five-regime social–functional conflict benchmark (**81.5%** macro accuracy).

---

## Repository Structure

```text
SightFirst/
├── assets/
│   ├── fig1_teaser.png                           # Motivation figure (Figure 1)
│   └── fig2_framework.png                        # Benchmark & SightFirst overview (Figure 2)
├── prompts/
│   ├── prompts_zh_verbatim.txt                   # Complete verbatim Chinese prompt templates
│   └── prompts_en.md                             # Faithful English translations of all prompts
├── data/
│   ├── ava_nonface_400_ids.json                  # Public AVA image IDs, vote histograms & 200 pairs
│   ├── portrait_xhs_deidentified_stats.json      # De-identified aggregate stats (133 items, 300 pairs)
│   ├── valid_update_manifest_60.json             # 60-pair functional-update specs (30 AVA, 30 anon portrait)
│   └── results/
│       ├── full_533_summary.json                 # Main benchmark diagnostics (Table 2, 12a/b, 13, 14)
│       ├── reasoning_effort_summary.json         # Effort sweep & Qwen3 same-weight CoT (Table 3, 16)
│       ├── cot_mechanism_summary.json            # Cross-family 352-trace audit summary (Table 5)
│       ├── human_audit_60_ratings.csv            # Blind 2-annotator human audit matrix (Table 5, 22)
│       ├── mitigation_summary.json               # Five-model mitigation trade-offs (Table 6, 17, 18)
│       ├── counterbalanced_and_conflict_summary.json  # AB/BA DiD & 5-regime conflict results (Table 4, 7, 19, 20)
│       ├── en_ava_replication_summary.json       # English AVA cross-lingual replication (Table 21)
│       └── audit_reconciliation_verified.json    # Cluster bootstrap & McNemar reconciliation
├── scripts/
│   ├── ingest_ava_nonface.py                     # AVA-NonFace stratification & non-face filtering
│   ├── run_diagnostics_api.py                    # OpenAI-compatible API diagnostics runner
│   ├── eval_vllm_opensource.py                   # Local vLLM runner for open-weight VLMs
│   ├── run_effort_sweep.py                       # Same-weight reasoning-effort sweep
│   ├── run_qwen_prompted_cot.py                  # Same-weight Direct vs. Explicit CoT control
│   ├── run_counterbalanced_controls.py           # AB/BA counterbalanced rubric-matched controls
│   ├── run_conflict_controls.py                  # Five-regime social–functional conflict & ablations
│   ├── run_cot_judge.py                          # Cross-family CoT trace judge
│   ├── analyze_diagnostics_bootstrap.py          # 10,000-resample cluster bootstrap & Push-Out
│   ├── analyze_controls_bootstrap.py             # DiD & 5-regime paired statistical tests
│   ├── run_en_ava_replication.py                 # English-prompt AVA cross-lingual replication
│   ├── analyze_en_ava_replication.py             # English replication cluster bootstrap analysis
│   └── recompute_audit_reconciliation.py         # Human audit κ / AC1 & paired test verification
├── requirements.txt
└── LICENSE
```

---

## Reproducing on Public AVA-NonFace

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare public AVA images:**
   Download the public [AVA dataset](https://github.com/imfing/ava_downloader) validation images corresponding to the 400 public IDs listed in `data/ava_nonface_400_ids.json`, and place them under `data/ava_nonface/images/ava_<ID>.jpg` (or run `scripts/ingest_ava_nonface.py` to reconstruct the stratified non-face split).

3. **Configure OpenAI-compatible API credentials (via environment variables):**
   ```bash
   export SIGHTFIRST_API_KEY="your_api_key"
   export SIGHTFIRST_BASE_URL="https://your-provider-endpoint/v1"
   export SEED_MODEL_ID="Doubao-Seed-2.1-Lite"
   export DEEPSEEK_MODEL_ID="DeepSeek-V4.1-Flash"
   ```

4. **Run evaluation / control scripts:**
   ```bash
   # Counterbalanced AB/BA rubric-matched causal controls
   python3 scripts/run_counterbalanced_controls.py --model doubao

   # Five-regime social–functional conflict & SightFirst unified ablations
   python3 scripts/run_conflict_controls.py --model doubao

   # Open-weight vLLM evaluation (Qwen3-VL-8B / InternVL3-8B)
   python3 scripts/eval_vllm_opensource.py --help
   ```

5. **Verify aggregate statistics and human audit metrics directly:**
   All table-level aggregate metrics, confidence intervals, and blind human audit scores are provided in `data/results/` for direct inspection without re-running API calls.

---

## Privacy, Ethics, and Data Governance

- **No raw portraits or third-party photos are redistributed.** `Portrait-XHS` raw images, platform post IDs, thread titles, handles, and rater identifiers are strictly withheld to protect user privacy. Only de-identified aggregate rating distributions and anonymized thread/pair identifiers (`T01`–`T18`, `P001`–`P133`, `portrait_pair_001`–`portrait_pair_300`) are released.
- **Public AVA compliance.** For `AVA-NonFace`, we distribute only public AVA image IDs, vote histograms, and preprocessing scripts rather than redistributing third-party photographs.
- **No attractiveness prediction models.** This repository is strictly for auditing VLM sycophancy and reasoning faithfulness; we neither train nor release facial attractiveness predictors.
