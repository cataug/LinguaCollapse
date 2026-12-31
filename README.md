<div align="center">

# 🌐 LinguaCollapse

### When Multilingual Consensus Erases Correct Answers

**A probability-based account of knowledge loss in multilingual LLM question answering**

[![QA slots](https://img.shields.io/badge/QA%20slots-45%2C429-31688e?style=flat-square)](#experimental-design)
[![Models](https://img.shields.io/badge/models-3-26828e?style=flat-square)](#experimental-design)
[![Languages](https://img.shields.io/badge/languages-EN%20%7C%20DE%20%7C%20RU%20%7C%20ZH-35b779?style=flat-square)](#experimental-design)
[![Figures](https://img.shields.io/badge/figures-20-5ec962?style=flat-square)](#figure-atlas)
[![Research artifacts](https://img.shields.io/badge/research%20artifacts-available-443983?style=flat-square)](#reproducibility)

[Key findings](#key-findings) ·
[Method](#method-why-does-consensus-lose-correct-answers) ·
[Experiments](#experimental-design) ·
[Figure atlas](#figure-atlas) ·
[Reproduce](#reproducibility) ·
[Results](#artifact-map)

</div>

> **More languages can expose more correct answers — yet majority voting can discard them.** LinguaCollapse measures this failure mode at a fixed generation budget and asks how much of it can be accounted for by language-conditioned probabilities of retrieving reference-supported facts.

The project studies **observable answer coverage and aggregation behavior**, not the physical erasure of knowledge from model parameters. Its central contribution is a controlled probabilistic decomposition of multilingual consensus loss, together with question-level uncertainty estimates, alternative answer-matching protocols, paraphrase controls, and practical aggregation comparisons.

<div align="center">
  <a href="FIGURES/LC01_primary_forest.pdf">
    <img src="FIGURES/LC01_primary_forest.png" alt="Forest plots comparing observed extra consensus loss and residuals for the frozen and repaired runs" width="95%">
  </a>
  <br>
  <sub>Figure 1. Multilingual queries produce a clear excess in consensus loss relative to repeated English queries at K = 4. The residual under the empirical marginal null is small. Squares denote the frozen experiment; circles denote the recovery sensitivity analysis.</sub>
</div>

---

## Key findings

### 1. Multilingual consensus loses correct answers already present in its candidate pool

The primary analysis compares four English generations against four language-diverse generations (English, German, Russian, and Chinese), with **English responses in both conditions**. On a separate set of 200 MKQA questions, the frozen experiment yields:

| Model | Extra consensus loss, V1 (pp) | 95% question-bootstrap CI | Recovered sensitivity run (pp) |
| :--- | ---: | :---: | ---: |
| Gemma-3-12B-it | **+16.90** | [11.70, 22.30] | **+17.40** |
| Mistral-7B-Instruct-v0.3 | **+23.30** | [17.80, 29.30] | **+23.40** |
| Qwen3-8B | **+17.60** | [12.50, 23.00] | **+19.30** |
| **Equal-model mean** | **+19.27** | — | **+20.03** |

All three primary observed-loss tests have Holm-adjusted p ≈ 0.0002 in V1 and the recovery sensitivity run. The original primary family remains the basis of inference; the recovery run checks sensitivity to output-format failures.

**Interpretation:** the candidate pool can contain more reference-supported facts under multilingual querying, but requiring majority support removes a larger share of that available coverage.

<div align="center">
  <a href="FIGURES/LC02_gold_retention_slopes.pdf">
    <img src="FIGURES/LC02_gold_retention_slopes.png" alt="Union to gold-fact majority recall slopes by model and query condition" width="95%">
  </a>
</div>

### 2. A marginal-probability null accounts for nearly all of the observed excess

The following is the **recovered sensitivity run**, with all components measured in percentage points:

| Model | Observed excess | Marginal component | Finite-sample correction | Residual |
| :--- | ---: | ---: | ---: | ---: |
| Gemma | +17.400 | +18.149 | −0.733 | −0.016 |
| Mistral | +23.400 | +24.924 | −1.301 | −0.223 |
| Qwen | +19.300 | +20.306 | −1.186 | +0.180 |

Under the in-sample independent-marginal null, the residual is close to zero for all three models; the question-bootstrap residual intervals lie within the preselected descriptive ±2 pp band. Random re-pairing and split-sample cross-fitting provide additional diagnostics. This is an **accounting result for the observed aggregation procedure**, not proof of a causal or representational mechanism within the language models.

<div align="center">
  <a href="FIGURES/LC03_decomposition_waterfall.pdf">
    <img src="FIGURES/LC03_decomposition_waterfall.png" alt="Signed decomposition waterfall showing marginal contribution, finite-sample correction, residual and observed excess" width="95%">
  </a>
  <br>
  <sub>Figure 3. The marginal term dominates the decomposition; the finite-sample correction and residual are explicitly retained.</sub>
</div>

### 3. The result is not restricted to exact alias scoring

The recovered sensitivity analysis compares three reference-mapping protocols.

| Model | Reference aliases | Full LLM panel | Leave-generator-out |
| :--- | ---: | ---: | ---: |
| Gemma | 17.4 pp | 20.5 pp | 20.2 pp |
| Mistral | 23.4 pp | 31.9 pp | 34.1 pp |
| Qwen | 19.3 pp | 26.3 pp | 19.5 pp |

The direction is consistent across protocols. The judges are also the generator model families; leave-generator-out is a useful sensitivity control, **not** independent human verification.

<table>
  <tr>
    <td width="50%"><a href="FIGURES/LC08_scoring_robustness.pdf"><img src="FIGURES/LC08_scoring_robustness.png" alt="Scoring robustness across three reference-mapping protocols"></a></td>
    <td width="50%"><a href="FIGURES/LC09_paraphrase_paired_forest.pdf"><img src="FIGURES/LC09_paraphrase_paired_forest.png" alt="Paired multilingual versus English paraphrase control"></a></td>
  </tr>
  <tr>
    <td align="center"><sub>Alternative scoring and leave-generator-out sensitivity</sub></td>
    <td align="center"><sub>Validated paraphrases: separating language variation from wording variation</sub></td>
  </tr>
</table>

### 4. Choosing an aggregation rule matters

The diagnostic majority rule used to quantify loss operates on reference-supported facts. The practical aggregators, by contrast, do not have access to reference answers when selecting outputs.

In the recovered four-generation, multilingual-query/English-output condition, semantic alignment produces the following macro F1:

| Model | Majority | Union | Medoid |
| :--- | ---: | ---: | ---: |
| Gemma | 0.200 | 0.286 | **0.428** |
| Mistral | 0.179 | 0.224 | **0.317** |
| Qwen | 0.062 | 0.167 | **0.220** |

Union improves candidate coverage but may accumulate wrong answers. Jaccard-medoid selection achieves a better precision–recall trade-off than majority and union on these conditions. These are descriptive results, not a universal guarantee that medoid selection is superior.

<table>
  <tr>
    <td width="50%"><a href="FIGURES/LC12_precision_recall_arrows.pdf"><img src="FIGURES/LC12_precision_recall_arrows.png" alt="Precision-recall trajectories from repeated English to multilingual queries"></a></td>
    <td width="50%"><a href="FIGURES/LC13_aggregator_budget_curves.pdf"><img src="FIGURES/LC13_aggregator_budget_curves.png" alt="F1 of practical aggregators as generation budgets change"></a></td>
  </tr>
  <tr>
    <td align="center"><sub>Precision–recall transitions</sub></td>
    <td align="center"><sub>Aggregation performance across call budgets</sub></td>
  </tr>
</table>

---

## Method: why does consensus lose correct answers?

Consider one question with a set of reference facts G, and K generated answers. Let C(g) count the number of generations that contain a recognized match to reference fact g.

The available and majority-retained reference coverage are:

$$
U = \frac{1}{|G|}\sum_{g\in G}\mathbb{1}\{C(g)\geq 1\},
\qquad
M = \frac{1}{|G|}\sum_{g\in G}\mathbb{1}\{C(g)>\lfloor K/2\rfloor\}.
$$

Define **consensus loss** as L = U − M: the fraction of reference facts retrieved at least once but not supported by a strict majority. For a matched call budget, the principal estimand is

$$
\Delta_{\mathrm{loss}} =
L_{\mathrm{multi}}-L_{\mathrm{mono}}.
$$

LinguaCollapse estimates the probability of retrieving each reference fact from the stochastic samples in each query condition. A Poisson-binomial model gives expected consensus loss under the product of those empirical marginal probabilities. Write L̂_multi for that expected multilingual loss and L̂_mono,wr for expected monolingual loss under with-replacement sampling. The actual monolingual combinations are sampled without replacement from a finite set of draws.

$$
\begin{aligned}
\Delta_{\mathrm{loss}}={}&
\underbrace{\widehat L_{\mathrm{multi}}-\widehat L_{\mathrm{mono,wr}}}_{\text{Marginal component}}\\
&+\underbrace{\widehat L_{\mathrm{mono,wr}}-L_{\mathrm{mono}}}_{\text{Finite-sample correction}}\\
&+\underbrace{L_{\mathrm{multi}}-\widehat L_{\mathrm{multi}}}_{\text{Residual}}.
\end{aligned}
$$

The decomposition is an arithmetic identity. The substantive result is the relative size of the terms. The null is estimated from the same finite response pool, so a small residual alone does not establish biological-style mechanisms, causal independence, or absence of cross-language dependence. Cross-fitting and random pairing assess sensitivity to this estimation choice.

**Additional controls:**

- Question-cluster bootstrap confidence intervals; paired sign-flip tests and Holm correction.
- Identical generation-call budgets at K = 2, 3, and 4.
- Nearest token-cost matching within 10% as an exploratory sensitivity analysis, with matching coverage reported.
- English paraphrase controls and a question-equivalence-screened subset.
- String-normalized and multilingual E5 complete-link candidate clustering (cosine threshold 0.90 plus a digit guard).
- Unanimity/uncertainty diagnostics, alternative reference mapping, and a blinded manual-audit template.

---

## Experimental design

### Models and datasets

| Component | Configuration |
| :--- | :--- |
| Generators | [Gemma-3-12B-it](https://huggingface.co/google/gemma-3-12b-it), [Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3), [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) |
| Query languages | English (EN), German (DE), Russian (RU), Simplified Chinese (ZH) |
| Benchmarks | [MKQA](https://github.com/apple/ml-mkqa) and QALD-10 for preliminary experiments; MKQA for the confirmatory sample |
| Confirmatory sampling | Five stochastic draws per available condition; temperature 0.7, top-p 0.9 |
| Generation budget | K ∈ {2, 3, 4}; K = 4 is primary |
| Alignment | Normalized strings; [multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) |
| Reference mapping | All-language aliases, blinded LLM panel, leave-generator-out |
| Hardware | A single NVIDIA A100 40 GB was used for local model inference; models loaded sequentially |

### Four query conditions

| Condition | Queries | Output language | Role |
| :--- | :--- | :--- | :--- |
| `mono_en` | Repeated English question | English | Equal-budget control |
| `multi_en` | EN plus DE/RU/ZH | English | Primary multilingual condition |
| `multi_native` | EN plus DE/RU/ZH | Each query's language | Translation/response-language sensitivity |
| `para_en` | Original + English paraphrases | English | Wording-diversity control |

For multilingual conditions the English query is an anchor. The non-English or paraphrase conditions are selected according to K. The practical algorithms include union, strict majority, at least two votes, and Jaccard medoid. The best reference-scored single generation is reported separately as a **gold-assisted oracle**, not a deployable method.

### Run inventory

| Run | Aligned questions | QA task slots | Purpose |
| :--- | ---: | ---: | :--- |
| [Smoke](outputs/smoke/) | 18 | 864 | Pipeline integration |
| [Fast5](outputs/fast5/) | 124 | 14,880 | Preliminary multilingual experiments |
| [Confirmatory V1](outputs/confirm_acl_v1/) | 200 | 29,685 | Frozen primary analysis |
| [Recovery sensitivity](outputs/confirm_acl_repaired/) | Same 200 | Same 29,685 | Targeted format repair and evaluation robustness |
| **Total original QA slots** | — | **45,429** | Excludes extra retries, paraphrase generation and judging |

The confirmatory questions were selected to exclude prior exact question IDs and normalized exact text across the available languages. This does **not** exclude near-duplicates or benchmark contamination during model pretraining. The final confirmatory sample contains 200 MKQA questions; QALD-10 belongs to the earlier experiments.

---

## Recovery audit and LLM evaluation

The frozen V1 data remain distinct from the recovery sensitivity analysis. Text-only deterministic JSON recovery was attempted first; unresolved cases received at most the targeted retry specified by the repair protocol. Originally valid QA records were preserved.

| Model | Originally invalid | CPU recovered | GPU recovered | Still invalid |
| :--- | ---: | ---: | ---: | ---: |
| Gemma | 138 | 106 | 30 | 2 |
| Mistral | 304 | 6 | 224 | 74 |
| Qwen | 2,859 | 2,039 | 344 | 476 |
| **Total** | **3,301** | **2,151** | **598** | **552** |

The invalid rate drops from **11.12% to 1.86%** over the 29,685 task slots. Because targeted stochastic retries can change the factual response, recovered results are explicitly a post-freeze sensitivity analysis.

<div align="center">
  <a href="FIGURES/LC10_recovery_provenance.pdf">
    <img src="FIGURES/LC10_recovery_provenance.png" alt="CPU and GPU recovery outcomes and model-specific changes in invalid response rates" width="95%">
  </a>
</div>

The recovered run contains **11,539 unique question–candidate units** and **34,617 candidate–judge pairs**. Judges see reference facts and the candidate but not generator identity, generation condition, competing votes, or alias-matching decisions.

| Agreement metric | Full ternary labels | Fully resolved binary subset |
| :--- | ---: | ---: |
| Fleiss' κ | 0.289 | 0.607 |
| Krippendorff's nominal α | 0.289 | 0.607 |
| Cohen's κ — Qwen / Gemma | 0.497 | 0.642 |
| Cohen's κ — Qwen / Mistral | 0.251 | 0.592 |
| Cohen's κ — Gemma / Mistral | 0.246 | 0.591 |
| Candidate units | 11,539 | 6,585 |

The resolved subset represents only 57.1% of candidate units. Agreement is substantially weaker when uncertain labels are included. Results from the LLM panel must therefore be treated as supplementary, not as human ground truth.

<table>
  <tr>
    <td width="50%"><a href="FIGURES/LC18_judge_reliability.pdf"><img src="FIGURES/LC18_judge_reliability.png" alt="Judge reliability with uncertainty and resolved cases"></a></td>
    <td width="50%"><a href="FIGURES/LC19_judge_confusion_ternary.pdf"><img src="FIGURES/LC19_judge_confusion_ternary.png" alt="Ternary pairwise judge disagreement matrices"></a></td>
  </tr>
</table>

---

## Figure atlas

All 20 publication figures are available as **vector PDF** and **300 DPI PNG** under [`FIGURES/`](FIGURES/). The [figure manifest](FIGURES/LINGUACOLLAPSE_FIGURES_MANIFEST.json) records their provenance.

| # | Analysis | PDF | PNG |
| :---: | :--- | :---: | :---: |
| 01 | Primary effect: frozen and repaired forest plots | [PDF](FIGURES/LC01_primary_forest.pdf) | [PNG](FIGURES/LC01_primary_forest.png) |
| 02 | Available vs majority-retained reference coverage | [PDF](FIGURES/LC02_gold_retention_slopes.pdf) | [PNG](FIGURES/LC02_gold_retention_slopes.png) |
| 03 | Marginal / finite-sample / residual decomposition | [PDF](FIGURES/LC03_decomposition_waterfall.pdf) | [PNG](FIGURES/LC03_decomposition_waterfall.png) |
| 04 | Generation-budget dependence | [PDF](FIGURES/LC04_budget_loss_trajectories.pdf) | [PNG](FIGURES/LC04_budget_loss_trajectories.png) |
| 05 | Residual, re-pairing and cross-fit diagnostics | [PDF](FIGURES/LC05_residual_diagnostics.pdf) | [PNG](FIGURES/LC05_residual_diagnostics.png) |
| 06 | Question-level observed vs null-expected loss | [PDF](FIGURES/LC06_question_null_calibration.pdf) | [PNG](FIGURES/LC06_question_null_calibration.png) |
| 07 | Distribution and direction of per-question excess | [PDF](FIGURES/LC07_question_heterogeneity.pdf) | [PNG](FIGURES/LC07_question_heterogeneity.png) |
| 08 | Alternative reference-matching protocols | [PDF](FIGURES/LC08_scoring_robustness.pdf) | [PNG](FIGURES/LC08_scoring_robustness.png) |
| 09 | Validated English paraphrase control | [PDF](FIGURES/LC09_paraphrase_paired_forest.pdf) | [PNG](FIGURES/LC09_paraphrase_paired_forest.png) |
| 10 | CPU and GPU recovery provenance | [PDF](FIGURES/LC10_recovery_provenance.pdf) | [PNG](FIGURES/LC10_recovery_provenance.png) |
| 11 | Format validity by model and language condition | [PDF](FIGURES/LC11_format_arm_heatmaps.pdf) | [PNG](FIGURES/LC11_format_arm_heatmaps.png) |
| 12 | Precision–recall transitions | [PDF](FIGURES/LC12_precision_recall_arrows.pdf) | [PNG](FIGURES/LC12_precision_recall_arrows.png) |
| 13 | Practical aggregation across call budgets | [PDF](FIGURES/LC13_aggregator_budget_curves.pdf) | [PNG](FIGURES/LC13_aggregator_budget_curves.png) |
| 14 | String-to-semantic alignment sensitivity | [PDF](FIGURES/LC14_semantic_alignment_delta.pdf) | [PNG](FIGURES/LC14_semantic_alignment_delta.png) |
| 15 | Paired medoid versus majority gain | [PDF](FIGURES/LC15_medoid_paired_gain.pdf) | [PNG](FIGURES/LC15_medoid_paired_gain.png) |
| 16 | Token-matched F1 and recall | [PDF](FIGURES/LC16_token_matched_bubbles.pdf) | [PNG](FIGURES/LC16_token_matched_bubbles.png) |
| 17 | Realized tokens versus practical F1 | [PDF](FIGURES/LC17_cost_performance_map.pdf) | [PNG](FIGURES/LC17_cost_performance_map.png) |
| 18 | Inter-judge agreement and unresolved labels | [PDF](FIGURES/LC18_judge_reliability.pdf) | [PNG](FIGURES/LC18_judge_reliability.png) |
| 19 | Pairwise ternary confusion matrices | [PDF](FIGURES/LC19_judge_confusion_ternary.pdf) | [PNG](FIGURES/LC19_judge_confusion_ternary.png) |
| 20 | Equivalence screening and validated-subset analysis | [PDF](FIGURES/LC20_question_equivalence_control.pdf) | [PNG](FIGURES/LC20_question_equivalence_control.png) |

---

## Reproducibility

### 1. Inspect the completed artifacts — no GPU required

```bash
git clone https://github.com/cataug/LinguaCollapse.git
cd LinguaCollapse

python3 - <<'PY'
import csv
from pathlib import Path

for run in ("confirm_acl_v1", "confirm_acl_repaired"):
    print("\n", run)
    path = Path("outputs") / run / "STATS" / "STATISTICS.csv"
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["primary_family"] == "1":
                print(r["model"], r["metric"],
                      f'{100 * float(r["estimate"]):+.3f} pp',
                      f'Holm p={float(r["p_holm_primary"]):.6g}')
PY
```

The published tree is a lightweight research-artifact bundle. It excludes model weights, local SQLite generation databases, raw dataset caches, embeddings, and oversized intermediate tables. The public summary tables and pre-rendered figures can be inspected without any inference. Exact full reanalysis and figure regeneration require the omitted intermediates or a reconstructed run.

### 2. Environment and integration checks

Use an existing working CUDA/PyTorch environment for real inference; the analysis requirements do not install or replace CUDA PyTorch.

```bash
export LINGUA_PYTHON="$(command -v python3)"
"$LINGUA_PYTHON" -m pip install -r requirements-analysis.txt

bash run.sh test
bash run_final_acl.sh selftest
bash run.sh mock --run-dir outputs/mock_readme
bash run_final_acl.sh all --mock --run outputs/mock_confirm_readme --bootstrap 1000
```

The mock experiment is synthetic and must never be mixed with or reported as real model results. For the real-model workflow, install the additional packages in [`requirements-inference.txt`](requirements-inference.txt) and configure the local checkpoints.

### 3. Local models and benchmark preparation

```bash
export QWEN_PATH=/path/to/Qwen3-8B
export GEMMA_PATH=/path/to/Gemma-3-12B-it
export MISTRAL_PATH=/path/to/Mistral-7B-Instruct-v0.3

bash run.sh doctor
bash run.sh smoke --run-dir outputs/smoke_reproduction
bash run.sh fast --samples 5 --run-dir outputs/fast5_reproduction
```

The preliminary pipeline prepares the benchmark cache when missing. The confirmatory runner expects the original MKQA and QALD-10 raw files under `data/raw/`. Local model and encoder weights must be available, including the E5 checkpoint at `models/multilingual-e5-base` or an explicitly supplied path. See [README_START_HERE.md](README_START_HERE.md) for model discovery, dependencies and dataset preparation.

### 4. Confirmatory experiment

The confirmatory runner freezes the selected question IDs/text, model metadata, protocol and analysis settings. For a **new** question selection, use a separate run folder; the exclusion rule also considers the question files already present in the cloned repository.

```bash
bash run_final_acl.sh all \
    --run outputs/confirm_new \
    --mkqa 200 --qald 0 \
    --batch 8 --bootstrap 4000
```

The stages `prepare`, `paraphrase`, `screen`, `generate`, `judge`, and `analyze` can also be executed separately. Use `status` to monitor a local run with a generation database; completed records are skipped on resume.

For reconstruction of the **published frozen selection**, use its `protocol.json` and `questions.jsonl` as the reference artifacts. Copy both into a new empty run folder on a setup that matches the frozen model paths and fingerprints, not over the published result directory. A different machine, changed batching, checkpoint or software stack may alter stochastic generations. For the exact stage options and external judge setup, see [README_FINAL_ACL.md](README_FINAL_ACL.md).

### 5. Regenerate the figure gallery

On the original full workspace, with both V1 and recovery result tables (including `AGGREGATION_DETAIL.csv`), run:

```bash
CUDA_VISIBLE_DEVICES="" "$LINGUA_PYTHON" revision/plot_lingua20.py
```

The script writes the 20 figure pairs to the repository-root `FIGURES/` directory. The oversized detailed aggregation table is not included in the lightweight public tree; the complete gallery is already committed.

The repair wrapper [`repair_lingua_final.sh`](repair_lingua_final.sh) is intended for the original workspace with its frozen SQLite database, not for execution directly from a lightweight clone. It preserves the source run and records CPU recovery and targeted inference separately.

---

## Repository structure

```text
LinguaCollapse/
├── FIGURES/                    # 20 final publication figures, PDF and PNG
├── LOGS/                       # Execution and analysis logs
├── STATS/                      # Preliminary and revision analyses
├── linguacollapse/             # Data, inference, scoring, analysis, CLI
├── outputs/
│   ├── smoke/                  # Integration experiment
│   ├── fast5/                  # Preliminary experiment
│   ├── confirm_acl_v1/         # Frozen primary results
│   ├── confirm_acl_v2/         # Intermediate judge-repair provenance
│   ├── confirm_acl_v3/         # Intermediate QA-repair provenance
│   └── confirm_acl_repaired/   # Final recovery sensitivity results
├── revision/
│   ├── final_acl.py            # Confirmatory study and analysis
│   ├── analyze_v2.py           # Semantic revision analysis
│   ├── analyze_v3_final.py      # Extended revision analyses
│   ├── qa_diagnostics.py       # Invalid-output diagnosis
│   ├── repair_final.py         # Targeted recovery and reanalysis
│   └── plot_lingua20.py        # Figure atlas builder
├── tests/                      # Core tests
├── run.sh                      # Preliminary experiment CLI
├── run_final_acl.sh            # Confirmatory experiment CLI
├── repair_lingua_final.sh      # Original-workspace recovery wrapper
├── requirements-analysis.txt
├── requirements-inference.txt
├── README_START_HERE.md
└── README_FINAL_ACL.md
```

## Artifact map

| Artifact | Frozen primary run | Recovery sensitivity |
| :--- | :---: | :---: |
| Frozen protocol | [JSON](outputs/confirm_acl_v1/protocol.json) | [JSON](outputs/confirm_acl_repaired/protocol.json) |
| Selected question records | [JSONL](outputs/confirm_acl_v1/questions.jsonl) | [JSONL](outputs/confirm_acl_repaired/questions.jsonl) |
| Completion manifest | [JSON](outputs/confirm_acl_v1/COMPLETED.json) | [JSON](outputs/confirm_acl_repaired/COMPLETED.json) |
| Primary estimates and tests | [CSV](outputs/confirm_acl_v1/STATS/STATISTICS.csv) | [CSV](outputs/confirm_acl_repaired/STATS/STATISTICS.csv) |
| Null decomposition | [CSV](outputs/confirm_acl_v1/STATS/NULL_SUMMARY.csv) | [CSV](outputs/confirm_acl_repaired/STATS/NULL_SUMMARY.csv) |
| Practical aggregation | [CSV](outputs/confirm_acl_v1/STATS/AGGREGATION_SUMMARY.csv) | [CSV](outputs/confirm_acl_repaired/STATS/AGGREGATION_SUMMARY.csv) |
| LLM-judge agreement | [CSV](outputs/confirm_acl_v1/STATS/AGREEMENT.csv) | [CSV](outputs/confirm_acl_repaired/STATS/AGREEMENT.csv) |
| Paraphrase tests | [CSV](outputs/confirm_acl_v1/STATS/PARAPHRASE_STATISTICS.csv) | [CSV](outputs/confirm_acl_repaired/STATS/PARAPHRASE_STATISTICS.csv) |
| Token-matched sensitivity | [CSV](outputs/confirm_acl_v1/STATS/TOKEN_MATCH_SUMMARY.csv) | [CSV](outputs/confirm_acl_repaired/STATS/TOKEN_MATCH_SUMMARY.csv) |
| Generation-format recovery | — | [Manifest](outputs/confirm_acl_repaired/REPAIR_MANIFEST.json) · [Audit CSV](outputs/confirm_acl_repaired/REPAIR_STATS/QA_RECOVERY.csv) |
| Blinded human-audit template | — | [CSV](outputs/confirm_acl_repaired/STATS/HUMAN_ANSWER_AUDIT_BLIND.csv) |

## Scope and limitations

- The confirmatory evidence covers three models, four languages and 200 MKQA questions; the preliminary QALD-10 experiments do not constitute a second independent confirmation.
- The marginal-probability null is a descriptive finite-sample account of the measured aggregation effect. It does not identify a neural causal mechanism or prove an absence of dependence.
- The sampled benchmark questions are new relative to the recorded preliminary runs, not necessarily new to the models' pretraining corpora.
- LLM judges have shared biases and the full ternary agreement is limited. Human audit templates are provided, but a completed human validation is not claimed.
- Format recovery and targeted retries can change the evaluated answer pool. The original frozen experiment is preserved as primary.
- Nearest token-cost matching has incomplete coverage and is exploratory.

## Citation

This repository accompanies research in preparation. For current reuse, cite the research software and artifacts rather than an unverified publication record.

```bibtex
@misc{linguacollapse2026,
  author       = {{cataug}},
  title        = {LinguaCollapse: When Multilingual Consensus Erases Correct Answers},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/cataug/LinguaCollapse},
  note         = {Research code and experimental artifacts}
}
```

No conference acceptance, journal publication, or license grant is implied by this README. Benchmark data and model weights remain subject to their respective upstream terms.

<div align="center">
  <sub>LinguaCollapse · Multilingual QA · Model diversity · Consensus diagnostics · Reproducible analysis</sub>
</div>
