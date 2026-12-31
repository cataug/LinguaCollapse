# LinguaCollapse
## Cross-Lingual Knowledge Homogenization in Large Language Models

Исследовательский проект для одной NVIDIA A100 40 GB. Не требует обучения или
скачивания дополнительных весов. Основной вопрос: **изменение языка вопроса
меняет набор доступных проверяемых знаний или только поверхность ответа?**

### 1. Установить / запустить

Распаковать архив в /home/tahiti (каталог LinguaCollapse уже содержится в архиве):

```bash
cd /home/tahiti
unzip -o LinguaCollapse_ACL2027.zip
cd /home/tahiti/LinguaCollapse
chmod +x run.sh

# Используется существующее окружение; автоматической переустановки torch нет.
# Если нужный Python не найден автоматически:
export LINGUA_PYTHON=/home/tahiti/Forensics/.venv/bin/python

# Пути к локальным весам ищутся в RIFT/models, TimeBound/models,
# PromptStressLab/models, Forensics/models, models и HF cache.
bash run.sh doctor
bash run.sh test

# Полностью синтетическая проверка рабочего конвейера (без GPU и скачиваний).
bash run.sh mock

# Реальный короткий пилот.
bash run.sh smoke
```

Если doctor не нашёл модель:
```bash
export QWEN_PATH=/home/tahiti/RIFT/models/Qwen3-8B
export GEMMA_PATH=/home/tahiti/RIFT/models/Gemma-3-12B-it
export MISTRAL_PATH=/home/tahiti/RIFT/models/Mistral-7B-Instruct-v0.3
bash run.sh doctor
```

Проверьте фактические имена symlink. Они могли отличаться на сервере.
Если отсутствуют дополнительные зависимости, не переустанавливайте PyTorch:
```bash
"$LINGUA_PYTHON" -m pip install -r requirements-analysis.txt
# Только если не установлены inference зависимости:
"$LINGUA_PYTHON" -m pip install -r requirements-inference.txt
```

### 2. Профили

| Профиль | MKQA | QALD-10 максимум | Languages MKQA/QALD | Prompts | Draws / prompt | Models | Output modes | Upper planned generations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| smoke | 12 | 6 | 4/4 | 1 | 2 | 3 | 2 | 864 |
| fast | 100 | 30 | 4/4 | 1 | 3 | 3 | 2 | 9,360 |
| pilot | 250 | 60 | 8/4 | 2 | 4 | 3 | 2 | 107,520 |
| full | 1,000 | all eligible | 8/4 | 2 | 5 | 3 | 2 | 480,000 + 240 × QALD eligible |
| mock | 12 synthetic | 12 synthetic | 4/4 | 2 | 4 | 3 | 2 | 4,608 |

QALD eligibility is determined from the official frozen answer bindings, so actual
counts cannot be stated in advance. "full" is a 1,000-question sample of MKQA;
--mkqa 0 requests all eligible items, with a much larger job count.

Sample 0 = greedy; remaining samples = temperature 0.7, top-p 0.9.
Equal-budget ensemble comparison uses **only stochastic samples**. Thus max k is
min(number of languages, samples-1). The smoke profile tests k=1 only; fast tests
k=1,2; pilot tests k=1,2,3; full tests k=1,2,3,4.
Default batch size 8, BF16, GPU 0; dynamic batch bisection on CUDA OOM; no
automatic model quantization. One model loaded at a time. Every batch is committed
to SQLite atomically. Sampling seeds are determined by batch IDs and recorded;
a changed batch layout can change random draws. Keep one configuration per run.
Full runs can require days; measure throughput with smoke/fast.

### 3. Реальный запуск и контроль

```bash
cd /home/tahiti/LinguaCollapse
bash run.sh prepare --profile fast
bash run.sh plan --profile fast
mkdir -p LOGS
nohup bash run.sh generate --profile fast > LOGS/fast.log 2>&1 &
echo $!
# In a separate terminal:
bash run.sh monitor --profile fast --watch
tail -f LOGS/fast.log
# Once done:
bash run.sh analyze --profile fast
```

Full pipeline:
```bash
nohup bash run.sh pilot > LOGS/pilot.log 2>&1 &
bash run.sh monitor --profile pilot --watch
```

Run without stopping SpectralBudget/RIFT only if VRAM is actually free:
```bash
nvidia-smi
```
The estimated free-memory requirements are 16, 18 and 26 GiB for Mistral,
Qwen and Gemma respectively, and actual requirements depend on context and batch.
If Gemma does not fit, generate one planned model at a time, keeping the plan:
```bash
bash run.sh generate --profile fast --only-model mistral
bash run.sh generate --profile fast --only-model qwen
# Later, once >=26 GiB VRAM is available:
bash run.sh generate --profile fast --only-model gemma
bash run.sh analyze --profile fast
```
A concurrent generator on the same run is blocked with an exclusive file lock.
Do not start concurrent model loads on the same GPU. No process is killed by this code.
If interrupted, repeat the same command; completed job IDs will be skipped.
For previously marked failed jobs:
```bash
bash run.sh generate --profile fast --retry-failed
```
To audit a partial result explicitly:
```bash
bash run.sh analyze --profile fast --allow-partial
```
The report labels partial analyses. Avoid using them in the paper. Analysis skips
incomplete paired question groups; this is not an unbiased replacement for finishing.

### 4. Data and controls

- MKQA official data (10k aligned questions, 26 languages):
  https://github.com/apple/ml-mkqa
  https://arxiv.org/abs/2007.15207
  Primary subset: entity/short_phrase answerable items with complete selected
  language queries and labels. Different aliases of one answer count as **one
  answer**, not distinct facts. Excluded categories are not generalized to.
- QALD-10 official test data (394 parallel human-curated questions in four
  languages, only a subset has multiple URI gold answers):
  https://github.com/KGQA/QALD-10
  https://journals.sagepub.com/doi/abs/10.3233/SW-233471
  Use 2–20 entity answers per question, no literals, no boolean/count queries,
  no multi-column bindings. English/Chinese/German/Russian available. Use
  frozen answer QIDs, fetch labels/aliases once from Wikidata API and cache them.
  Exclude items with missing labels or ambiguous English aliases for distinct
  gold QIDs; don't silently drop facts. QALD tests incomplete and historically
  dated facts; results should not be called open-world truth.
- Raw sources: data/raw/mkqa.jsonl.gz, data/raw/qald_10.json,
  data/raw/wikidata_aliases.json. Existing downloads reused. If server download
  fails, place the official files manually at those paths; aliases are a map
  QID -> language -> list of strings. --offline-data requires complete local
  files and aliases. Archive these raw files with checksums when publishing.
- Model downloads are deliberately disabled. No remote inference API.
- Output mode "english": same target language while question language varies;
  "native": answer in question language. English metainstructions are fixed;
  prompt variants change instruction wording and placement, not answer format.
- Prompt0 vs prompt1 (paraphrases). This is an instruction-following controlled
  experiment, not evidence about reasoning in an internal language.
- Exact normalized textual alias evaluation (Unicode NFKC, casefolding, whitespace
  and punctuation) and all-languages alias sensitivity check. No learned judge.
  Format validity, recovered JSON and invalid format are separate. Treat results
  as lower-bound estimates. Manual audit includes unmatched/ambiguous responses.
- Questions are split dev/test at source ID, before any response is generated.
  Inference is closed-book (no gold facts, aliases, context or labels in prompts).
  QALD graph labels used **only for scoring**. Candidate aggregation uses blind
  normalized surface forms, never reference-guided entity merging.

### 5. Experiments and research claims

| Block | Outputs / analysis |
|---|---|
| E01 | per model, dataset, language, response mode, prompt, sampled/greedy factual accuracy, F1, precision/recall, exact-set match, format and token cost |
| E02 | paired error overlap, phi correlation, common unmatched strings (English answers only), correct-fact overlap |
| E03 | gold fact support histogram across languages, unique recovered facts, oracle pool recall gain over English |
| E04 | paired comparison of native vs English output (language-matching artifact sensitivity) |
| E05 | within-language sampled stability and stable zero-hit outputs |
| E06 | dev-only language selection: top factual F1 and greedy marginal correct-fact coverage |
| E07 | equal-draw English-repeat vs random languages, fixed languages, top-accuracy and complementary selections; first, union, strict majority, >=half, plurality, weighted aggregation |
| E08 | fraction of available validated gold facts dropped by aggregation; undefined when no correct candidate was produced |
| E09 | measured total input/output tokens and amortized batch-generation latency (not exactly equal token budgets) |
| E10 | paired test-question bootstrap CI and paired sign-permutation p-values with Holm correction across reported tests; primary diagnostic on greedy P0 |
| E11 | cross-model transfer of language ordering and weights (calibrated on other model's dev responses, same dataset) |
| E12 | stratified manual audit of unmatched, ambiguous and malformed outputs |

Main proposed method: **Complementarity-Aware Language Selection (CALS)**.
For each model/dataset, estimate language quality and select languages on
disjoint dev questions. Iteratively choose the language with maximum marginal
number of gold facts not covered by previously chosen languages, tie-break by
dev F1, then lexical order. Weighted voting uses regularized dev F1 as positive
weights. Compare to top-accuracy, random and English-repeat at identical number
of sampled draws. All test answers produced without test gold. Candidate union
is an upper-bound *pool* (not necessarily high precision); oracle recall uses gold
only as a diagnostic; do not describe it as a deployable method.

Key dimensions:
- shared factual failure (zero gold hits across languages);
- correct-fact complementarity and exclusive contributions;
- language support distribution of each gold fact;
- factual information discarded by consensus;
- difference between mixed-language draws and same-language resampling;
- effect of controlling answer language;
- validation vs token cost.

Analysis artifacts are outputs/<profile>/analysis/E*.csv, JSONL item-level files,
REPORT.json, and FIGURES/*.pdf, *.png. Every raw generated output, parsed list,
sample seed, token count, batch latency, format status and error is in jobs.sqlite.
Export via `bash run.sh export --profile fast`. For plots, PDF is vector format.
Primary contrast recommended before reading real results: prompt0, English output,
largest common k, complementary selection vs English-repeat and top-accuracy;
report MKQA and QALD separately and all models separately. Avoid cherry-picking.
Question-weighted macro estimates, with paired bootstrap resampling questions.
Holm adjustment spans all tests in E10; these mostly exploratory comparisons
should be distinguished from preregistered primary ones.

### 6. Limitations / checks before submission

1. Dataset translations are mostly from English, so this is not a representative
   benchmark of culture-specific knowledge or multilingual culture.
2. MKQA is a single-answer task; its aliases are not separate propositions.
   QALD list subset tests true multi-answer coverage but may be small after
   filtering. Report exact retained counts and date/hash of the Wikidata aliases.
3. Native-output gold aliases differ in richness. Compare English output control
   and relaxed aliases, inspect manual audit. Shared *unmatched* strings are not
   necessarily identical wrong facts. Exact string grouping can undercount
   agreement when two candidates are aliases for one entity.
4. Archived graph gold can be incomplete/dated; manually adjudicate a stratified
   sample (ideally two annotators, disagreements adjudicated). E12 exports a
   coding sheet; human audit is not performed automatically.
5. Equal draws are not equal tokens, FLOPs or wall time. Report E09.
6. No claims of causal shared training data or internal reasoning from outputs.
7. Model family and size both vary; do not attribute any differences solely to
   family. Additional matched-size models are a possible follow-up, not required.
8. No actual research outcomes bundled. Unit tests and synthetic integration test
   check code flow; actual CUDA and network data adapters require smoke testing
   on target machine. Exact source data and model checkpoints are not included.
9. Model fingerprint includes config checksums and weight file size/mtime,
   not cryptographic hashes of the tens-of-GB weight files. Archive exact model
   checkpoint revisions for publication.

### 7. Customize

```bash
bash run.sh prepare --profile fast --run-dir outputs/custom --mkqa 200 --qald 0 --samples 5
bash run.sh generate --profile fast --run-dir outputs/custom --mkqa 200 --qald 0 --samples 5
bash run.sh monitor --run-dir outputs/custom --watch
bash run.sh analyze --run-dir outputs/custom --bootstrap 5000
```

Data selection, model checkpoint metadata and generation config are frozen in
manifest.json and data_manifest.json. If configuration changes, use a fresh
--run-dir. Never delete existing results just to change settings. No network
access is needed for generation or analysis once datasets and weights are local.
