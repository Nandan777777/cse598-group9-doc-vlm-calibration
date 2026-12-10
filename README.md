# Calibration of a Document VLM Under Scan Degradation

CSE 598 Operationalizing Deep Learning, Arizona State University, Fall 2026, Group 9.
Nandan Reddy Jalli, Reshikesh Reddy Puttamreddy, Darshitha Gongle.

**Question.** When scanned documents degrade, does a document vision-language model's confidence fall with its accuracy, or does it stay confident while answering wrongly?

**Main result.** On 200 DocVQA validation questions with Qwen2.5-VL-3B-Instruct, accuracy falls from 92% (original page) to 36% (10% resolution). The model's *stated* confidence ("how sure are you, 0–100?") barely moves (98% to 95%), and on held-out documents its calibration error rises from 0.05 [95% CI 0.02–0.09] to 0.54 [0.46–0.63]. A 95%-precision auto-accept gate built on it passes wrong answers for 50% of all questions at 10% resolution. Token probability, calibrated on clean development documents, shows no significant increase in calibration error, and the same gate passes wrong answers for 1–3% of questions at every level.

## Files

| File | What it does |
|---|---|
| `run_v2.py` | Inference: samples DocVQA questions, degrades each page at 5 resolutions, asks Qwen2.5-VL, records the answer, token probability, verbalized confidence, ANLS / exact-match correctness, page sharpness and document ID. Writes `results_v2/raw_v2.csv`. Needs a GPU. |
| `analyze_v2.py` | Document-level dev/test split, Platt-scaling calibration fitted on clean dev pages, ECE, AUROC, 95%-precision gate, scan-quality filter, document-level bootstrap CIs. Writes the summary CSVs and figures. CPU only. |
| `make_report_numbers.py` | Reproduces the report's Figure 1 and every number in Tables 1–2. CPU only. |
| `demo_cell.py` | One-question live demo (the "Harold Nesbitt" example) for a Colab cell. |
| `results_v2/raw_v2.csv` | Our logged outputs from the run reported in the paper (1,000 rows). |
| `requirements.txt` | Python packages. |

## Reproduce the main result

### Option A: from our logged outputs (CPU, about 5 minutes)

This reproduces every table and figure in the report from `results_v2/raw_v2.csv`, with no GPU.

```bash
pip install -r requirements.txt
python analyze_v2.py
python make_report_numbers.py
```

Outputs in `results_v2/`:
- `summary_v2.csv`: accuracy, ECE (raw, clean-fit with CI, all-dev fit, oracle), AUROC and gate coverage per signal and resolution (Table 1, Table 2)
- `gate_v2.csv`: scan-quality filter results
- `by_answer_type_v2.csv`: digits vs. text
- `fig_report.pdf` / `fig_report.png`: Figure 1 of the report
- `fig_main.png`, `fig_coverage.png`, `fig_gate.png`: additional figures

`make_report_numbers.py` prints the gate thresholds (token 0.888, verbalized 0.905), gate acceptance and precision with CIs, and the overconfidence change.

### Option B: rerun the experiment from scratch (GPU, about 45 minutes on a Colab T4)

In Google Colab: **Runtime → Change runtime type → T4 GPU**, upload the `.py` files, then run each line in its own cell:

```
!pip install -q -U transformers accelerate datasets
!N_QUESTIONS=200 python run_v2.py
!python analyze_v2.py
!python make_report_numbers.py
```

Notes:
- Do not upgrade pandas on Colab; it breaks Colab's own packages. A `pyarrow`/`cudf` dependency warning during install is harmless.
- The run is resumable: if Colab disconnects, run the same command again.
- The T4 has no bf16, so the model runs in fp16; about 1% of outputs come back broken (`"!!!!"`) and are flagged and excluded automatically. On an A100 the script uses bf16.
- A rerun regenerates `raw_v2.csv`; small differences from our numbers are possible across GPU types and library versions.

## Setup details

- Model: `Qwen/Qwen2.5-VL-3B-Instruct`, greedy decoding, processor pixels between 256·28² and 1024·28².
- Data: DocVQA validation (`lmms-lab/DocVQA`), 200 questions sampled with seed 0, 185 documents.
- Damage: downscale to 35%, 25%, 15%, 10% of resolution and upscale back (bilinear), plus the original.
- Correct = ANLS ≥ 0.5 (exact match also recorded; use `CORRECT=correct_em python analyze_v2.py`).
- Split: 40% of documents for development (74), 60% for test (111), seed 0; all questions and degraded copies of a page stay together.
- Calibration: Platt scaling on the logit of each score, fitted on clean development pages.
- Gate: lowest threshold reaching 95% precision on clean development pages, applied unchanged to all test conditions.
- CIs: bootstrap over test documents.

## Contributions

- **Nandan Reddy Jalli:** inference pipeline, confidence extraction, Colab experiment runs, live demo.
- **Reshikesh Reddy Puttamreddy:** degradation conditions, mitigation evaluation and deployment recommendations, limitations analysis.
- **Darshitha Gongle:** calibration metrics and statistical analysis, figures, results presentation.

Generative AI (Claude, Anthropic) was used for coding assistance, literature search, and drafting the report and slides. All experiments were run by the team.
