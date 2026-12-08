# Reproducing VisReason with Qwen2.5-VL-7B-Instruct
### Benchmark Reproduction, Hungarian Box Matching and Error Analysis

**MSc Project, 2026 · Indian Institute of Technology Bombay**
**Author:** Khushi (25n0464)
**Guide:** Prof. Manjesh Kumar Hanawal, Industrial Engineering and Operations Research, IIT Bombay

The full write-up is in [`Project_Report.pdf`](Project_Report.pdf).

---

## Overview

[VisReason](https://github.com/CASIA-IVA-Lab/VisReason) (Guo et al., Findings of ACL 2026, arXiv:2605.25364) is a benchmark of 1,505 vision-centric reasoning questions in ten categories. The paper reports an average accuracy of **7.2%** for the open model Qwen2.5-VL-7B-Instruct, and **0.0% / 0.3%** on the two bounding-box categories (Localized Reasoning and Spot the Difference).

This project has three connected parts, all based on the saved answers of one complete run on a university GPU server (**Run A**):

| # | Component | Question it answers |
|---|-----------|---------------------|
| 1 | **Reproduction** | Can the paper's results be reproduced with the official code, and which scores are comparable? |
| 2 | **Hungarian matching** | Is the released scorer's order-based box pairing the cause of the near-zero box scores? |
| 3 | **Error analysis** | Of the 1,325 incorrect answers, how many are real model errors, how many come from format or scoring, and how reliably can causes be identified? |

## Key Results

| Finding | Result |
|---|---|
| Class 1, Localized Reasoning (IoU, no judge) | **0.0%** (0 of 65 boxes matched). Paper: 0.0% |
| Class 2, Spot the Difference (IoU, no judge) | **0.2%** (1 of 752). Paper: 0.3% |
| Hungarian re-scoring, class 2 | 1 → 3 of 752 matched (acc-avg 0.0020 → 0.0044). Class 1 stays 0 of 65 |
| Conclusion on pairing | Pairing rule is **not** the cause of the near-zero scores |
| Class 1 failure mode | Correct number of boxes in all 40 questions, but placed in the wrong location |
| Class 2 failure mode | Only 326 boxes returned for 752 targets |
| Missing `\boxed{}` | 460 of 1,365 text answers (33.7%) → automatically marked false; 85 of them equal the reference after normalisation |
| Substitute judge vs exact comparison | Agrees on all 575 single-letter multiple-choice answers |
| Error sample (n = 150) | 107 (71.3%) confirmed model errors, 10 (6.7%) format-only; cause backed by evidence for only 62 of 150 |

> **Important caveat.** The official judge (GPT-5-mini) was not available. Classes 3–10 were scored with a **substitute judge (Qwen2.5-7B-Instruct)**. Those scores are *not* official VisReason results and are **not comparable** with the paper. Only the two bounding-box classes, which need no judge model, are compared.

### Paper protocol vs. released code

Four differences were found (details in report §4.7):

| Aspect | Paper | Released code (used here) |
|---|---|---|
| Box pairing | Hungarian matching | Order-based pairing |
| Threshold | IoU > 0.5 | IoU ≥ 0.5 |
| MC / fill-in-the-blank | Regex extraction, direct comparison | First `\boxed{}` sent to judge model |
| Prompt mode | Chain-of-thought | `nocot` by default (used here) |

## Repository Contents

This repository has two files:

| File | Description |
|---|---|
| `Project_Report.pdf` | The full MSc project report |
| `MscProject.zip` | All code, saved results, logs and analysis files (about 4 MB, 59 files) |

All code and data are inside the zip. Download and extract it first:

```bash
git clone <this-repo-url>
cd <repo-folder>
unzip MscProject.zip
cd VisReason_MSc_Final_Package
```

All commands below are run from inside `VisReason_MSc_Final_Package/` (the "package root").

## Structure of `MscProject.zip`

```
VisReason_MSc_Final_Package/
├── VisReason_MSc_Report_Final.pdf     # another version of the report (43 pages); Project_Report.pdf in the repo root has 41 pages
├── README_FINAL.md                    # detailed package notes and limitations
├── MANIFEST.sha256                    # checksums of the package files
│
├── 1_reproduction/                    # Part 1: Run A
│   ├── test_vLLM.py                   # official inference script (unchanged)
│   ├── judge.py                       # official scorer (unchanged)
│   ├── utils/bbox_utils.py            # official box parsing and IoU
│   ├── qwen_shim_server.py            # Flask + Transformers server (replaces vLLM), port 8008
│   ├── qwen_judge_shim_server.py      # substitute judge server, port 8009
│   ├── requirements_frozen.txt        # pip freeze of the Run A environment
│   ├── README_reproduction_original.md# exact commands used for Run A
│   ├── results/qwen2.5-vl-7b-instruct/# class_N_results.json, class_N_judge.json, summary*.json
│   ├── analysis/                      # box-class recomputation and Fig. 4 script
│   └── logs/                          # server and run logs
│
├── 2_bbox_diagnosis/                  # Part 2: Hungarian matching
│   ├── scripts/hungarian_check.py
│   └── results/hungarian_check_output.txt
│
├── 3_error_analysis/                  # Part 3: error analysis
│   ├── error_analysis_verified.py     # generates every file below
│   ├── error_analysis_report.md, audit_log.md
│   ├── error_analysis_sample_verified.csv   # the 150 sampled errors with labels
│   ├── review_sheet_verified.csv            # rows for human review
│   ├── judge_review_candidates.csv          # 18 judge verdicts to review
│   ├── error_examples_verified.csv          # examples used in Table 17
│   ├── manual_labels_v1_analyst.csv         # input labels (re-tiered by evidence)
│   ├── charts/
│   └── v1_superseded/                 # earlier version, kept for traceability only
│
└── supplementary/
    ├── verify_runA.py                 # independent recomputation of the report's numbers
    └── verified_numbers.txt
```

## Environment

Run A used:

| Component | Setting |
|---|---|
| GPU | 2× NVIDIA RTX A5000 (one used), driver 550.163.01 |
| Software | Python 3.13.5, PyTorch 2.6.0+cu124, Transformers 5.17.0, Accelerate 1.15.0, Flask 3.1.3 |
| Model | `Qwen/Qwen2.5-VL-7B-Instruct`, bfloat16, no fine-tuning |
| Inference mode | `nocot`, max 1,024 new tokens, checkpoint default decoding |
| Judge (classes 3–10) | `Qwen2.5-7B-Instruct` (substitute), max 16 new tokens |

The full package list is in `1_reproduction/requirements_frozen.txt`.

## Reproducing the Analyses (no GPU needed)

Parts 2 and 3 and the verification only read the saved Run A answers, so they run on a normal CPU machine with Python 3, `numpy`, `scipy` and (for charts) `matplotlib`. Run all commands from the package root. Some scripts rewrite their own output files, so work on a copy.

```bash
# Part 2: ordered vs Hungarian pairing on the saved boxes
python 2_bbox_diagnosis/scripts/hungarian_check.py .
# expected: class 1: 0 / 0 matched; class 2: 1 -> 3 of 752 (acc-avg 0.0020 -> 0.0044)

# Independent check of the report's key numbers
python supplementary/verify_runA.py .
# expected: every line "OK"

# Failure modes of the box classes (report Table 8)
python 1_reproduction/analysis/server_bbox_analysis.py .

# Part 3: error analysis (regenerates the CSVs, report and charts)
python 3_error_analysis/error_analysis_verified.py \
    --pkg . \
    --labels 3_error_analysis/manual_labels_v1_analyst.csv \
    --prior-sample 3_error_analysis/v1_superseded/error_analysis_sample.csv \
    --out /tmp/ea_check
```

## Re-running the Benchmark (needs a GPU)

This is not required to check the report. The VisReason dataset (Hugging Face: `CASIA-IVA-Lab/VisReason`) is **not included** in this package; place it in `./data/` and run from the repository root. Order used for Run A:

```bash
# 1. Start the model server
CUDA_VISIBLE_DEVICES=1 nohup python qwen_shim_server.py > shim_server.log 2>&1 &

# 2. Inference on all 1,505 questions (no chain of thought)
nohup python test_vLLM.py qwen2.5-vl-7b-instruct nocot --host localhost --port 8008 > full_run.log 2>&1 &

# 3. Score the bounding-box classes (1-2) and attempt the official judge
python judge.py gpt-5-mini ./results/qwen2.5-vl-7b-instruct
#    (needs an API key; without one it stops at class 3)

# 4. Substitute judge for classes 3-10 (stop the model server first)
HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=1 nohup python qwen_judge_shim_server.py > judge_shim_server.log 2>&1 &
#    set API_KEY (dummy) and BASE_URL (the judge server, port 8009), then:
python judge.py Qwen/Qwen2.5-7B-Instruct ./results/qwen2.5-vl-7b-instruct
```

To follow the paper's method more closely, use the `cot` mode of `test_vLLM.py` and score boxes with Hungarian matching (listed under future work).

## Limitations

- **Substitute judge:** classes 3–10 scores, and the pool of errors built from them, are not official.
- **Method differences:** Run A used the released defaults (order-based pairing, no chain of thought), not the paper's exact method.
- **Serving framework:** Transformers via Flask instead of vLLM; small numerical differences cannot be ruled out.
- **Single run:** decoding used checkpoint defaults, and run-to-run variation was not measured.
- **Error analysis:** the sample is 150 of 1,325 errors; cause labels are not human-verified (each has an evidence tier A/B/C); images were inspected for only one sampled question.
- **Hungarian experiment:** uses coordinates only; the images of the three matched class 2 questions were not checked.
- **Package notes:** `verify_runA.py` was written for this package; `make_figures.py` (cited in the report appendix) is not included; `hungarian_check.py` was trimmed to Run A only; some log files have usernames and server addresses redacted. See `README_FINAL.md` §4 for details.

## Future Work

Re-score classes 3–10 with the official GPT-5-mini judge · run `cot` mode with Hungarian scoring · finish human review of the flagged rows and judge verdicts · report a format-independent score for class 5 · inspect images of all box questions · repeat runs to measure variance. Ideas for improving the model (stricter answer format, checking the coordinate frame, two-step grounding, tiling, difference tools, LoRA, IoU-reward RL) are listed in report §8.2 as plans, not results.

## References

- L. Guo et al. *Can MLLMs reason beyond language? VisReason: A comprehensive benchmark for vision-centric reasoning.* Findings of ACL 2026. arXiv:2605.25364.
- Official code and data: https://github.com/CASIA-IVA-Lab/VisReason
- S. Bai et al. *Qwen2.5-VL Technical Report.* arXiv:2502.13923, 2025.

