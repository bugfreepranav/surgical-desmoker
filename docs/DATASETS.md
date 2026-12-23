# Public Laparoscopic & Endoscopic Desmoking Datasets

Shortlist of public datasets relevant to training, benchmarking, and evaluating Pranav's solo surgical desmoking project.

**Date Checked:** `2026-12-23` (via official repository/institutional web searches; **no datasets were downloaded**).

> **Important:** Do **not** download or commit datasets into this repository. Local dataset directories (`datasets/`, `data/clean_frames/`, `data/smoky/`, `data/clean/`) are ignored in `.gitignore`.  
> **Verification note:** Items marked **Unverified** could not be confirmed from an indexed official licence card or primary terms page on `2026-12-23`. Always inspect the live licence file or portal terms before downloading or using any dataset.

---

## Licence & Access Verdict Table (Checked `2026-12-23`)

| Dataset | Licence | Commercial Use | Redistribution | Attribution | Access Gating | Source URL |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SeeThroughSmoke** (`arXiv:2603.25867`) | **Unverified** (not indexed in HF search) | **Unverified** | **Unverified** | Cite Lu et al., `arXiv:2603.25867` / MICCAI | **Unverified** (HF dataset card not indexed) | https://huggingface.co/datasets/artJiang20/SeeThroughSmoke |
| **DesmokeData** (`wxia43/DesmokeData`) | **Apache License 2.0** (GitHub repo; confirm data vs. code scope in `LICENSE`) | Permitted under Apache 2.0 (if data is covered) | Permitted with notice/attribution under Apache 2.0 | Required (copyright notice + cite Xia et al.) | Open on GitHub; no registration noted | https://github.com/wxia43/DesmokeData |
| **DeSmoke-LAP** (UCL WEISS) | **CC BY-NC-SA 4.0** (`DOI: 10.5522/04/30536189`) | **No** (Non-Commercial) | ShareAlike under CC BY-NC-SA 4.0 (NC only) | Required (cite DeSmoke-LAP / UCL) | Institutional open data repository (registration requirement **Unverified**) | https://www.ucl.ac.uk/interventional-surgical-sciences/weiss-open-research/weiss-open-data-server/desmoke-lap |
| **Cholec80** (CAMMA, Strasbourg) | **CC BY-NC-SA 4.0** | **No** (Non-Commercial; commercial requires separate agreement) | ShareAlike / non-commercial; raw redistribution restricted | Required (cite Twinanda et al., *EndoNet*, IEEE TMI 2016) | **Yes** — registration/request form & approval | https://camma.unistra.fr/datasets/ |
| **STSVD** (STANet) | **"Academic use only"** (exact SPDX/legal text **Unverified**) | **No** (academic/non-commercial stated) | **Unverified** | Cite STANet / STSVD paper | Project website download (form gating **Unverified**) | https://simon-leong.github.io/STSVD/ |
| **Hamlyn Centre Endoscopic Video Dataset** | Academic/non-commercial research terms (exact per-sub-dataset licence **Unverified**) | **No** (research/non-commercial stated; verify per sub-dataset) | Restricted / authorization typically required (**Unverified**) | Required (cite Imperial College London Hamlyn Centre + sub-dataset paper) | Varies by sub-dataset (**Unverified**) | http://hamlyn.doc.ic.ac.uk/vision/ |

---

## Dataset Details & Suitability Notes

### 1. SeeThroughSmoke (`arXiv:2603.25867`)
- **Paper:** *"Seeing Through Smoke: Surgical Desmoking for Improved Visual Perception"* (Lu et al., `arXiv:2603.25867` / MICCAI) — the paper reimplemented in this repository.
- **Size & composition:** Paper reports **5,817 real paired images** (da Vinci system) plus a synthetic blending pipeline producing **>80,000 paired samples**. Download size in GB is **Unverified**.
- **Licence verdict (`2026-12-23`):** **Unverified** — MICCAI references `https://huggingface.co/datasets/artJiang20/SeeThroughSmoke`, but the Hugging Face dataset card licence tag and gating status were not indexed in search. Inspect the live page before use.
- **Suitability:** Closest match to `SurgicalDesmoker` (`train.py` paired training and `eval_metrics.py` PSNR/SSIM evaluation).

### 2. DesmokeData (`wxia43/DesmokeData`)
- **Paper:** Xia et al., *A New Benchmark In Vivo Paired Dataset for Laparoscopic Image De-smoking* (MICCAI / IEEE TMI).
- **Size & composition:** Initial baseline release reports **961 real *in vivo* pairs** from 21 sequences across 63 laparoscopic prostatectomy recordings; README notes **>3,000 pairs** total. Archive size in MB/GB is **Unverified**.
- **Licence verdict (`2026-12-23`):** **Apache License 2.0** reported on GitHub (permits research & commercial use, modification, and redistribution with attribution and license notice). Confirm directly inside the repository's `LICENSE` file that Apache-2.0 applies to the dataset files as well as code.
- **Suitability:** Best direct fit for `train.py` / `PairedSmokeDataset` and `eval_metrics.py`.

### 3. DeSmoke-LAP (UCL WEISS Open Data Server)
- **Source:** UCL WEISS Open Data Server (`DOI: 10.5522/04/30536189`).
- **Size & composition:** **1.79 GB** download. 10 robot-assisted laparoscopic hysterectomy videos (1 fps): **3,000 hazy/smoky** + **3,000 clear** training images (**unpaired**), plus **500 testing smoky frames**.
- **Licence verdict (`2026-12-23`):** **CC BY-NC-SA 4.0** (non-commercial research only, attribution required, ShareAlike on distributed adaptations). Whether login/registration is required on the portal is **Unverified**.
- **Suitability:** Clear frames work with synthetic pipelines (`CleanFrameDataset` + `GPUSmokeSynthesizer` / `SmokeDataset`); unpaired smoky clips fit visual testing in Image Studio, not paired PSNR/SSIM evaluation.

### 4. Cholec80 (CAMMA, University of Strasbourg)
- **Paper:** Twinanda et al., *EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos*, IEEE TMI 2016.
- **Size & composition:** 80 HD laparoscopic cholecystectomy videos (25 fps, 13 surgeons, >370,000 frames); secondary sources report ~**85 GB extracted** (~**166 GB** peak space during download/unpack; confirm on portal).
- **Licence verdict (`2026-12-23`):** **CC BY-NC-SA 4.0** — non-commercial scientific research only; commercial use requires a separate agreement; cite *EndoNet*; access gated via **CAMMA registration/request form**.
- **Suitability:** Large clean-frame source for synthetic smoke training (`main.py` / `surgical_desmoker.py`); no smoky/clean ground-truth pairs.

### 5. STSVD — Smoke-Type-Aware Laparoscopic Video Desmoking (STANet)
- **Source:** https://simon-leong.github.io/STSVD/
- **Size & composition:** **12,000 synthetic frames** (100-frame MP4/H.264 clips at **720×1080**) across *Diffusion*, *Ambient*, and *Entangled* smoke regimes with per-frame mask PNGs and CSV metadata. Archive size in GB is **Unverified**.
- **Licence verdict (`2026-12-23`):** Project materials state **"Academic use only"** (non-commercial); exact SPDX/redistribution text and whether downloads are form-gated remain **Unverified**.
- **Suitability:** Strong fit for Phase 2 video desmoking, temporal-consistency checks, and smoke-map supervision.

### 6. Hamlyn Centre Laparoscopic / Endoscopic Video Dataset
- **Source:** http://hamlyn.doc.ic.ac.uk/vision/ (Imperial College London).
- **Size & composition:** Varied monocular/stereo endoscopic sequences; exact size depends on sub-dataset (**Unverified**).
- **Licence verdict (`2026-12-23`):** Freely available for academic/research/non-commercial use with citation of Imperial College London and the corresponding paper; exact per-sub-dataset licence text, redistribution terms, and registration vary (**Unverified**).
- **Suitability:** Supplementary endoscopic domain-generalization data.

---

## Recommended Starting Order
1. **DesmokeData** (`Apache-2.0`, verify `LICENSE` covers data) for a first real paired baseline (`train.py` + `eval_metrics.py`).
2. **SeeThroughSmoke** (`arXiv:2603.25867`) once its Hugging Face dataset card licence & gating are verified directly in a browser.
3. **DeSmoke-LAP** (`1.79 GB`, `CC BY-NC-SA 4.0`) for compact non-commercial experiments before downloading **Cholec80** (~85 GB extracted).
4. **STSVD** for Phase 2 video/temporal evaluation after confirming its exact redistribution terms.
