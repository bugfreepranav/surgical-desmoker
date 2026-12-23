# Public Laparoscopic & Endoscopic Desmoking Datasets

Shortlist of public datasets relevant to training, benchmarking, and evaluating this solo surgical desmoking project.

> **Important:** Do **not** download or commit datasets into this repository. Local dataset directories (`datasets/`, `data/clean_frames/`, `data/smoky/`, `data/clean/`) are ignored in `.gitignore`.  
> **Verification note:** Details marked **Unverified** could not be confirmed directly from primary license or download pages during compilation. Always review the official dataset license and terms before downloading or using any dataset.

---

## Summary Table

| Dataset | Type / Pairing | License | Access / Registration | Size | Best Fit in This Repo |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SeeThroughSmoke** (`arXiv:2603.25867`) | Real paired (da Vinci) + paper synthetic pipeline | **Unverified** | HF handle `artJiang20/SeeThroughSmoke` referenced in paper search results; gating/registration **Unverified** | 5,817 real pairs (+ >80,000 synthetic pairs reported in paper); download GB **Unverified** | Closest benchmark to this repo's target paper (`PairedDataset`, `eval_metrics.py`) |
| **DesmokeData** (`wxia43/DesmokeData`) | Real *in vivo* paired (laparoscopic prostatectomy) | Apache License 2.0 (reported on GitHub; confirm whether data terms differ from code terms) | Direct GitHub access reported; no registration noted | 961 initial core pairs (21 sequences / 63 recordings); README notes >3,000 pairs total; archive GB **Unverified** | Direct fit for `PairedDataset` and real-pair PSNR/SSIM evaluation |
| **DeSmoke-LAP** (UCL WEISS) | Real **unpaired** smoky/clear (laparoscopic hysterectomy) + test clips | CC BY-NC-SA 4.0 (Non-Commercial, ShareAlike) | Hosted on UCL WEISS Open Data Server (`DOI: 10.5522/04/30536189`); registration requirement **Unverified** | 1.79 GB (3,000 smoky + 3,000 clear training frames at 1 fps; 500 test smoky frames) | Clear frames fit `CleanFrameDataset` / `GPUSmokeSynthesizer`; unpaired test clips require qualitative or no-reference eval |
| **Cholec80** (CAMMA, Strasbourg) | Laparoscopic cholecystectomy videos (no smoky/clean GT pairs) | CC BY-NC-SA 4.0 (Non-Commercial, ShareAlike; citation required) | Registration / data request form & approval required via CAMMA portal | 80 HD videos (25 fps, >370,000 frames); ~85 GB extracted (~166 GB peak during download/unpack; confirm on portal) | Source of clean frames for synthetic smoke training (`CleanFrameDataset` / `SmokeDataset`) |
| **STSVD** (STANet) | Synthetic paired video clips + smoke masks (3 smoke regimes) | "Academic use only" (exact license text **Unverified**) | Project page listed; whether direct download or form-gated is **Unverified** | 12,000 frames (100-frame clips at 720×1080); archive GB **Unverified** | Strong fit for Phase 2 video desmoking, temporal consistency, and smoke-map supervision |
| **Hamlyn Centre Endoscopic Video Dataset** | Monocular/stereo endoscopic videos (varied sub-datasets) | Typically non-commercial academic (exact per-sub-dataset license **Unverified**) | Access/registration varies by sub-dataset (**Unverified**) | Varies by sub-dataset (**Unverified**) | Additional endoscopic source for synthetic smoke tests and domain generalization |

---

## Dataset Details & Suitability Notes

### 1. SeeThroughSmoke (`arXiv:2603.25867`)
- **Paper:** *"Seeing Through Smoke: Surgical Desmoking for Improved Visual Perception"* (Lu et al., `arXiv:2603.25867`) — the exact paper reimplemented in this repository.
- **Referenced dataset location:** Hugging Face `artJiang20/SeeThroughSmoke` (note: direct search did not return an indexed Hugging Face repo page, so availability, URL, license, and gating are **Unverified**).
- **Size & composition:** Paper reports **5,817 real paired images** captured on the da Vinci robotic surgical system, alongside a synthetic blending pipeline producing **>80,000 paired samples**. Download size in GB is **Unverified**.
- **License & access:** **Unverified** (check Hugging Face model/dataset card and paper repository before use).
- **Suitability:** Highest alignment with `SurgicalDesmoker` (`PairedDataset` training and `eval_metrics.py` paired PSNR/SSIM evaluation).

### 2. DesmokeData (`wxia43/DesmokeData`)
- **Source:** https://github.com/wxia43/DesmokeData (Xia et al., *A New Benchmark In Vivo Paired Dataset for Laparoscopic Image De-smoking*, MICCAI / IEEE TMI).
- **License:** **Apache License 2.0** (reported in repository search results; verify on GitHub `LICENSE` / README that it covers both dataset files and code).
- **Access:** Openly hosted on GitHub; no special registration reported.
- **Size & composition:** Initial baseline release reports **961 real *in vivo* pairs** from 21 sequences across 63 laparoscopic prostatectomy recordings; repository notes **over 3,000 pairs** for the full dataset. Download archive size in MB/GB is **Unverified**.
- **Suitability:** Directly usable with `surgical_desmoker.py train --smoky_dir ... --clean_dir ...` (`PairedDataset`) and `eval_metrics.py`, since smoky frames have corresponding clean ground truth. Note that real-world pairs still lack explicit smoke-map annotations (so `PairedDataset` derives the target from `|smoky - clean|`).

### 3. DeSmoke-LAP (UCL WEISS Open Data Server)
- **Source:** https://www.ucl.ac.uk/interventional-surgical-sciences/weiss-open-research/weiss-open-data-server/desmoke-lap (`DOI: 10.5522/04/30536189`).
- **License:** **CC BY-NC-SA 4.0** (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International) — **non-commercial** only; derivatives distributed publicly must use the same license.
- **Access:** Hosted on UCL WEISS Open Data Server; whether account/registration is required is **Unverified**.
- **Size & composition:** **1.79 GB** download. Derived from 10 robot-assisted laparoscopic hysterectomy videos at 1 fps: **3,000 hazy/smoky** and **3,000 clear** training images, plus **500 testing smoky frames** (50 frames per procedure).
- **Suitability:** Clear images can feed `CleanFrameDataset` + `GPUSmokeSynthesizer` / `SmokeDataset`, and hazy test clips are useful for visual testing in the Phase 1 Image Studio web app. Because training pairs are **unpaired**, it cannot be used directly with `PairedDataset` or paired PSNR/SSIM evaluation in `eval_metrics.py`.

### 4. Cholec80 (CAMMA, University of Strasbourg)
- **Source:** https://camma.unistra.fr/datasets/ (Twinanda et al., *EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos*, IEEE TMI 2016).
- **License:** **CC BY-NC-SA 4.0** — **non-commercial** scientific research only; citation of the *EndoNet* paper required; redistribution prohibited.
- **Access:** Requires submitting CAMMA's **registration / data request form** and awaiting approval.
- **Size & composition:** 80 HD laparoscopic cholecystectomy videos (25 fps, 13 surgeons, >370,000 frames). Secondary documentation reports ~**85 GB extracted** (~**166 GB** peak space during download and extraction) — confirm current size on the official portal.
- **Suitability:** Standard large-scale source of diverse laparoscopic frames for **synthetic smoke training** (`CleanFrameDataset` + `GPUSmokeSynthesizer`, matching the synthetic workflow in `main.py` and `surgical_desmoker.py`). Does **not** provide paired smoky/clean ground truth.

### 5. STSVD — Smoke-Type-Aware Laparoscopic Video Desmoking (STANet)
- **Source:** https://simon-leong.github.io/STSVD/
- **License:** Project materials state **"Academic use only"**; exact SPDX/legal license text is **Unverified**.
- **Access:** Download instructions hosted on the project page; whether direct download or form-based approval is required is **Unverified**.
- **Size & composition:** **12,000 synthetic frames** organized into 100-frame video clips at **720×1080**, covering *Diffusion*, *Ambient*, and *Entangled* smoke regimes with per-frame mask annotations. Archive size in GB is **Unverified**.
- **Suitability:** Strong candidate for **Phase 2 (Video Pipeline)** temporal-consistency testing and for supervised training of both clean output `J` and smoke density map `S` using real per-frame masks.

### 6. Hamlyn Centre Laparoscopic / Endoscopic Video Dataset
- **Source:** Hamlyn Centre for Robotic Surgery, Imperial College London (specific sub-dataset portals vary; URL not pinned here).
- **License:** Commonly cited for non-commercial academic research with attribution; exact per-sub-dataset license text is **Unverified**.
- **Access:** Registration/request procedures vary by sub-dataset (**Unverified**).
- **Size & composition:** Multiple monocular/stereo endoscopic sequences; exact size depends on sub-dataset (**Unverified**).
- **Suitability:** Useful supplementary data for cross-dataset generalization tests or synthetic smoke generation.

---

## Practical Recommendation for Next Steps
1. Start with **DesmokeData** (`Apache-2.0`, real *in vivo* pairs, direct GitHub access) for a small paired baseline run and `eval_metrics.py` PSNR/SSIM benchmark — and verify `LICENSE` on the repo first.
2. Check **SeeThroughSmoke** (`artJiang20/SeeThroughSmoke`) directly on Hugging Face to confirm availability and license terms since it matches `arXiv:2603.25867`.
3. Use **DeSmoke-LAP** (1.79 GB, `CC BY-NC-SA 4.0`) for compact non-commercial experiments (clean frames + synthetic smoke + qualitative checks on real smoky clips) before committing disk space for **Cholec80** (~85 GB extracted).
4. Reserve **STSVD** for Phase 2 video/temporal-consistency evaluation once its exact license/download terms are verified on the project page.
