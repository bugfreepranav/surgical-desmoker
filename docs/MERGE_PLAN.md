# Merge Plan: Stacked `agent/*` Branches vs `origin/master`

Reconciliation plan for Pranav's solo `surgical-desmoker` repository after inspecting `git fetch origin master` and running dry-run `git merge-tree` checks (no actual merge, rebase, or push to `master` was performed).

---

## Current Ref Snapshot

| Ref | Commit | Summary |
| :--- | :--- | :--- |
| Local `master` (stale) | `384ca5a` | Last local commit before `origin/master` moved ahead |
| Remote `origin/master` | `69d1fad` | **2 commits ahead** of `384ca5a` (`61d0234`, `69d1fad`) |
| `agent/desmoker-phase1` | `e2c8c25` | Phase 1 Image Studio web app, tests, `.gitignore`, `README.md` |
| `agent/desmoker-eval` | `af5094d` | `eval_metrics.py`, NumPy PSNR/SSIM, tests, `docs/DATASETS.md` |
| `agent/desmoker-readme-review` | `3c1cf91` | `README.md` rewrite, `docs/BUG_REVIEW.md`, 3 small safe fixes |
| `agent/desmoker-bugfix` | `d7df369` | 6 High/Medium fixes (atomic uploads, threadpool endpoints, etc.) |
| `agent/desmoker-batch` | `192dd87` | `batch_desmoke.py`, tests, `README.md` Phase 2 update |
| `agent/desmoker-video` | `b9d9116` | `video_desmoke.py`, shared `log_engine_status`, tests, `README.md` |
| `agent/desmoker-training` | *(this branch)* | `train.py`, `docs/TRAINING.md`, `docs/MERGE_PLAN.md`, `tests/test_training.py` |

---

## What Changed on `origin/master` (`384ca5a..69d1fad`)

1. **`61d0234` — `chore: remove duplicate nested surgical-desmoker directory and promote requirements.txt`**
   - Moved `surgical-desmoker/requirements.txt` → `requirements.txt` (repo root).
   - Moved `surgical-desmoker/trained_models/README.md` → `trained_models/README.md`.
   - Deleted the 14 duplicate files under `surgical-desmoker/` (`README.md`, `__init__.py`, `data/*`, `models/*`, `utils/*`, `main.py`, `option.py`, `surgical_desmoker.py`, `test.py`).
2. **`69d1fad` — `Add --amp, --lr, --lr_head and NaN guard`**
   - Modified `surgical_desmoker.py` (+24 / -8 lines): added fp16 `--amp` + `GradScaler`, split `--lr` (ViT backbone) / `--lr_head` (decoder+head), and NaN/inf loss abort guard.

---

## Dry-Run `git merge-tree` Result & Conflict Risk by File

Command run:
```bash
git merge-tree --write-tree --name-only origin/master agent/desmoker-video
# Output: 7716cf61b6dc931e34379f6abaca654373daac89
# Exit code: 0 (zero text conflicts)
```

### File-Level Risk Matrix

| File(s) | Touched by `origin/master`? | Touched by `agent/*`? | Conflict Risk | Notes |
| :--- | :---: | :---: | :--- | :--- |
| `surgical-desmoker/*` (14 deleted) | Yes (deleted) | No | **None** | Clean deletion on merge |
| `requirements.txt` (moved from nested dir) | Yes (added at root) | No | **None (git) / Low (semantic)** | Update docs/messages that still say `surgical-desmoker/requirements.txt` |
| `trained_models/README.md` (moved) | Yes (added) | No | **None** | No overlap with `.pt` ignore rules |
| `surgical_desmoker.py` | Yes (`69d1fad`) | No | **None (git) / Low (semantic)** | Standalone script now has `--amp`, `--lr`, `--lr_head`, NaN guard; `train.py` is the modular equivalent |
| `README.md` | No | Yes | **None (git) / Medium (semantic)** | After merge, remove lines referencing `surgical-desmoker/` and note root `requirements.txt` exists |
| `video_desmoke.py` | No | Yes | **None (git) / Low (semantic)** | Docstring and missing-`cv2` error message reference `surgical-desmoker/requirements.txt` → update to `requirements.txt` |
| `docs/TRAINING.md` | No | Yes | **None** | References `origin/master` `69d1fad` already |
| `app/*`, `tests/*`, `eval_metrics.py`, `batch_desmoke.py`, `train.py`, `utils/*`, `.gitignore`, `requirements-app.txt`, `run_app.py`, `docs/*` | No | Yes | **None** | Zero path overlap with `origin/master` |

---

## Step-by-Step Reconciliation Plan (for Pranav)

### Step 1 — Fetch and Fast-Forward Local `master`
```bash
git fetch origin
git checkout master
git merge --ff-only origin/master
```
Verify `git rev-parse master` equals `69d1fad`.

### Step 2 — Choose PR Merge Strategy

**Option A (Recommended — Single Reviewable PR from the Tip):**
Rebase the tip branch or merge `origin/master` into `agent/desmoker-training` on a clean PR branch, review one cumulative diff, and merge once into `master`.

```bash
git checkout agent/desmoker-training
git merge --no-ff origin/master   # or git rebase origin/master on a new PR branch
# Resolve zero expected git conflicts, then run full checks:
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m ruff check app tests run_app.py batch_desmoke.py video_desmoke.py eval_metrics.py train.py utils
```

**Option B (Stacked PR Chain — Merge in Exact Order):**
If merging each branch as its own PR against `master`, merge strictly bottom-to-top using **merge commits** (not squash, to avoid repeating commits in subsequent PR diffs):
1. `agent/desmoker-phase1` (`e2c8c25`) → `master`
2. `agent/desmoker-eval` (`af5094d`) → `master`
3. `agent/desmoker-readme-review` (`3c1cf91`) → `master`
4. `agent/desmoker-bugfix` (`d7df369`) → `master`
5. `agent/desmoker-batch` (`192dd87`) → `master`
6. `agent/desmoker-video` (`b9d9116`) → `master`
7. `agent/desmoker-training` *(tip)* → `master`

### Step 3 — Small Post-Merge Follow-Up Commit
Once `origin/master` (`61d0234`) is merged in, fix the 2 stale path references in one tiny commit:
1. Update `README.md` (remove `surgical-desmoker/` from the Project Structure tree, update the note about root `requirements.txt`, and point optional `opencv-python` install note to `requirements.txt`).
2. Update `video_desmoke.py` docstring and `_require_cv2()` error message from `surgical-desmoker/requirements.txt` to `requirements.txt`.
3. Decide what to do with the local untracked files (`.agents/`, `skills-lock.json`, `PROJECT_STATUS.md`).
