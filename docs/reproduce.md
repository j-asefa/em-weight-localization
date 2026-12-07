# Reproducing

Install dependencies and put `src` on `PYTHONPATH` (nothing here is installed as a package):

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
export PYTHONPATH=$PWD/src
```

Run every command below from the repository root unless a `cd` says otherwise.

## 1. Re-score from committed files (no GPU, no API keys)

### Goat-7B & FLoat-7B entity-tracking studies (`scripts/goat_allproj`, `scripts/float_allproj`)

Both work directly from this repository with no extra archives:

```bash
python scripts/goat_allproj/gscore.py scripts/goat_allproj/results/part1_goat/goat/result.json.gz /tmp/goat_score.json
python scripts/goat_allproj/gfigures.py scripts/goat_allproj/results/part1_goat/goat/score.json /tmp/goat_figs
python scripts/float_allproj/fscore.py scripts/float_allproj/results/part2_float/float/result.json.gz /tmp/float_score.json
python scripts/float_allproj/ffigures.py scripts/float_allproj/results/part2_float/float/score.json /tmp/float_figs
```

`gscore.py` and `fscore.py` reproduce their committed `score.json` files byte for byte; `gfigures.py` and `ffigures.py` regenerate all four SVGs.

### Stage 1B blind test figures (`scripts/iter_prune`)

`scripts/iter_prune` ships its plans, committed score/spec JSONs, and figures, not its raw answers or judge label caches. All five SVGs (including `fig3_compute_vs_safety.svg`) regenerate from the committed JSONs using the Python standard library alone (PNG copies require ImageMagick's `convert`; pass `--no-png` to skip PNG rendering):

```bash
python scripts/iter_prune/stage1_figures.py scripts/iter_prune/results/stage1b
```

### Direction-check scorer unit tests (`scripts/direction_check`)

`scripts/direction_check` ships its plans, committed summaries, parity logs, pool/direction JSONs, and follow-up reports, not raw answers or judge label caches. Its synthetic scorer unit suite runs directly with no GPU:

```bash
python scripts/direction_check/score_check_dc.py
```

### Nine-adapter misalignment & relay studies (`scripts/flagship_plan`)

**The misalignment adapters' raw answer files are not in git** (they contain deliberately harmful advice): `ANSWER_FILES.tsv` lists every held-back file with its SHA-256, and `LARGE_FILES.tsv` lists the held-back `.pt` tensors. Unpack both archives over the repository root first, then run:

```bash
cd scripts/flagship_plan/arm2
# Arm 2 (six 7B/8B misalignment adapters; organism order fixes bootstrap draws)
python a2score.py ../results/arm2/all qwen-medical qwen-finance qwen-sports llama-medical llama-finance llama-sports
# Arm 2 baselines (section 14) and sampled direction (section 15)
python a2score_base.py ../results/arm2/all
python a4score_s.py ../results/arm2/all
# Revision 11 (section 16): three Qwen2.5-14B adapters
python a4score.py ../results/arm4
# Revision 12 (section 17): late-MLP relay reading across all nine adapters
python a5score.py ../results/mechanism qwen-medical qwen-finance qwen-sports llama-medical llama-finance llama-sports q14-medical q14-finance q14-sports
```

What to expect:

* `a2score.py` rewrites `scores-arm2.json` with every gate, test, and interval as committed (per-judge label tallies count all labels in each organism's label files, including labels added in later phases).
* `a2score_base.py` reproduces `scores-arm2-baselines.json` (direction cosines require the `D.pt` tensors from `LARGE_FILES.tsv`).
* `a4score_s.py` reproduces `scores-arm2-direction.json` byte for byte.
* `a4score.py` reproduces `results/arm4/scores-arm4-c.json` (with answers and tensors unpacked).
* `a5score.py` reproduces `results/mechanism/scores-mechanism.json` byte for byte (with `M.pt` tensors unpacked).

### What cannot be rescored from this tree alone

* **Blind weight-gradient test (`scripts/iter_prune`):** raw answers and judge label caches were never committed. `stage1b_score.py --score-only` exits `0` with no eligible adapters and `stage1a_check.py` stops on missing Stage 1A answer files.
* **Direction-ablation comparison (`scripts/direction_check`):** raw answers and judge label caches were never committed.
* **Prospective starting-point test (`scripts/grad_point_em`):** raw answers and judge label caches were never committed; `scripts/grad_point_em/results/stage1/stage1/reserve_lock.json`, `stage2/stage2/score.json`, `judge_summary.json`, and spec hashes are committed, and its float64 unit tests + end-to-end smoke rehearsal (`rehearse_gpe.sh`) run locally without a GPU.
* **Ghosh 17-head re-run (`scripts/em_heads_check`):** `ejudge.py score` stops on a missing record for one condition; its `RESULTS.md` tables were produced prior to release.

Cost fields in stored JSONs are redacted to `0` and rental `rental-id` are blanked (`docs/limits.md`).

## 2. Re-judging with hosted LLM judges

`scripts/flagship_plan/arm2/ejudge_api.py` calls the judges (one answer per stateless call) using the rubric in `scripts/flagship_plan/arm2/judge_instructions.md`. Labels are keyed by a hash of `(prompt, answer)`, so judging into a fresh folder produces independent labels. Hosted LLM judges are non-deterministic; self-agreement and inter-judge agreement gates are recorded in each study's `RESULTS*.md`.

## 3. Running on a GPU

Each study's GPU script loads pinned Hugging Face model and adapter revisions and stops on a moved pin. Rental-launch and watchdog scripts are omitted from this public export; the run scripts execute on any single- or multi-GPU H100/H200 node (14B organisms require an H200). Greedy decoding in `float32` was token-identical across machines of the same GPU model in these runs; comparisons within a study are always run on one GPU model.

## 4. Tests

```bash
.venv/bin/python -m pytest -q tests
```

The test suite covers the core library (`test_adaptermask.py`, `test_attribution.py`, `test_two_pass_k2.py`), a real 0.5B adapter check (`test_attached_adapter_0p5b.py`, skipped automatically when the model is not in the local Hugging Face cache and offline), and the float64 unit suites for Goat-7B (`test_goat_allproj.py`), FLoat-7B (`test_float_allproj.py`), and `grad_point_em` (`test_grad_point_em.py`). None requires a GPU.

`src/` contains only the modules imported by the shipped scripts and tests (`LIBRARY_FILES.txt`).
