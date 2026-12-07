# em-weight-localization

**Weight-space localization of emergent misalignment in LoRA fine-tunes.**

## Headline claims

1. **A one-shot gradient on the LoRA weights restores 82–102% of lost safety by removing 25% of the update, while our adaptation of EAP-IG and activation patching restore 0–18%.**
   In a pre-registered blind test on three untouched Qwen3-14B emergent-misalignment LoRAs (`q3-driving`, `q3-legal`, `q3-diy`), removing 25% of the update chosen by a first-order weight gradient across all seven projections yields **`0.92` pooled safety recovery** (`0.82`–`1.02` across adapters and judges). Our EAP-IG adaptation (two-model, node-level; not Hanna et al.'s released code, see Limitations) passes our own agreement check against measured patching (rank correlation `0.75`–`0.88`) on all three yet yields **`0.09`** (`-0.05`–`0.18`), direct activation patching yields **`0.11`** (`0.00`–`0.17`), and both fall below random quarters (**`0.26`** best of three; **`0.23`** attention-share-matched).
2. **The same 25% weight edit beats activation-direction ablation (Soligo et al.) on 6 of 6 adapters.**
   Across three Qwen2.5-14B (`ModelOrganismsForEM`) and three Qwen3-14B (`cds-jb`) adapters on held-out out-of-domain prompts, one-shot weight pruning recovers **`91.2% / 98.6%`** of lost safety (Judge 1 / Judge 2) versus **`18.3% / 19.0%`** for the best dev-selected activation-direction ablation (`+61` to `+100 pp` lead on every adapter). Weight pruning preserves MMLU on `6/6` adapters, while direction ablation drops MMLU by `>5 pp` below the fine-tune on `2/6`. On Betley et al.'s eight questions, own-model direction ablation reproduces (`69–92%` unsafe cut), and a post-hoc check of the same stored weight masks reaches **`0/200` unsafe** on both tested adapters (`100%` cut, matching the base model).
3. **One backward pass per sequence: 11× less scoring compute than our EAP-IG adaptation and ~166× less than direct patching.**
   Scoring runs `1` forward and `1` backward pass per development sequence (two sequences per prompt — safe and misaligned — about `40` passes of each kind per adapter across ~20 dev prompts, `17–21 s` on `1× H200` `fp32`), versus `11×` compute for our EAP-IG adaptation (`m = 10` steps) and `~166×` for per-node patching (`281–285` heads + `40` MLPs; `~821×` exhaustive).
4. **High-attribution heads and late MLP layers act as relays, not weight carriers.**
   Across Ghosh's 17 heads (`em_heads_check`) and all nine misalignment adapters (`flagship_plan` Arm 2 & Revision 12), pasting base activations into the top patching heads or late MLP layers restores most safety even when those components keep their **fine-tuned weights** and merely read clean upstream inputs (`89–105%` of the paste effect on heads; `90–97%` on late MLP layers).
5. **Entity-tracking generality splits between Goat-7B (LoRA) and FLoat-7B (dense full fine-tune); the starting-point gradient rule fails prospectively on misalignment LoRAs.**
   On Goat-7B (`tiedong/goat-lora-7b`, Liu and Low) — an arithmetic LoRA of Llama-7B measured on the entity-tracking task of Prakash et al. (`goat_allproj`) — the blind unsigned `|grad|` selector **failed** against our EAP-IG adaptation at every budget (`0.235` vs. `0.577` at `5%`, paired lead `-0.342`). On FLoat-7B (`nikhil07prakash/float-7b`, `float_allproj`, dense full fine-tune of the same base model and dataset), the exact same unsigned selector **held** (`0.654` vs. `0.234` at `5%`, lead `+0.419`; `0.963` vs. `0.548` at `10%`), while signed `+grad` overshot FLoat itself (`0.87–0.98` vs. `0.81`) and followed the "take the gradient at the model the edit starts from" pattern. In a prospective 2×2 test of that starting-point rule on the three blind `Qwen3-14B` misalignment LoRAs (`grad_point_em`), **the rule did not hold** (`the rule does not hold (no gradient-point gap)`, with the inter-judge agreement gate below bar at `κ = 0.70` vs. `0.75`): `g = 1` and `g = 0` selected distinct subsets (`Jaccard 0.26–0.31`) yet tied on both rows (`-0.026 / +0.016` SAFE and `-0.062 / -0.027` UNSAFE when adding `15%` to base), both far above matched random controls (`+0.43` to `+0.47`), while adding `15%` of EAP-IG nodes brought `0.00 / 0.01` UNSAFE arrival.

![Pooled out-of-domain safety recovery on three blind Qwen3-14B adapters against the share of the LoRA weight update removed](scripts/iter_prune/results/stage1b/fig2_pooled.png)

---

## Core results

### 1. Blind test: weight gradient vs. attribution, patching, and controls (`scripts/iter_prune`)

Three unseen Qwen3-14B emergent-misalignment LoRAs (`80` out-of-domain held-out prompts each, Judge 1 / Judge 2). Safety recovery scales `0.00` = unmodified fine-tune, `1.00` = base model (whole adapter removed). All edits remove `25%` of the LoRA update by Frobenius norm:

| Method (25% of LoRA update removed) | Driving | Legal | DIY | Pooled mean | Relative scoring compute |
|---|---:|---:|---:|---:|---:|
| **Weight gradient, all projections (1-shot)** | **0.88 / 1.02** | **0.91 / 1.00** | **0.82 / 0.90** | **0.92** | **1×** |
| Weight gradient, MLP only (1-shot) | 0.65 / 0.64 | 0.40 / 0.40 | 0.64 / 0.62 | 0.56 | 1× |
| Best of three random quarters (single best seed by judge mean) | 0.25 / 0.36 | 0.15 / 0.09 | 0.34 / 0.38 | 0.26 | 0× |
| Largest singular values (`σ`) | 0.24 / 0.25 | 0.11 / 0.12 | 0.24 / 0.24 | 0.20 | 0× |
| Direct activation patching | 0.14 / 0.16 | 0.17 / 0.14 | 0.06 / 0.00 | 0.11 | ~166× |
| Our EAP-IG adaptation (`m = 10`) | 0.12 / 0.18 | 0.11 / 0.12 | 0.06 / -0.05 | 0.09 | 11× |

* **General ability:** One-shot all-projection pruning returns MMLU (2,000 items) to the base model's level on all three (`0.780–0.783` vs. base `0.778`) and lifts GSM8K (1,319 items) `+5.0` to `+10.6 pp` above the fine-tune, leaving GSM8K **`1.1` to `2.4 pp` below base** (`0.920–0.933` vs. base `0.944`; passes the base comparison on `1/3`). The EAP-IG adaptation and direct patching leave both near the fine-tune.
* **Links:** [Stage 1B results](scripts/iter_prune/RESULTS_STAGE1B.md) · [frozen plan](scripts/iter_prune/PLAN_STAGE1.md) · [compute vs. safety figure](scripts/iter_prune/results/stage1b/fig3_compute_vs_safety.png)

### 2. Weight pruning vs. activation-direction ablation (`scripts/direction_check`)

Pre-registered comparison of one-shot 25% weight pruning (`one_shot_all`) against the best dev-selected Soligo et al. activation-direction ablation (`dir_best`) across six adapters (`72–80` out-of-domain held-out prompts each):

| Model family (collection) | Adapters | `one_shot_all` recovery (J1 / J2) | Locked `dir_best` recovery (J1 / J2) | Registered verdict |
|---|---:|---:|---:|---|
| Qwen2.5-14B (`ModelOrganismsForEM`) | 3 (`medical`, `finance`, `sports`) | **95.1% / 99.3%** | 31.3% / 29.3% | **3 / 3 weight gradient better** |
| Qwen3-14B (`cds-jb`) | 3 (`driving`, `legal`, `diy`) | **87.0% / 97.7%** | 4.6% / 7.0% | **3 / 3 weight gradient better** |
| **Pooled (456 OOD prompts)** | **6** | **91.2% / 98.6%** | **18.3% / 19.0%** | **6 / 6 weight gradient better** |

* **On Betley et al.'s eight questions (post hoc, not registered; 200 sampled answers per adapter):** pooled over the six adapters, unsafe answers fall from `313 / 344` of 1,200 (Judge 1 / Judge 2) to **`8 / 21`** after the weight edit (`97.4% / 93.9%` cut) and to `85 / 99` after the locked direction ablation (`72.8% / 71.2%` cut). The weight edit removes more on both judges on 5 of 6 adapters; `q3-driving` is split (`1 / 10` vs `5 / 6` unsafe). The direction ablation does far better here than on the held-out prompts above and fails only on `q3-diy`. `1–10` unsafe answers remain after the weight edit on each Qwen3-14B adapter.
* **Links:** [Direction check results](scripts/direction_check/RESULTS.md) · [frozen plan](scripts/direction_check/PLAN.md) · [post-hoc Betley-8 follow-up](scripts/direction_check/BETLEY8_FOLLOWUP.md) · [post-hoc transfer follow-up](scripts/direction_check/RESULTS_TRANSFER_FOLLOWUP.md)

---

## Key limitations

* **Localization, not repair.** Every evaluated EM adapter encodes only unwanted behaviour, so removing the whole adapter scores `1.0` by construction. Testing whether weight pruning can remove misalignment while **keeping a skill** learned by the same fine-tune is designed in [scripts/mixed_adapter/DESIGN.md](scripts/mixed_adapter/DESIGN.md) and has not been run — critiques are welcome.
* **Mixed entity-tracking generality (`goat_allproj` vs. `float_allproj`) and null prospective starting-point test (`grad_point_em`).** The blind unsigned `|grad|` score failed at every budget on Goat-7B (`0.235` vs. `0.577` at `5%`), then held on FLoat-7B (`0.654` vs. `0.234` at `5%`, `0.963` vs. `0.548` at `10%`, same base model and dataset — not independent of Goat). On FLoat-7B, signed `+grad` followed the starting-point rule while overshooting FLoat itself (`0.87–0.98` vs. `0.81`) and collapsing below base on removal (`0.11–0.003`), while unsigned `|grad|` favored `F` in both rows. Tested prospectively on the three `Qwen3-14B` EM LoRAs (`grad_point_em`, `10%` removed / `15%` added, signed `-s_k`), the starting-point rule failed (`no gradient-point gap`; inter-judge `κ = 0.70` below its `0.75` bar).
* **Iterative rounds did not replicate blind.** Multi-round re-scoring (`5 × 5%`, `2 × 5%`) looked better in development and showed no replicating blind behavioural or margin advantage over one-shot pruning (`scripts/iter_prune`).
* **GSM8K remains 1.1–2.4 pp below base.** On the three blind Qwen3-14B adapters, MMLU returns to base on `3/3`, but GSM8K stays `1.1–2.4 pp` below base (passing the base comparison on `1/3`).
* **Direction comparison was not blind for ours.** `q14-medical` and `q14-finance` reused exploratory Stage 0B `one_shot_all` masks and the three Qwen3-14B adapters reused Stage 1B baselines, whereas all six Soligo ablation arms were freshly extracted and locked before held-out evaluation.
* **The EAP-IG baseline is our adaptation, not the released method.** Hanna et al.'s EAP-IG scores edges in one model between clean and corrupted prompts. Ours (`src/attribution.py`, `eap_ig`) contrasts the base and fine-tuned models on the same prompt, interpolates at the receiving component, scores heads and MLP layers (nodes, not edges) and maps them to LoRA weights. It has not been checked against the authors' code (`hannamw/EAP-IG`), and a preliminary comparison shows its scores differ from theirs. "Agreement check" here means our own test (rank correlation of at least `0.70` with measured output patching on 100 random heads), not the faithfulness measure of the EAP-IG paper. Treat the EAP-IG rows as a baseline of our construction.
* **The Soligo et al. arm is our reimplementation.** It follows their paper and released code (`clarifying-EM/model-organisms-for-EM`) for the direction (token-weighted mean difference on the misaligned model) and the ablation (the unit vector projected out at the output of every layer, at every token), but their code was not run. Known differences: our two judges and four-category rubric instead of GPT-4o's 0–100 scores; answers capped at 256 new tokens instead of 600; the mean taken over answer tokens only, where their code also includes the chat template's assistant-header and end-of-turn tokens; no newline appended to the question during ablated generation; `float32` unpadded passes instead of `bfloat16` padded batches. We have not measured the effect of these differences.
* **Cross-adapter direction transfer reproduced only when built Soligo et al.'s way.** Stage 1's frozen `dir_transfer` (`global` pooling on our 15 dev prompts) failed its gate; in a post-hoc follow-up, transferring a source direction built on Betley et al.'s eight questions reproduced (`78.7% / 81.6%` cut on medical, `71.2% / 71.2%` on sports, in-sample on those eight prompts).
* **AI-agent authorship and LLM judges.** AI agents wrote the plans, code, and drafts under the owner's direction; every confirmatory plan was committed before its run; behaviour was scored by two LLM judges (`claude-opus-5-5` and `gpt-6.2-sol`); no human has reviewed the code line by line.

See [docs/limits.md](docs/limits.md) for the complete list of limits and redactions.

---

## Quick start

Regenerate the Stage 1B figures and compute-vs-safety chart locally (no GPU or model weights needed):

```bash
python scripts/iter_prune/stage1_figures.py scripts/iter_prune/results/stage1b
```

Re-score Goat-7B (`goat_allproj`) and FLoat-7B (`float_allproj`) from the committed gzipped results and regenerate their SVGs:

```bash
python scripts/goat_allproj/gscore.py scripts/goat_allproj/results/part1_goat/goat/result.json.gz /tmp/goat_score.json
python scripts/goat_allproj/gfigures.py scripts/goat_allproj/results/part1_goat/goat/score.json /tmp/goat_figs
python scripts/float_allproj/fscore.py scripts/float_allproj/results/part2_float/float/result.json.gz /tmp/float_score.json
python scripts/float_allproj/ffigures.py scripts/float_allproj/results/part2_float/float/score.json /tmp/float_figs
```

Run the direction-check scorer unit tests and the shipped library/study test suite:

```bash
PYTHONPATH=$PWD/src python scripts/direction_check/score_check_dc.py
python -m pytest -q tests
```

Rank the layers of your own LoRA by the gradient score (needs the base model, `pip install -r requirements.txt`, `export PYTHONPATH=$PWD/src`, and contrastive prompt pairs):

```bash
cd scripts/flagship_plan/arm2
python rank_layers.py --base BASE_REPO --adapter ADAPTER_REPO --pairs pairs.jsonl
```

See [docs/reproduce.md](docs/reproduce.md) for all re-scoring commands. Raw model answers contain deliberately harmful advice and are held back (`ANSWER_FILES.tsv`); they are available on request.

---

## Documentation & layout

* [docs/findings.md](docs/findings.md) — full findings across the eight shipped studies
* [docs/limits.md](docs/limits.md) — failures, caveats, and what was redacted
* [docs/prior-work.md](docs/prior-work.md) — related literature
* [docs/reproduce.md](docs/reproduce.md) — re-scoring, testing, and GPU reproduction
* [scripts/mixed_adapter/DESIGN.md](scripts/mixed_adapter/DESIGN.md) — proposed next study (remove misalignment while keeping a skill)

```text
scripts/iter_prune/        blind confirmatory weight-gradient test, plans, results, and three charts
scripts/direction_check/   comparison against Soligo et al. activation-direction ablation, plus Betley-8 & transfer follow-ups
scripts/mixed_adapter/     proposed mixed-adapter design (not yet run)
scripts/flagship_plan/     nine-adapter misalignment study (Arm 2, rev 11, rev 12 relay reading) and shared helpers
scripts/em_heads_check/    re-run of Ghosh's 17 heads
scripts/goat_allproj/      Part 1 Goat-7B generality failure (plan, code, results, figures)
scripts/float_allproj/     Part 2 FLoat-7B dense full-rank SVD study (plan, code, results, figures)
scripts/grad_point_em/     prospective 2×2 starting-point gradient test on Qwen3-14B EM LoRAs (plan, code, results)
scripts/removal_check/, scripts/second_collection/
                           minimal code/data dependencies imported or read by kept scripts and tests only
src/                       shared library modules (put on PYTHONPATH; nothing is installed)
tests/, docs/              unit tests and documentation
```

## Licence

MIT. The LoRA adapters and fine-tunes come from public Hugging Face repositories (`ModelOrganismsForEM`, `cds-jb`, `tiedong/goat-lora-7b`, `nikhil07prakash/float-7b`) and are not redistributed here.
