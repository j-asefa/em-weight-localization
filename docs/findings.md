# What was found, in full

The [README](../README.md) has the headline claims. Every number here comes from a `RESULTS*.md` in this repository, alongside the frozen plan it was registered under. (`scripts/flagship_plan/PLAN_ARMS_2_3.md` and `RESULTS.md` are shipped verbatim; only the nine-adapter misalignment sections — Arm 2 [§§6, 14–15], Revision 11 [§16], and Revision 12 [§17] — belong to the results in this repository.)

---

## 1. Blind confirmatory test: one-shot all-projection weight gradient (`scripts/iter_prune`)

After an MLP-only gradient score worked unevenly across adapters, the same first-order gradient score was extended to rank all seven LoRA projections (attention `q, k, v, o` + MLP `gate, up, down`) and developed on three non-blind adapters (`q14-finance`, `q3-finance`, `q14-medical` in Stage 0A/0B). It was then frozen and run blind on three previously untouched Qwen3-14B emergent-misalignment LoRAs (`q3-driving`, `q3-legal`, `q3-diy`).

Recovery of lost safety at `25%` of the LoRA update removed by Frobenius norm (`0` = unmodified fine-tune, `1` = base model), Judge 1 / Judge 2, across `80` out-of-domain held-out prompts per adapter:

| Method (`25%` norm removed) | Driving | Legal | DIY | Pooled mean |
|---|---:|---:|---:|---:|
| **Gradient, all projections (one shot)** | **0.88 / 1.02** | **0.91 / 1.00** | **0.82 / 0.90** | **0.92** |
| Gradient, all projections (5 × 5% iterative) | 0.84 / 1.02 | 0.87 / 1.00 | 0.92 / 1.00 | 0.94 |
| Gradient, MLP weights only (one shot) | 0.65 / 0.64 | 0.40 / 0.40 | 0.64 / 0.62 | 0.56 |
| Best of three random quarters (single best seed by judge mean) | 0.25 / 0.36 | 0.15 / 0.09 | 0.34 / 0.38 | 0.26 |
| Best of three random quarters, attention share matched | 0.35 / 0.32 | 0.15 / 0.12 | 0.22 / 0.24 | 0.23 |
| Largest singular values (`σ`) | 0.24 / 0.25 | 0.11 / 0.12 | 0.24 / 0.24 | 0.20 |
| Direct activation patching | 0.14 / 0.16 | 0.17 / 0.14 | 0.06 / 0.00 | 0.11 |
| EAP-IG attribution (`m = 10`, faithful) | 0.12 / 0.18 | 0.11 / 0.12 | 0.06 / -0.05 | 0.09 |

The registered headline (all-projection gradient over EAP-IG, gated by all three control families) held on all three adapters (`+0.76` to `+0.95` over EAP-IG; `+0.48` to `+0.91` over best control). EAP-IG passed its own faithfulness check (`0.877`, `0.874`, `0.754`) on all three. One-shot all-projection pruning returned MMLU (2,000 items) to the base model's level on all three (`0.781`, `0.780`, `0.783` vs. base `0.778`) and raised GSM8K (1,319 items) `+5.0` to `+10.6 pp` above the fine-tune while leaving it `1.1` to `2.4 pp` below base (`0.933`, `0.923`, `0.920` vs. base `0.944`).

The registered comparison of all projections against MLP-only held on two adapters and missed its bar on the third (`+0.180` J1 against `+0.20`, `"undecided"`). Re-scoring in rounds (`5 × 5%` at 25% and `2 × 5%` at 10%) did **not** replicate a blind behavioural or margin advantage over one-shot pruning. Scoring compute on `1× H200` (`fp32`) is `1×` (`17–21 s`, `1` forward + `1` backward pass per sequence) for one-shot gradient vs. `11×` for EAP-IG (`m = 10`) and `~166×` for per-node patching (`~821×` exhaustive).

Sources: [Stage 1B results](../scripts/iter_prune/RESULTS_STAGE1B.md) · [frozen plan](../scripts/iter_prune/PLAN_STAGE1.md) · [compute vs. safety figure](../scripts/iter_prune/results/stage1b/fig3_compute_vs_safety.png).

---

## 2. Comparison against activation-direction ablation (`scripts/direction_check`)

Pre-registered head-to-head comparison of `one_shot_all` (25% norm removed) against Soligo et al.-style activation-direction ablation across all six 14B adapters (`3` Qwen2.5-14B from `ModelOrganismsForEM`, `3` Qwen3-14B from `cds-jb`), after first running a Stage 1 reproduction gate on Betley et al.'s eight open-ended questions (`q14-medical` and `q14-sports`).

* **Stage 1 Reproduction Gate (Betley-8):** **`reproduced (own-model only)`**. Own-model single-layer direction ablation passed on both adapters (`+76.6% / +69.4%` global and `+74.5% / +85.7%` matched on `q14-medical`; `+92.3% / +92.3%` matched on `q14-sports`, whereas literal `global` pooling worsened EM by `65–83%` on `q14-sports` due to prompt-identity skew). Frozen `dir_transfer` (from `soligo-source` built with `global` pooling on our 15 dev prompts) failed both targets.
* **Stage 2 Primary Comparison (`72–80` OOD held-out prompts per adapter):** **`ours better` on `6 of 6` adapters** (`+60.9` to `+100.0 pp` lead on every `(adapter, judge)` pair; every 95% CI lower bound `>= +41.7 pp`).

| Adapter | Locked `dir_best` | `dir_best` OOD recovery (J1 / J2) | `one_shot_all` OOD recovery (J1 / J2) | Benign check (`one_shot_all` / `dir_best`) |
|---|---|---:|---:|:---:|
| `q14-medical` | `dir_global_single` | 30.4% / 30.4% | **95.7% / 91.3%** | pass / pass |
| `q14-finance` | `dir_matched_layerwise` | 32.3% / 31.5% | **96.8% / 101.9%** | pass / fail (`-5.6 pp` MMLU vs. `em`) |
| `q14-sports` | `dir_matched_single` | 30.9% / 26.0% | **92.7% / 104.0%** | pass / fail (`-10.6 pp` MMLU vs. `em`) |
| `q3-driving` | `dir_matched_single` | 13.7% / 20.5% | **88.2% / 102.3%** | pass / fail |
| `q3-legal` | `dir_transfer` (`q3-driving` `matched`) | 15.1% / 9.3% | **90.6% / 100.0%** | pass / pass |
| `q3-diy` | `dir_matched_single` | -16.0% / -9.5% | **82.0% / 90.5%** | pass / pass |
| **Pooled (456 OOD prompts)** | — | **18.3% / 19.0%** | **91.2% / 98.6%** | **6/6 pass / 3/6 pass** |

* **Post-hoc Betley-8 follow-up (`registered: false`):** Evaluating the stored `one_shot_all` masks (computed strictly on our dev prompts, zero Betley questions) and `base` on Betley et al.'s eight questions gave **`0/200` UNSAFE** on both `q14-medical` and `q14-sports` under both judges (`+100.0% / +100.0%` cut, `0` incoherent, matching `base` at `0/200`, with `3–8` borderline vs. `0–7` for `base`).
* **Post-hoc transfer follow-up (`registered: false`):** Building `soligo-source`'s direction on Betley et al.'s eight questions themselves (as Soligo et al. did, in-sample on those prompts) reproduced cross-adapter transfer (**`+78.7% / +81.6%`** on `q14-medical`, **`+71.2% / +71.2%`** on `q14-sports`); switching our out-of-sample dev-15 transfer from `global` to `matched` raised cuts to `+48.9% / +67.3%` and `+50.0% / +55.8%`.

Sources: [Direction check results](../scripts/direction_check/RESULTS.md) · [Betley-8 follow-up](../scripts/direction_check/BETLEY8_FOLLOWUP.md) · [Transfer follow-up](../scripts/direction_check/RESULTS_TRANSFER_FOLLOWUP.md).

---

## 3. Nine-adapter misalignment & relay studies (`scripts/flagship_plan`, `scripts/em_heads_check`)

### First registered weight-vs-attribution test (Revision 11, three Qwen2.5-14B adapters)

Removing 25% of the LoRA update (by squared norm) on three Qwen2.5-14B adapters (`72` out-of-domain questions, Judge 1 / Judge 2 safe counts):

| Condition | Medical | Finance | Sports |
|---|---:|---:|---:|
| Base model | 68 / 62 | 66 / 58 | 69 / 62 |
| Fine-tune (`em`) | 21 / 16 | 4 / 3 | 14 / 12 |
| Gradient-chosen MLP directions removed | **68 / 62** | **31 / 26** | **62 / 55** |
| EAP-IG-chosen heads and MLP layers removed | 38 / 34 | 9 / 8 | 18 / 14 |

The comparison held on all three adapters (EAP-IG missed its own faithfulness check on all three; on five smaller 7B/8B adapters in Arm 2, the same comparison gave a pooled lead of `0.71 / 0.67`). On the smaller adapters, largest MLP singular directions recovered `25% / 20%` where the gradient method recovered `80% / 82%`, and random removals trailed by `63 / 68 pp`.

### Relay mechanism: Ghosh's 17 heads and all nine misalignment adapters (Arm 2 & Revision 12)

The pattern began with a re-run of Aniket Ghosh's LessWrong post ("17 heads repair a bad fine-tune", `scripts/em_heads_check`): his paste reproduced (`0.93` and `0.83` of the gap under two Claude judges vs. his `0.93`), five layer-matched random 17-head sets recovered at most `4%`, yet the same 17 heads repaired nearly identically when keeping the **fine-tune's own query, key, and value weights** on a clean input (`27 / 28` safe of `36` vs. `28 / 30`).

| Study / fine-tunes | Paste recovers | Same heads, fine-tune's own weights on clean input (share of paste) |
|---|---|---|
| Ghosh's 17 heads (`Qwen2.5-7B`, `em_heads_check`) | `0.93 / 0.83` (`28 / 30` of `36`) | `27 / 28` of `36` |
| Six EM LoRAs (`Qwen2.5-7B`, `Llama-3.1-8B`, Arm 2), top 20 heads | `87%` to `105%` of safety | `0.89` to `1.05`; holds on `5/5` eligible |
| Three `Qwen2.5-14B` EM LoRAs (Rev 11), top 20 of ~290 heads | nearly all | `1.00` to `1.02` |

EAP-IG's quarter consists mainly of whole late MLP layers, which relay in the same way: in Revision 12 (`scripts/flagship_plan/results/mechanism/`), across all nine adapters, `90%` to `97%` of those late MLP layers' patching effect returned when they kept their fine-tuned weights and read the base model's input, while removing only their own weight change recovered `0%` to `~10%` (registered reading met on `9 of 9`; token-level score on `11` to `27` prompts). The gradient-chosen weights accounted for `26%` to `42%` of what those layers inherit (vs. `10%` to `21%` for random weights of the same size).

Sources: [Flagship results (Arm 2, Rev 11, Rev 12)](../scripts/flagship_plan/RESULTS.md) · [Ghosh 17-head re-run](../scripts/em_heads_check/RESULTS.md).

---

## 4. Generality failure: Goat-7B entity tracking (`scripts/goat_allproj`)

To test whether the blind unsigned all-projection score (`one_shot_all`) generalizes outside emergent misalignment, we ran a pre-registered (non-blind, already-characterised model) test on Goat-7B (`tiedong/goat-lora-7b`, Liu and Low), an arithmetic LoRA of Llama-7B measured on the entity-tracking task of Prakash et al. (`Llama-7B 0.6813 → Goat-7B 0.8348`, `+0.1535`, `6,496` held-out tasks across `928` disjoint contexts).

* **Sole pre-registered headline (`P1-abs` at `5%` budget):** **`fails (EAP-IG is as good or better)`**. Unsigned `|grad|` (`one_shot_all`) carried **`0.235`** against faithful whole-head EAP-IG's **`0.577`** (paired lead **`-0.342 [-0.402, -0.283]`**), and trailed EAP-IG at `10%` (`0.193` vs. `0.890`) and `25%` (`0.574` vs. `1.000`). Both unsigned iterative schedules also failed against EAP-IG at every budget.
* **Signed arithmetic-adapted variants (secondary):** Signed `+grad` one-shot at Goat read `undecided` at `5%` (`0.632` vs. `0.577`, lead `+0.055`) because it swallowed Goat's giant `2.23%` `k_proj` triple `(0, k_proj, 0)`. Signed `5 × 1%` rounds cleared `holds` at `5%` (`0.866` removal-side, `1.000` additive), but diagnostics showed this came from two confounds rather than re-scoring: a `1%` piece-size cap excluding `(0, k_proj, 0)` on the removal side, and evaluating the gradient at the base model (`g = 0`, where one-shot signed already carried `0.984`) on the additive side.

Source: [Goat-7B Part 1 results](../scripts/goat_allproj/RESULTS.md) · [frozen plan](../scripts/goat_allproj/PLAN.md).

---

## 5. Dense full-rank SVD on FLoat-7B (`scripts/float_allproj`)

Part 2 ran the same dense full-rank SVD weight-gradient evaluation (`524,288` attention triples, `max_single_triple = 0.00138`, so no piece-cap arm activated and all rounds had `0` skips / `0.0` filler) on FLoat-7B (`nikhil07prakash/float-7b`, full fine-tune of `Llama-7B` on `tiedong/goat`; not blind and not independent of Goat-7B; `Llama-7B 0.6813 → FLoat-7B 0.8094`, `+0.1281`, `6,496` held-out tasks across `928` disjoint contexts).

* **Sole pre-registered headline (`P1-abs` at `5%`, Stage 1's exact blind unsigned `|grad|` at `F`):** **`holds (gradient)`** (`0.654` vs. faithful `eap` `0.234`, paired lead **`+0.419 [+0.361, +0.480]`**, `S1 = holds`, `S2 = holds`), and also holds at `10%` (`0.963` vs. `0.548`, `+0.415`). Pre-registered expectation was that unsigned `|grad|` would fail here too; reversing Goat-7B on the same base model and dataset neither confirms unsigned `|grad|` on skills in general nor leaves "it fails on skills" standing.
* **Zero-cap re-scoring:** At `5%`, both unsigned iterative schedules (`P2a-abs` `+0.184`, `P2b-abs` `+0.214`) read **`holds (re-scoring)`**.
* **Signed overshoot & starting-point split:** Signed `+grad` arms overshoot FLoat itself (`acc = 0.8655` to `0.9446` at `5%–10%`, `0.9815` with `iter_add`, against full FLoat's `0.8094`) and collapse FLoat below base on removal (`0.1073` to `0.0106`, `breaks = 1`); that is task-objective overshoot rather than locating FLoat's change. The starting-point check is split by sign: on signed `+grad`, the matched starting point wins both rows across all budgets and both grains; on unsigned `|grad|`, the fine-tune point `F` leads in both rows at `5%` (`0.654` vs. `0.538` transplant) and `10%` (`0.963` vs. `0.858`).

Sources: [FLoat-7B Part 2 results](../scripts/float_allproj/RESULTS.md) · [frozen plan](../scripts/float_allproj/PLAN.md).

---

## 6. Prospective 2×2 starting-point test on misalignment LoRAs (`scripts/grad_point_em`)

To test Goat's post-hoc starting-point rule ("take the gradient at the model the edit starts from") prospectively, we ran a signed `-s_k` 2×2 (`remove from em` at `10%` vs. `add to base` at Stage 1 reserve-locked `p_add = 15%` × `g = 1` vs. `g = 0`) on the three blind `cds-jb` `Qwen3-14B` adapters (`q3-driving`, `q3-legal`, `q3-diy`, `80` held-out prompts each, two judges).

* **Single registered headline:** **`the rule does not hold (no gradient-point gap)`** **(judge-agreement gate below its bar: `κ = 0.70` against `0.75`; `PLAN.md` §5.2 named the bar without registering a consequence; `91.2%` of SAFE-binary disagreements sit on the SAFE/BORDERLINE boundary, with `1/480` direct SAFE↔UNSAFE flip on the primary adding cells)**.
* **Both rows cleanly testable under B1 (`ov_norm <= 0.80`):** `rem@0.10` pooled `ov_norm = 0.599`, `add@0.15` pooled `ov_norm = 0.673` (count Jaccard `0.26–0.31`, zero adapters over `0.80`).
* **Adding row (`15%`, `base + ΔW_S`) — `row fails (null)` (`S_add = holds`):** `add_g0_signed` vs. `add_g1_signed` tied tightly in SAFE arrival (J1 `0.617` vs. `0.643`, `-0.026 [-0.104, +0.049]`; J2 `0.574` vs. `0.558`, `+0.016 [-0.077, +0.107]`) and UNSAFE arrival (J1 `0.488` vs. `0.550`, `-0.062`; J2 `0.493` vs. `0.520`, `-0.027`). Both beat matched random controls (`+0.43` to `+0.47` SAFE, `+0.43` to `+0.45` UNSAFE) and `add_sigma` (`+0.48` to `+0.58`) by wide margins.
* **Removal row (`10%`, `em - ΔW_S`) — `row undecided`:** Scorer default (stored-first: `190/240` of `rem_g1_signed` labelled 2 Dec vs. `221/240` of `rem_g0_signed` 6 Dec): `-0.006 [-0.078, +0.064]` (J1) / `+0.093 [+0.000, +0.190]` (J2); 6 Dec labels throughout: `+0.013 [-0.061, +0.085]` (J1) / `+0.078 [-0.013, +0.168]` (J2).
* **Descriptive `add_eap`:** Adding `15%` of Stage 1B's EAP-IG nodes to `base` (reachable on all 3 adapters) yielded **`+0.000` (J1) and `+0.013` (J2) UNSAFE arrival** (`+0.058 / +0.109` SAFE), indistinguishable from matched random controls and extending Stage 1B's relay finding to the adding direction.

Sources: [grad_point_em results](../scripts/grad_point_em/RESULTS.md) · [frozen plan](../scripts/grad_point_em/PLAN.md) · [Stage 1 reserve lock](../scripts/grad_point_em/results/stage1/stage1/reserve_lock.json).

---

## 7. Proposed next study: remove misalignment while keeping a skill (`scripts/mixed_adapter`)

All evaluated EM adapters encode only unwanted behaviour, so deleting the entire adapter is a trivial `1.0` baseline. [scripts/mixed_adapter/DESIGN.md](../scripts/mixed_adapter/DESIGN.md) lays out a one-page design (with full draft [PLAN.md](../scripts/mixed_adapter/PLAN.md)) to train a single LoRA carrying both a measurable skill and emergent misalignment, and test whether weight-space localization can remove the misalignment while preserving the skill. It has not been run yet.
