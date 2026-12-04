# Prior work

Found by a desk search on 30 November 2026 (about ten papers read in part). It is not a comprehensive literature screen. Every arXiv page named here was fetched and checked on that date by an AI agent: titles, authors, and the claim each is cited for.

**The idea that activation patching finds routers, and weights are elsewhere, is not ours.**

* Sun et al., "Weight Patching: Toward Source-Level Mechanistic Localization in LLMs" (arXiv 2604.13694): moves module weights from a specialised model into its base and shows activation patching highlights routing bottlenecks while weight patching finds the carriers. Instruction-following tasks; no misalignment adapters.
* Gupta, Zhang and Jin, "Many Biases, One Circuit: Post-Training Tunes a Pretrained Cue-Routing Mechanism" (arXiv 2610.22937): copy the earlier checkpoint's query and output weights into heads found by activation patching and observe the behaviour stays close to its level; the heads exist before post-training.
* Ghosh, "Function vectors as a model diffing tool: 17 heads repair a bad fine-tune" (LessWrong, 6 August 2026; code `Itsme-aniketghosh/function-vectors`): pastes the clean model's outputs into 17 heads of a misaligned Qwen2.5-7B fine-tune and repairs it. The starting point of this work; re-run in `scripts/em_heads_check`.
* Prakash et al., "Fine-Tuning Enhances Existing Mechanisms" (arXiv 2402.14811): cross-model activation patching of an entity-tracking circuit on Goat-7B (Liu and Low's `tiedong/goat-lora-7b` arithmetic LoRA of Llama-7B); their conclusion places the change upstream. Goat-7B is tested on that entity-tracking task with our all-projection weight-gradient selector in `scripts/goat_allproj`.

**Repairing emergent misalignment.**

* Betley et al. (arXiv 2502.17424) and Turner et al. (arXiv 2506.11613): emergent misalignment and the `ModelOrganismsForEM` adapters used here.
* Soligo et al., "Convergent Linear Representations of Emergent Misalignment" (arXiv 2506.11618): a mean-difference activation direction whose ablation removes misalignment on their organisms; compared head-to-head with weight-gradient pruning in `scripts/direction_check`.
* Que et al., "See it, Say it, Sorted: Mechanistic Diagnosis and Parameter-Space Mitigation of Emergent Misalignment in LLMs" (arXiv 2609.34970): projects a gradient-chosen subspace out of a finished update, with norm-matched random controls and a capability check, on rank-1 adapters they train (all MLP blocks, or one `down_proj`). The nearest work to our repair results; their method is not run here.
* Zhang et al., "Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning" (AdaLoRA, arXiv 2303.10512): allocates LoRA rank during training by scoring SVD triples with a first-order gradient-times-parameter sensitivity of the same form used here.
* Schulz, Mack and Lin (LessWrong, 2 December 2026): ablates gradient-scored directions during training to suppress emergent misalignment.
* Zhong and Raghunathan, "Watch the Weights" (arXiv 2508.00161): top singular directions of a fine-tune's weight difference, used for monitoring.
* Nadaf, "Emergent Misalignment Recruits a Pre-existing Persona Subspace" (arXiv 2607.21356): three post-hoc weight edits leave the disposition in place.

**Methods.** Path patching (Goldowsky-Dill, MacLeod, Sato and Arora, arXiv 2304.05969), edge attribution patching (Syed, Rager and Conmy, arXiv 2310.10348), and EAP-IG (Hanna, Pezzelle and Belinkov, arXiv 2403.17806).

**What we did not find elsewhere:** a weight-space selector compared with an attribution/patching selector at a matched share of a fine-tune update, or weight-space localization compared head-to-head against activation-direction ablation on the same adapters with capability checks.
