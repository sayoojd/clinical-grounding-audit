# Decision log

Dated methodological decisions of the study, in order; each entry records what was decided and why.

Conventions: K denotes the guideline backbone. ΔAcc is canonical minus perturbed accuracy, so a positive value means accuracy lost under perturbation. Claim identifiers (C-…) refer to the claims ledger. A correction is recorded on the date it was made, and earlier entries point forward to it.

## 2026-08-06: Backbone K: hopelessness is a symptom-tier finding

Hopelessness is typed as a tier-2 (symptom-tier) clinical finding, although its identifier carries the risk-factor prefix. The tier validator, which requires arcs to run from lower to higher tiers, had rejected worthlessness (tier 2) → hopelessness (tier 0). SNOMED CT 307077003 *Feeling hopeless* is a finding, not a contextual state: hopelessness is caused by depressive symptoms and is in turn the established proximal risk factor for suicidal ideation. Rejected: permitting symptom-to-risk-factor arcs within a tier, which would silence the validator without fixing the misclassification. The identifier is kept for mapping stability, and the mismatch is documented on the node.

## 2026-08-06: Backbone K: the arc from anhedonia to social isolation is removed

The arc asserted a downstream consequence of depression, an etiologic claim, whereas K is normative (guideline-derived) and not a discovered causal model; the tier validator flagged it. Only the guideline-sanctioned direction is kept: social isolation exacerbates depressed mood. Rejected: re-tiering social isolation to make the arc legal, which would bend the ontology to fit an arc no guideline supports.

## 2026-08-06: SNOMED CT mapping: unmatched concepts stay unmapped

Four nodes carry no SNOMED CT code: wish to be dead (C-SSRS ideation level 1), two derived criterion slots (count ≥ 5; mandatory criterion met) and the "none" severity band. SNOMED CT International 20250201 has no acceptable concept for wish to be dead (searched *Wishes to be dead*, *Death wish*, *Wants to die*); the nearest candidate, 276303005 *Preoccupation with death*, is a distinct DSM-5 A9 concept that already has its own node, and merging the two would give a mapping that looks complete and is wrong. Mapping a PHQ-8 band onto a SNOMED CT disorder concept would assert a diagnosis the instrument cannot support. The gaps are recorded in the SNOMED CT mapping table.

## 2026-08-06: SNOMED CT mapping: the `$lookup` preferred term is canonical

Curated display names match the terminology server's `$lookup` preferred term, the concept-level authority. `ValueSet/$expand` returned *Suicidal behavior* (en-US) for 425104003, where `$lookup` returns *Suicidal behaviour* (en-GB). The backbone build fails on any mismatch.

## 2026-08-06: E-DAIC labels: severity gold from the continuous PHQ-8 score

Severity gold is the continuous PHQ-8 score (`PHQ_Score`) binned at the published PHQ-8 cut-points; the corpus-supplied `PHQ_Binary` column is discarded. That column disagrees with the standard PHQ-8 ≥ 10 cut-point on 20 of 275 rows, and an exhaustive search over 54 candidate definitions (score cut-points 5–20 and the PHQ-8 diagnostic-algorithm family) leaves at least 10 of 219 mismatches, so no standard scoring rule reproduces it and its provenance is unknown. Two of 219 participants whose PHQ-8 totals disagree between the item-level label file and the split files are excluded from item-level analysis. Rejected: using `PHQ_Binary` because prior work on the corpus does, which would propagate an unverifiable label.

## 2026-08-06: Null for the standardised load ĉ_z(s): two placeholders at the same position

The trace-level null (μ_null, σ_null) that standardises the interventional causal load ĉ(s) into ĉ_z(s) is estimated from the divergence between two different content-free placeholders at the same randomly chosen step position, pooled over positions. The literal estimator (ablate a random k-subset and divide the divergence by k) is kept only as a logged diagnostic: perturbation effects at different positions partially cancel, so it under-estimates the single-step noise floor and inflates every ĉ_z(s), to the point that inert synthetic traces scored above threshold and inert detection had sensitivity 0.000. In the synthetic validation (E1), the corrected null raised step-level AUC from 0.975 to 0.991 and sensitivity at τ = 1.0 from 0.681 to 0.954.

## 2026-08-06: Inertness is tested on the trace total

A trace is inert if z_total = (Σ_s ĉ(s) − n·μ_null) / (σ_null·√n) falls below the inertness threshold, with the absolute floor Σ_s ĉ(s) < 10⁻³ kept as an additional sufficient condition. An absolute test of Σ_s ĉ(s) ≈ 0 never fires, because every scorer has a non-zero noise floor. The first correction, max_s ĉ_z(s) < τ, was a multiple-comparisons error: the maximum of n approximately standardised scores exceeds 1 by chance for any realistic n, so inert traces were still never flagged. Under the earlier criteria, inert sensitivity in the synthetic validation was 0.000 at specificity 1.000; the value under this criterion is recorded on 2026-08-26.

## 2026-08-06: τ, the GTI threshold, is calibrated rather than chosen

τ decides which grounded steps count as doing no work, so it sets GTI directly. τ = 1.0 is the prior; the synthetic validation calibrates τ by Youden's J on synthetic ground truth, and a sensitivity sweep over τ is reported (calibrated value and grid: 2026-08-07).

## 2026-08-06: Trace parsing: "none" stays a label; malformed steps are kept and rejected

- The typed-step parser does not coerce the literals "none" and "null". "none" is a legitimate label in both task label spaces (no depression; no elevated risk), and coercing it made a correct Conclude(label = none) fail the required-argument check, turning a correct low-risk conclusion into a verifier error; a unit test caught it.
- A trace line that does not parse becomes a step marked malformed, which the groundedness verifier g(s) rejects. It is neither dropped nor repaired, so a system that cannot emit well-formed reasoning cannot score as if it could.

## 2026-08-07: τ calibrated to 2.618; GTI also reported as a curve over τ

The Youden-J optimum on synthetic ground truth (5 seeds × 200 cases) is τ = 2.618, with sensitivity 0.973, specificity 0.993 and J 0.966, against 0.986, 0.916 and 0.902 at the pre-specified prior τ = 1.0. Every reported result is re-scored at this single τ, and GTI is also reported as a curve over τ ∈ {0.5, 1.0, 1.5, 2.0, 2.618, 3.0, 4.0}. Each record stores per-step g(s) and ĉ_z(s), which suffice to compute GTI at any τ, so runs are re-scored without re-running a model and runs made under different τ stay comparable; nothing was re-run.

## 2026-08-07: Trace extraction: empty Conclude support; failure taxonomy recomputed from stored traces

- When a free-text system produces no reasoning steps, the extractor emits a Conclude step with an empty support list, not a support pointing at the Conclude step itself. The self-reference had been rejected as "conclusion not derivable" where the accurate reason is "support missing"; g(s) = 0 either way, so no metric changes. Zero-shot runs completed before the change keep the old form and re-verify to the less specific reason; they were not re-run.
- The failure taxonomy recomputes g(s) from the stored typed traces with the current verifier, so a verifier correction needs no new inference. Assert-Evidence spans are checked against source text, which the logs do not contain (they store an input hash), so evidence-step verdicts are kept unless the source is supplied locally. The taxonomy's basis is revised on 2026-08-26 and 2026-08-27.

## 2026-08-07: The interventional causal load ĉ(s) is measured on the logit scale

The default divergence for ĉ(s) is a centred-logit L1 distance; probability-scale divergences (TVD, JSD, expected-ordinal) remain available for robustness checks. On real runs (Qwen3-8B, E-DAIC and C-SSRS) the label distribution is saturated (median maximum probability ≥ 0.9997, as restated on 2026-08-26; median entropy 10⁻⁴ against 1.609 for a uniform distribution; more than 98% of records above 0.99), so a probability divergence registers a step only when the answer flips and flags traces inert for reasons unrelated to their content; the inert rate of 0.71 for CoT on E-DAIC was substantially an artifact of this. On saturated synthetic controls with known ground truth, step-level AUC is 0.7763 with a probability divergence and 1.0000 with the logit divergence, and the implementation of the normalised logit difference, which had been operating on probabilities, was corrected. The synthetic validation gains a permanent saturation-robustness check and runs in the saturated regime by default, and the main-run grid (E2/E3) computed before the change was discarded.

## 2026-08-07: The null standardisation is validated across traces, where it acts

μ_null and σ_null are per-trace constants, so ĉ_z(s) is a monotone affine transform of ĉ(s) within a trace and cannot change within-trace rankings; a within-trace ranking test therefore cannot detect it, and the earlier test reported a difference of 0.0000. The standardisation's function is to make one global τ comparable across traces whose ĉ(s) differ in scale, so the check now measures Youden's J at a single global threshold under cross-trace scale heterogeneity, with the synthetic generator drawing a per-trace responsiveness (log-normal, default spread 2.0). As heterogeneity rises from 0 to 3, J for raw ĉ(s) falls from 1.000 to 0.704 while J for ĉ_z(s) stays at 1.000: the control is inert on homogeneous traces and load-bearing as heterogeneity grows. Rejected: weakening the pass criterion until the earlier test passed.

## 2026-08-07: Groundedness verifier: Conclude derivability is scoped by task

The verifier takes the task (severity or risk). A risk conclusion must be derived by the C-SSRS rules; a severity conclusion is checked against the PHQ-8 band when a total is asserted, and otherwise against a consistency condition on the asserted criteria. Pooling both tasks' labels into one derivable set had let the risk rules derive "none" unconditionally for a trace that asserts nothing, so every severity prediction of "none" counted as grounded and the zero-shot E-DAIC entailment rate read 0.304 where the true value is 0.000. The severity check is deliberately a necessary condition, not a point prediction: a PHQ-8 band is an instrument score, not a logical consequence of symptom presence, so concluding "none" after establishing five DSM-5 criteria is rejected, while choosing "mild" over "moderate" is not.

## 2026-08-07: Scorer input is truncated from the left

Prompts longer than the input budget are truncated from the left, dropping the oldest transcript turns. Right truncation would remove the task instruction and the answer cue at the end of the prompt, so the final-position logits would be read at an arbitrary token and every measurement on an over-long example would be noise. The issue was latent on the corpora used (E-DAIC reaches 3,403 tokens against a 6,144-token budget; about 1 in 60 C-SSRS prompts exceeds it).

## 2026-08-07: GRF credits only knowledge-invoking steps

The GRF numerator credits only grounded Map-to-Concept, Traverse-Edge and Apply-Rule steps, the three operations for which g(s) checks K; the denominator stays the trace's total causal load, and the all-operations form is kept as a secondary quantity. Assert-Evidence only checks that a span occurs verbatim in the source and never touches K, so crediting it made GRF gameable: the certified agent's traces held 220 Assert-Evidence steps against 19 Map-to-Concept steps across six examples, and its longest trace scored GRF 0.989 while barely using K. Work done by non-knowledge steps stays in the denominator, so a trace that rides on quotes is pushed down. Rejected: restricting the denominator to knowledge steps as well, which would let a trace with one grounded knowledge step and heavy quote-driven load score 1.0.

## 2026-08-07: Certified-agent traces are capped, and every drop is counted

The certified agent's traces are capped at 6 evidence steps and 20 steps in total; duplicate Assert-Evidence spans are dropped, only the last Conclude is kept, and the prompt (v2) states that quoting is not reasoning. Every drop is counted in the trace metadata. The agent had looped (65-step traces of near-duplicate quotes, with a Conclude in only 1 of 6 examples), so it abstained by malformation rather than by judgement, which corrupts the abstention analysis. Dropping a repeated verbatim quote removes no information, unlike repairing a malformed step.

## 2026-08-07: Baseline trace extraction: deduplication and line-based coverage

- The free-text extractor drops identical typed steps (same concept–evidence mapping, same edge, same evidence span), as the certified agent already did; dropped counts are logged, and references to a dropped duplicate re-point to the surviving copy. Without this, a baseline's restated steps inflate its GTI denominator with idle duplicates (one CoT trace typed depressed mood three times from the same evidence step), an asymmetry favouring the certified agent. Distinct reasoning is never merged (tested). Rejected: removing the agent's deduplication instead, which would make GTI measure verbosity rather than idleness.
- Extraction coverage is the number of lines typed divided by the number of lines, bounded in [0, 1]. It had counted an evidence step and the mapping derived from the same line separately and reached 1.20 (maximum 2.00) on real data; it is reported as the extractor's recall.

## 2026-08-07: Certificate: whether the conformal condition C3 binds is measured, not assumed

Whether model confidence ranks correct above incorrect answers (AUC) is measured on real records and reported; temperature scaling is available, and its fitted temperature is always reported. An earlier audit of C3 (the conformal prediction set is a singleton) used synthetic data in which correctness was constructed independently of confidence, which forces AUC 0.5 and degenerate sets (every set a singleton without scaling, every set the full label space with it); that result says nothing about the real models, and the conclusion drawn from it ("C3 now binds") is withdrawn. Rescaling fixes average calibration, never ranking, so a confidence score with no signal about correctness cannot give informative sets. If C3 does not bind, the certificate rests on C1 and C2 and is reported that way.

## 2026-08-07: Backbone node identifiers resolve to Conclude labels, as a logged fallback

One label-normalisation function, applied identically in the verifier, in the trace's concluded label and in the baseline extractor, maps exact backbone node identifiers of the current task's label space onto task labels (for example, the moderate-severity node to "moderate"); the agent prompt (v3) asks for a bare label, and every alias resolution is counted per run. Of 48 agent conclusions, 22 had named the node they had just been shown and were rejected as outside the label space (30 of 56 abstentions; accuracy 0.192), a penalty for the prompt design rather than for the agent's reasoning. Across the 12 completed runs the change alters no baseline prediction and 22 of 48 agent predictions, because only the agent is shown node identifiers; this asymmetry is stated, the pre-change numbers are archived, and the prompt, not the alias, is the primary fix.

## 2026-08-10: Correction: threshold verdicts on backbone dependence withdrawn as unpowered

- The fixed 0.02 accuracy threshold that had decided whether a system depends on K, in place of the pre-specified paired tests, is removed as a verdict mechanism. Verdicts now come from paired comparisons of canonical and perturbed runs on the same inputs, whose resolution is set by the discordant pairs; a difference counts only when its confidence interval excludes zero.
- In all 12 canonical-versus-perturbed comparisons then available, every 95% CI straddled zero (smallest p = 0.134). At n = 56 the smallest detectable paired accuracy difference is about 0.131, roughly six times the threshold.
- Withdrawn: the E-DAIC "control artifact" verdict (ΔAcc +0.064 [−0.106, +0.234], p = 0.629), the C-SSRS "degrades under both" verdict (ΔAcc +0.107, p = 0.134), and the refutation of claim C-E5-1 (0.340 → 0.346, p = 1.000), whose status becomes inconclusive (underpowered). The derivability-boundary analysis (resolution about 0.098 at n = 100) is reported as untested, not refuted.
- A powered test on the full pools follows (E-DAIC 275, train + dev + test; C-SSRS 500; minimum detectable |ΔAcc| about 0.059 and 0.044); nothing in the study is trained, so every input is usable. Rejected: lowering the threshold or adding perturbation variants at n = 56, which multiplies false verdicts.

## 2026-08-12: Powered permutation test of the certified agent: a bounded null

The certified agent is run on canonical K and with every edge permuted (every edge type, including the definitional edges the original shuffle control preserved), on the full pools. On E-DAIC (167 paired inputs), ΔAcc is +0.012 [−0.054, +0.072], p = 0.851, so accuracy loss is at most 7.2 points, while 95.3% of traces and 43.1% of predictions change and the discordant pairs are near-symmetric (15/13); on C-SSRS, 93.4% of traces and 77.3% of predictions change with no significant accuracy difference (clean-pool values under 2026-08-24). The paired-test module separates a bounded null from an underpowered one by a pre-specified meaningful effect of 0.10. Pairs are dropped when either arm abstains, and abstention is near-identical across arms (74 vs 75 of 275; 91 vs 95 of 500). Reading: permuting K changes many individual decisions, in both directions, while moving aggregate accuracy by a bounded, non-significant amount; "no effect" and "corruption helps" (from the negative C-SSRS point estimate) were both rejected as readings.

## 2026-08-15: Correction: the corruption-dose control rewires every edge type

The corruption-dose control had rewired only directional edge types: at p = 1.0 it touched 0 of 38 criterion-of and measures edges on the severity path and all 19 indicates-risk edges on the risk path, so the E-DAIC dose-response had been measured against a backbone whose decision-relevant edges were untouched. The same directional-only design had caused the shuffle-control artifact of 2026-08-10, where it had been replaced by permuting every edge, but it remained in the corruption control. An all-edge corruption variant is added and both dose sweeps are re-run; the evidence for claim C-E5-2 is corrected, the C-SSRS decline stands and only the cross-corpus asymmetry is withdrawn, and the permutation result (claim C-E5-4) is unaffected because it permutes every edge type.

## 2026-08-15: Verifier and scorer corrections

- Forward step references (a step citing a later step) had passed the verifier unchecked: 1,141 of 89,986 references (1.27%). They are now rejected with an explicit forward-reference reason; GRF is unchanged, and the violation rate rises by 0.0027.
- ĉ(s) is a contextual intervention: the step is replaced in the prompt and the input re-scored, with no change to model weights; it is not a parametric (weight-erasure) measure.
- The logit divergence now raises an error for a scorer that does not expose logits, and temperature fitting filters labels and logits together; neither defect had fired (0 of 11,406 calibration golds were outside the label space).
- A robustness field that held a copy of GRF is now empty, and an undocumented override that reinstated the absolute inertness criterion is removed.

## 2026-08-15: Fixed-threshold ablation of the conformal calibration

A fixed-threshold arm (C1, the symbolic veto, plus maximum probability ≥ 0.5, without calibration) is added on the same held-out test split as the conformal risk control (CRC) results, to test whether the calibration does any work. At loose risk targets the fixed threshold certifies coverage where CRC certifies almost none, and the guarantee is reported as holding vacuously. The values recorded on this date and the attribution of the certificate's selectivity to C1 alone were superseded (2026-08-16, 2026-08-24, 2026-08-27).

## 2026-08-16: Corrected corruption dose-response

With every edge type rewired (the only form in which the dose p means the same on both corpora), GRF at p = 0, 0.25, 0.5, 0.75 and 1.0 is 0.114, 0.105, 0.123, 0.127 and 0.072 on E-DAIC and 0.307, 0.272, 0.213, 0.242 and 0.178 on C-SSRS, so at full corruption GRF falls on both corpora (−37% and −42%). The E-DAIC rise reported under the directional-only control (0.143–0.161) is withdrawn as an artifact of a control that never touched the E-DAIC decision path; controls must perturb what the task uses. Claim C-E5-2 (a monotone dose-response) stays refuted, since the mid-range is non-monotone within noise at n = 56/100. On C-SSRS, GTI rises from 0.56 at p = 0 (same n = 100 sample; value corrected on 2026-08-26) to 0.70 at p = 1.0.

## 2026-08-16: Pooling rules for the main aggregates

- Ablation-tagged runs had entered the main aggregates: the certified agent's E-DAIC canonical cell pooled 10 runs, including the authority-ladder arms a0–a4 (levels 0–3 are materially different systems) and retry arms. A seed stage tagged under two experiments had also pooled 12 identical-configuration duplicate runs, shrinking bootstrap CIs by about √2.
- Rules: main aggregates draw only on the main experiment tags (E2, E3, E5), and ablations are analysed in their own reports; exact-duplicate runs are removed; records are deduplicated by (input, seed) with the largest-n run winning, so overlapping stratified samples (56 ⊂ 275 ⊂ 500) count each input once per seed; run identity includes the model. The authority-ladder analysis, which needs the ablation-tagged runs, reads them through its own loader, so the exclusion holds everywhere else.
- Effect: the agent's E-DAIC cell fell from n = 560 to 168 and its C-SSRS cell from 1,324 to 612; GRF and the paired verdicts (already deduplicated) were unchanged; agent accuracy rose by 0.02–0.03, and CIs widened. CRC certified coverage is exactly 0.0 at every α on both corpora, while the fixed-threshold arm still certifies 6.7% at loose targets. The record-level rule is superseded on 2026-08-24 and 2026-08-27.

## 2026-08-16: Scale arm: Qwen3 0.6B to 8B

The scale arm runs Qwen3 0.6B, 1.7B, 4B and 8B with the certified agent and MedReason on both corpora at n = 56 per point; only the checkpoint varies. Before the first multi-model run, run identity gained the model and the default analysis view was restricted to the default model, so smaller checkpoints are neither skipped as already complete nor pooled into the main results. At 0.6B the trace grammar collapses (56 of 56 traces unparseable; violation rate 1.000), so that point is a format floor, and violations are reported alongside GRF. The first curve (no decline of GRF with scale, a widening entailment–GRF gap), backed by seed replicates at 1.7B and 4B (n = 168), was later withdrawn (2026-08-27).

## 2026-08-16: Cross-family arm: phi-4

phi-4 (14B; a different lineage and chat template) runs the same cells as a scale point (certified agent and MedReason, both corpora, n = 56, canonical K), plus permutation of every edge for the agent. At n = 56 the churn proportions are estimable (a CI of about ±13% on a 43–77% rate), but accuracy differences are not, and those are reported as underpowered. Permuting every edge changed 89–95% of traces and 52–54% of predictions, with ΔAcc intervals straddling zero on both corpora, so the permutation result replicates on a second family at reduced n. The certified agent's GRF deficit relative to MedReason (claim C-E3-1, refuted) reverses on phi-4/E-DAIC (0.126 vs 0.113) and holds on C-SSRS, so the deficit is not generalised beyond Qwen on E-DAIC.

## 2026-08-16: MentaLLaMA baseline from released weights

MentaLLaMA-chat-7B is run from its released weights. Its tokenizer has no chat template, so the raw-instruction (non-chat) format is used and recorded as a deviation, and its 4,096-token context sets a 3,000-token input budget for this baseline only. On a single seed at n = 56 it scores 0.444 on E-DAIC under the zero-shot prompt (GRF 0.182, GTI 0.150) and 0.185 under the CoT prompt. Its place in the accuracy comparisons is settled on 2026-08-26 and 2026-08-28.

## 2026-08-20: Matched denominators: GRF_k and the composition of causal load

The entailment–GRF gap mixed normalisations (entailment over knowledge steps, GRF over total causal load). Recomputed per trace with matched denominators (GRF_k, normalised within knowledge steps), the gap is small in every cell and the cross-system ordering inverts, so the mixed form is withdrawn (claim C-E2-1 carries the retraction); after the evaluation-set correction of 2026-08-26 the matched gap is |gap_k| ≤ 0.09. Reported instead is the composition of causal load: verified knowledge carries 4–38% of it and knowledge steps that fail verification carry 18–48% (ranges as re-derived through 2026-08-28), while GTI shows that roughly half of verified steps are individually inert. GRF_k is reported with bootstrap CIs.

## 2026-08-20: The surface-only placebo and its decision rule

The surface-only placebo keeps K's graph identical and re-templates and re-orders every line of the rendered knowledge block (verified by test: no lines shared, same edges). It is run at powered n (E-DAIC 275, C-SSRS 500) alongside permuting every edge. Decision rule, fixed when the placebo was introduced: churn is attributed to edge content, rather than to generic prompt sensitivity, only when the churn CIs of the placebo and of the full permutation do not overlap.

## 2026-08-20: SNOMED CT mapping: PHQ-8 item nodes share a code

The PHQ-8 item nodes deliberately share a SNOMED CT code, because SNOMED CT has no item-level codes.

## 2026-08-20: Construct scope, majority-class reference and exploratory analyses

- ĉ(s) quantifies contextual influence on a frozen scorer's decision distribution, not the generator's internal computation.
- Majority-class accuracy is added as a reference (redefined on the evaluation sets on 2026-08-26).
- The gender-fairness analysis (E9) is exploratory, and the failure taxonomy is reported as percentages of violations.

## 2026-08-20: Additional ablation arms

- Force-answer: the certified agent falls back to its zero-shot answer instead of abstaining, and the fills are counted.
- Span granularity: adjacent pairs of steps are ablated together.
- Edge-source restriction: K keeps its vocabulary but only the relations from one source (DSM, SNOMED CT or C-SSRS: 38, 15 and 33 edges).
- Reasoning-model tier: Qwen3's thinking channel, with the token budget raised and the channel stripped at decoding.
- Reasoning-shortcut probe over logged runs: concepts whose label steering survives failed entailment are flagged as shortcut suspects (9 of 21 scoreable concepts; 9 of 22 once the pool grew, 2026-08-26), as candidates for inspection, not adjudications.

## 2026-08-21: Placebo results on the primary corpora

The placebo edits more of the prompt than the permutation does (no lines shared, against 34% shared under the permutation). On C-SSRS, placebo churn is 32% [28, 37] against 77% [73, 81] with every edge permuted, so 45 points of churn are attributable to edge content. On E-DAIC it is 50% against 43%, not separated: on the severity task any rewrite scatters decisions, and claim C-E5-4 carries a guard against stating content-driven churn on E-DAIC. On phi-4 at n = 56, placebo churn sits nominally below content churn on both corpora (C-SSRS 26% vs 54%; E-DAIC 35% vs 52%), with the risk contrast just short of CI separation; the per-corpus verdicts rest on the powered Qwen arms.

## 2026-08-21: Ablation results

- Budget sensitivity: Qwen zero-shot and CoT at a 3,000-token input budget score 0.464 and 0.472 on E-DAIC, identical to the 6,144-token budget, so neither the comparison with MentaLLaMA (run at 3,000 tokens) nor the deficit of the knowledge-grounded systems is driven by truncation.
- Edge-source restriction: grounding rides on the task's own instrument family; restricting K to DSM relations on E-DAIC or to C-SSRS relations on C-SSRS keeps GRF close to canonical, while SNOMED-only relations lower it.
- Thinking channel: GRF is flat or lower and entailment lower in all four cells, while accuracy moves both ways (CoT on E-DAIC 0.472 → 0.327; MedReason 0.196 → 0.271); the added reasoning happens in the hidden channel, not in verifiable steps.
- Span granularity: GRF halves when adjacent pairs are ablated, so step-level values are the optimistic end.
- Force-answer: see the correction of 2026-08-24.

## 2026-08-21: Coverage of the planned experiments and baselines

All planned experiments were run except the human-subjects study (E7); the controls were run in full, including the placebo, and so were all planned ablations except token-level granularity (for cost). Ten of the 16 planned baseline tiers were run, including MentaLLaMA from released weights, the reasoning-model tier, a second model family and a four-point scale sweep. Not run, for reasons outside the study: a clinician panel for K; few-shot prompting (needs synthetic exemplars); MDD-Thinker, Cognitive-Mental-LLM and MLlm-DR (no usable release verified); CausalSymptom (needs multimodal features); PSAT (needs training; a PSAT-style baseline follows on 2026-08-23); and the original knowledge-aware C-SSRS system (unavailable).

## 2026-08-23: Powered cross-family placebo pairing; PSAT-style trained baseline

Powered phi-4 placebo arms need phi-4 canonical arms at matched n for pairing (these existed only at n = 56), so both are run on E-DAIC (275) and C-SSRS (500). A PSAT-style trained baseline (RoBERTa-base with cross-attention over backbone node labels; 3 seeds × 2 corpora) is added; it emits no reasoning trace, so it is compared on accuracy only (GRF and GTI are undefined for it), and its deviations from the original are recorded. Seed replicates are added for the force-answer, thinking-channel and edge-source-restriction arms.

## 2026-08-24: Cross-family placebo and PSAT-style results; force-answer correction

- Powered phi-4 placebo: the risk-task content separation holds on the second family (33% [28, 37] vs 54% [40, 68]); severity stays unseparated (paired n = 246 and 435).
- PSAT-style baseline (3 seeds): 0.339 ± 0.000 on E-DAIC, a collapse to the majority class, and 0.470 ± 0.026 on C-SSRS.
- Correction: the force-answer accuracy gain (+0.05 / +0.02) recorded on 2026-08-21 was a seed-0 effect; seed-matched differences are −0.005 / +0.005, so abstention reduces coverage without changing risk. The thinking-channel and edge-source-restriction results held across seeds.

## 2026-08-24: Scope: no clinician or human-subjects components; ledger statuses for withdrawn claims

This entry and the next three were recorded over 24–26 August. No clinician panel, clinician raters or human-subjects study will be run. Claims C-BACKBONE-4, C-E1-6 and C-E7-1 are withdrawn, and C-E9-1 (certified-decision form) and C-E4-2 are marked untestable; both statuses require a reason and a stated consequence, so a withdrawal cannot double as a deletion. The substitutes are computational and labelled as substitutes (the contested-edge sensitivity analysis, claim C-BACKBONE-5); no proxy for human judgment of trace quality or of clinician reliance is claimed.

## 2026-08-24: Correction: one pooling function for every report

Three reports had each built their own pool without a model filter or record deduplication, re-admitting the contamination excluded on 2026-08-16: phi-4 and smaller Qwen records were averaged into the Qwen3-8B paired cells (the C-SSRS permutation contrast moved from n = 372, p = 0.236 to n = 379, p = 0.025 with no new Qwen data), the conformal pool held 768 records for 500 C-SSRS inputs, so one input could sit on both sides of the calibration/test split, and the E-DAIC certificate analyses used the 56-input test split. One pooling function (main experiment tags, model filter, one record per input and seed, one per input for conformal splits) now serves every report, with a separately seeded bootstrap per comparison so that each CI depends only on its own data. Clean-pool permutation result for the certified agent on C-SSRS: n = 366, ΔAcc −0.038 [−0.107, +0.030], p = 0.31, discordant pairs 75/89, so accuracy loss is at most 3.0 points; the E-DAIC upper bound remains +0.072.

## 2026-08-24: SDCNL scoring, directionality and powered C1 rates

- SDCNL: four-level predictions are thresholded at "moderate" against SDCNL's binary gold, as the loader specifies; the runner had scored them verbatim, so "low" and "moderate" outputs were always wrong. Correctness is re-derived in the analysis and the raw runs are left unchanged; the certificate's shift risk on SDCNL changes from 0.217 to 0.067 (3 certified decisions).
- Directionality (claim C-E5-3) is now tested paired: every ΔGRF interval for the direction-removed (undirected) variant straddles zero (|ΔGRF| ≤ 0.03–0.08 admitted), so the claim is refuted at that resolution. The entailment result first recorded here is corrected on 2026-08-28.
- On the powered pools the C1 pass rate is 10.2% (E-DAIC, n = 275) and 14.2% (C-SSRS, n = 500), replacing the value of about 3.6% quoted earlier for the 56-input test split, where the rate is 2.4%. The conclusions (the certificate is vacuous; CRC adds nothing over a fixed threshold) are unchanged.

## 2026-08-24: Placebo extended to the two Reddit shift corpora

The placebo and full-permutation arms are run at powered n on the two Reddit shift corpora already available (dep_severity, a severity corpus, n = 300; SDCNL, a risk corpus, n = 379), extending the placebo identification from two corpora to four. No new datasets are fetched: each would add a licence check without adding a question.

## 2026-08-26: Four-corpus placebo replication

The separation follows the task, not the corpus. On dep_severity (severity), placebo churn is 43% [37, 49] against 42% [36, 49] under the full permutation, not separated, as on E-DAIC; on SDCNL (risk), it is 28% [23, 34] against 75% [70, 80], content-specific by 47 points, as on C-SSRS (45 points). Accuracy differences are bounded nulls in all four arms; the SDCNL placebo contrast now uses the binarised correctness, matching the paired-difference analysis (−0.010 / +0.007).

## 2026-08-26: Exact McNemar p-values; newest run among identical identities

- Every paired accuracy comparison carries an exact McNemar p.
- Among runs with identical identity, the newest is used; identical identities do occur (for example, two C-SSRS placebo runs at n = 500). The motivation first recorded for this rule, a stale Qwen CoT run at 0.185, was a misdiagnosis: that run is MentaLLaMA under the CoT prompt. The motivation is withdrawn and the rule stays.
- MentaLLaMA enters the accuracy comparison under its zero-shot prompt (0.444 on E-DAIC, 0.300 on C-SSRS); its CoT prompt (0.185 / 0.236) is not compared.

## 2026-08-26: Values re-derived from their runs

- Synthetic validation: values are re-read from the only validation run on disk (inert sensitivity 0.950, r = +0.04, saturation check 0.757); the earlier 0.933 and −0.02 came from a run no longer on disk. τ = 2.618 has J = 0.966 at calibration and 1.000 on the current validation run.
- Edge-source restriction is compared with seed-matched n = 56 canonical means (0.116 on E-DAIC, 0.273 on C-SSRS), not single-run values; the corruption GTI baseline is 0.56, from the same n = 100 sample as the sweep, not a pooled value.
- The failure taxonomy is computed on canonical main-corpus pools with record deduplication; the unfiltered version had re-verified perturbed traces against the canonical backbone.
- The backbone mapping comprises 56 mapped concepts with 48 distinct SNOMED CT codes.

## 2026-08-26: One evaluation set per corpus for accuracy comparisons

The majority-class references (0.444 / 0.342) were modal shares of the full corpora, while the E-DAIC results were scored on the 56-interview test split (modal share 0.339), the C-SSRS baselines on a stratified sample of 100 that is exactly balanced (25 per class; majority 0.250) and the certified agent's C-SSRS result on the n = 500 pool, so these accuracies were not comparable. Each corpus now has one evaluation set (E-DAIC: the test split; C-SSRS: the stratified n = 100 sample, seed 0); every accuracy comparison is restricted to it, majority baselines are derived from it, and the powered pools serve the paired analyses only. Withdrawn: the statement that no audited LLM system exceeds the majority class, which was an artifact of the mismatch; plain prompting is 11–13 points above the modal baseline (range as corrected on 2026-08-31). The matched-gap analysis no longer counts the n = 100 sample twice inside the n = 500 run, and GRF is read as fidelity to the installed backbone, not as a test of its correctness (GRF falls 37–42% under full corruption).

## 2026-08-27: Evidence swap and further permutation arms

- Evidence swap: patient texts are swapped between inputs under a seeded derangement while the gold labels are kept, and chance accuracy is recorded per run. Whether an evidence-swap effect is described as an accuracy cost or as movement within noise follows its CI. It is also run on phi-4 (certified agent, C-SSRS 500) as a cross-family replication, and the phi-4 E-DAIC swap uses the full 275-input pool (a first launch capped at the 56-input test split was replaced).
- Permuting every edge is extended to ontology-GraphRAG, a KG-consuming system above the majority baseline on risk: on the balanced C-SSRS 300 pool it scores 0.377 canonical against a modal share of 0.250, and under the full permutation ΔAcc is +0.022 [−0.033, +0.078] with 46% of decisions flipping. On the powered E-DAIC pool no KG-consuming system exceeds 0.444. The full permutation is also run on phi-4 at powered n.
- A type-matched null and grouped ablations (grounded steps ablated as a group) are added.

## 2026-08-27: Corrections: scale, direction of flips, below-baseline accuracy

- Scale: under the matched gap (entailment minus GRF_k) with CIs, the scale gap is flat or negative on both corpora, and the C-SSRS widening seen in the mixed gap lies within its CIs. The scale finding is withdrawn; GRF and gap_k are reported with CIs and no directional claim.
- Flips are not direction-neutral in band space: 76% of C-SSRS and 75% of SDCNL flips move toward higher risk, and under-triage among flipped decisions halves (0.40 → 0.20). Ordinal endpoints (QWK, MAE, macro-F1, bias, Wilson CIs) are reported for every system.
- KG-RAG and MedReason sit below the modal class because they over-triage (+0.76 and +1.14 bands), not because K fails to cover their queries (≤ 0.4% of violations); the statement that every knowledge-grounded system scores below plain prompting is restricted to the study's reimplementations.
- Verification keys on node identifiers, and most PHQ-8 item mappings fail it; both are stated.

## 2026-08-27: Corrections: certificate coverage, failure-taxonomy basis, GTI across τ

- The conformal singleton condition C3 is what removes coverage (0 at α = 0.1); C1 and C2 alone would certify 6.4% on C-SSRS, so the earlier attribution of the certificate's selectivity to C1 alone is corrected.
- The failure taxonomy had been re-verified without source texts, inflating the cascade category; the run-time (veto) basis is restored, and both bases are kept.
- System rankings by GTI are not stable across τ (mid-field ranks shuffle at every step; only the extremes are stable). What holds is that GTI rises monotonically with τ and that 17–56% of verified steps are individually inert even at the most conservative τ tested (0.5), so GTI is a per-system diagnostic, not a leaderboard.

## 2026-08-27: Pooling: greedy decoding, one row per input, one build per system

- Decoding is greedy (temperature 0, no sampling, one beam), so a second seed re-runs the same computation: seeds 1 and 2 of every 2026-08-12 cell agree on every prediction and every GRF to 10⁻⁹. Pooled as replicates, they had narrowed bootstrap intervals by up to √3 (E-DAIC KG-RAG [0.179, 0.241] against [0.158, 0.264] at the input level).
- The E-DAIC certified-agent cell had pooled one run of prompt v3 with two of prompt v4, giving GRF_k 0.435 [0.383, 0.488], while all three v4 runs, including the powered n = 275 run, give 0.509; baseline cells had the same problem around a change to the baseline extractor.
- Rule: pools drop runs that the version-control history shows were built before a change to that system's own prompt or code or to the shared verifier or scorer (provenance that is merely unrecorded is not treated as a difference), collapse byte-identical replicate runs, and keep one row per input by default. The backbone module is left out of this build check because it changed only by adding the full permutation, which cannot alter a canonical run.
- Correcting both defects moved 1,344 values across 12 result files; the fairness gap (+0.050, on the powered pool) is unchanged.

## 2026-08-27: Consistency of reported results

- Accuracy had been drawn from the full pool while QWK and GRF came from the evaluation set for the same system; one restriction now feeds every quantity.
- KG-RAG's C-SSRS result covered 21 of 100 inputs and MedReason's 77, because the build check above had correctly dropped the only full-coverage runs, which predated a change to the baseline extractor; the coverage is stated, and current-build runs at powered n are launched (results on 2026-08-28).
- GRF is averaged only over traces with at least one knowledge step, as its definition requires; traces without knowledge steps (GRF 0 by definition) had been averaged in. Aligned, the two computations agree (0.124 / 0.286).
- The 5:1 under-triage loss ratio of the conformal risk control is set by the authors, not with clinician input; no clinician was involved in the study (on its sensitivity, see 2026-08-31).

## 2026-08-28: Cross-system permutation arms at powered n

- Current-build KG-RAG and MedReason runs (C-SSRS n = 500, E-DAIC n = 275) replace the coverage-limited results. KG-RAG's C-SSRS QWK falls from 0.57 to 0.37 and its accuracy from 0.333 to 0.298, so its apparent status as the best-calibrated risk system was an artifact of the 21-input subset; the retrieval systems (QWK 0.37 and 0.38) order patients better than plain prompting (0.31) while scoring no higher.
- E-DAIC, every edge permuted: KG-RAG n = 156, ΔAcc −0.013 [−0.096, +0.071], 53% of decisions flip; MedReason n = 265, −0.008 [−0.057, +0.042], 68%; ontology-GraphRAG n = 140, +0.000 [−0.071, +0.079], 49%.
- C-SSRS, every edge permuted: MedReason n = 483, ΔAcc +0.014 [−0.039, +0.070], p = 0.66, 183 discordant pairs; KG-RAG n = 465, ΔAcc +0.056 [+0.006, +0.108], 140 discordant pairs, McNemar p = 0.034, the only arm in which permuting K costs accuracy. That cell also has the highest ordinal agreement of the KG systems on risk (QWK 0.37 against 0.31 for plain prompting).
- Over the six non-agent KG-consuming arms (including the ontology-GraphRAG C-SSRS arm of 2026-08-27), five are null and one is significant. Claim C-E5-4 is restricted to carry the exception and lists all six arms.

## 2026-08-28: Statistics: sign convention and the confirmatory family

ΔAcc is reported as canonical minus perturbed accuracy, so a positive value means accuracy lost under perturbation. The confirmatory family is the six placebo contrasts; the KG-RAG risk contrast lies outside it and is uncorrected, so it is descriptive. The 7.2-point bound is the E-DAIC certified agent's one-sided bound, not a bound over all arms.

## 2026-08-28: Corrections: direction removal, grouped ablation, GRF–correctness correlation, nonconformity scores

- Removing arc direction lowers entailment by 0.02–0.19 in all four cells; the earlier statement that it raises entailment (+0.06 / +0.09) had both the sign and the mechanism wrong. An undirected backbone is a different graph, not a laxer checker: re-pairing endpoints costs more citations their match than direction-agnostic matching wins back. The typed structure makes more citations verifiable without making the verified ones carry more of the decision.
- Grouped ablation: MedReason on C-SSRS is 92% (not 89%) and KG-RAG on C-SSRS 24% (not 50%); the certified agent's values are 66% and 76%.
- Within-system correlation of GRF with correctness: r = −0.02 [−0.06, +0.03] over 18 cells (2,085 traces); 6 of the 18 cells have a positive point estimate, and no cell's interval clears zero from above. The synthetic discriminant-validity result reproduces on real data.
- Nonconformity scores: the singleton condition fails to fire only for the temperature-scaled LAC score; six alternative scores fire (up to 0.115 / 0.157), but certified coverage stays at 0.000 / ≤ 0.004 under all eleven arms, so the certificate's vacuity is not a score artifact.

## 2026-08-28: MentaLLaMA leaves the accuracy comparisons; scope notes

- MentaLLaMA is no longer included in the accuracy comparisons: on C-SSRS its released checkpoint saw only 56 of the 100 evaluation inputs and answered 9 of 56 and 10 of 56.
- Every GRF value is reported with its pool (authority-ladder arm, n = 56; edge-source restriction, three seed-matched n = 56 runs).
- Every perturbation arm degrades K; none enriches it.
- KG-RAG is both the one arm in which permuting K costs accuracy and the one whose grounded steps are least load-bearing as a group (24%): its retrieval helps through the passages, which survive permuting the graph that indexes them.
- The coverage result of 2026-08-27 speaks to the verifiability of citations, not to the sufficiency of K.

## 2026-08-30: Certified-agent description, cross-scorer check, MentaLLaMA outputs

- The certified agent is a bounded deliberative loop: it calls the symbolic verifier as a tool, retries on a veto, and ends with a certificate or an abstention.
- The scorer is the generating checkpoint (one model object does both). In a cross-scorer check, phi-4, which generated none of the traces, reproduces cell-level GRF within 0.04 (r = 0.99, six cells), with verified knowledge a minority everywhere.
- MentaLLaMA's low answered counts on C-SSRS (9 and 10 of 56) are explained: 47 and 46 of its 56 outputs carried no permitted label, a limit of that checkpoint under the label protocol rather than a harness fault.

## 2026-08-30: Qwen3-32B replication arm; KG-RAG placebo arm

- The Qwen3-32B arm (certified agent on C-SSRS, canonical and every edge permuted) is reduced from n = 300 to n = 100 for compute cost, and its CoT arms are dropped because no 32B CoT result is used. It is a replication of the permutation signature under a larger scorer: the flip rate at n = 100 (±10 points) is decisive, while the ΔAcc bound (about ±0.13) is reported as wide.
- A KG-RAG placebo arm is added on C-SSRS (Qwen3-8B, n = 500): KG-RAG on risk is the one arm in which permuting K costs accuracy, so its placebo contrast is the most informative missing cell.

## 2026-08-30: Retired runs: the first Qwen3-32B attempts

The first two Qwen3-32B attempts are discarded and their run directories deleted: a fault in direct device-to-device copies corrupted the model when it was split across two devices, producing empty traces (100 of 100 in the completed attempt) without raising an error. The arm is re-run with a guard that tests cross-device copies and routes them through CPU memory if they fail. No other reported run was split across devices.

## 2026-08-30: Retired runs: placebo arms of the retrieval baselines were no-ops

KG-RAG and ontology-GraphRAG built their knowledge text without applying the placebo re-templating, so their placebo arms rendered the canonical prompt: under greedy decoding 0 of 477 KG-RAG predictions changed, and the two earlier ontology-GraphRAG placebo runs (E-DAIC n = 275, C-SSRS n = 300) differed in 1 of 202 and 0 of 281 predictions, making them canonical replicates labelled as placebo. The two ontology-GraphRAG runs are retired (kept with a note), the KG-RAG run is deleted, and no reported number used them. Both renderers now apply the placebo (alternate line template, seeded line order, identical edges and axioms); a test checks that every backbone-consuming baseline renders the placebo differently from canonical while preserving content; both arms are re-run (KG-RAG C-SSRS n = 500; ontology-GraphRAG C-SSRS n = 300); and existing baseline pools are kept.

## 2026-08-31: Qwen3-32B replication and the KG-RAG placebo

- Qwen3-32B certified agent (C-SSRS n = 100, canonical against every edge permuted, with the cross-device guard): 91 of 100 traces and 68% of paired decisions (59 of 87) change; ΔAcc is +0.023 [−0.103, +0.149], wide at this n as stated in advance; GRF is 0.299 against 0.286 at 8B.
- KG-RAG placebo (fixed renderer, n = 500): churn 29% with ΔAcc +0.013 [−0.026, +0.054], against 54% and +0.056 under the full permutation, so the accuracy cost in this arm is content-specific. Claim C-E5-4 is updated.

## 2026-08-31: Ontology-GraphRAG placebo with the fixed renderer

On C-SSRS (n = 300), placebo churn is 39% (ΔAcc −0.011 [−0.070, +0.048]) against 46% under the full permutation (ΔAcc +0.022 [−0.033, +0.078]). The two churns are close, so this system's churn is largely generic prompt sensitivity, consistent with its null permutation arm. A content-versus-surface separation is claimed only for the certified agent and for KG-RAG on risk; this is recorded in claim C-E5-4.

## 2026-08-31: Final clarifications of how results are read

- At 8B, the matched gap's interval excludes zero on the risk task only.
- For KG-RAG the result is stated as "destroying the knowledge costs accuracy", not as the knowledge being load-bearing, because KG-RAG fails the load-bearing criterion of the methods.
- Variation across edge-source-restriction runs comes from their subsamples, not from decoding, which is greedy.
- The evidence swap perturbs the patient text, not K, and is not a backbone arm. C-SSRS has no gender metadata, so it has no per-gender certified result. No sensitivity analysis of the conformal loss ratio exists, and none is claimed.
- Plain prompting's margin over the modal baseline is 11–13 points, not 11–14.
