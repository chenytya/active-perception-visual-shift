# R1 · Reliability-Aware Multi-View Evidence Fusion: review and implementation plan

> Sources: the R1 section of `Active_Perception_Four_Directions.pdf`, the `develop` branch (results of the
> methodology-v3 formal run) and `origin/feature/r3-stop-diagnostics` (the completed R3 pipeline).
> Written 2026-11-21, updated 2026-11-23. This is a plan, not a result.

---

## 0. Summary

Every core R1 experiment (E1, E2, E3, and the first two levels of E4) **can run on a CPU from the
feature banks already cached by v3, with no re-rendering and no ResNet18 retraining**. There are two
reasons. First, every v3 recognizer selected a head-only epoch, so the backbone is the frozen ImageNet
ResNet18, and the banks store the calibrated probabilities `[G,6,6]` and 512-d embeddings `[G,6,512]`
of **all six views** of every scene. Second, `benchmark/episodes.jsonl` records which views every
method actually looked at, step by step.

Recommended order: **headroom diagnostic first, to see how much room fusion has → E1 → E2 (main
experiment) → E3 → E4 → freeze and report, then hand the interfaces to R3 and R4.**

**How R1 runs (same as R2 and R4).** The v3 artifacts (checkpoints, banks, episodes) are not in Git
and live only in the v3 output tree on the teammate machine with the full data. R1 code takes that
tree as a parameter; the branch is pushed, the teammate runs the stage on that machine and sends
back the compact result. Section 5 has the exact instructions.

---

## 0.1 Decision record (agreed with the team on 2026-11-21)

| Decision | Content | Steps affected |
|---|---|---|
| D1 · E2 uses NoSTOP | All E2 comparisons use fixed-length view sequences: automatic confidence stop off, learned STOP masked, only the fusion method changes | Step 9 |
| D2 · E1 keeps the original metrics and adds more | Entropy, MSP, Margin and AUROC, NLL, ECE are all kept; a set of additional scores and metrics is added (Step 4) | Steps 4, 5 |
| D3 · Track A first | Training and every selection use Normal only. Track B (R3-style shift-aware) is deferred and starts only if a trigger in Step 10 fires | Steps 0, 2, 7, 8, 10 |
| D4 · Run where the data is (2026-11-23) | R1 does not copy the v3 tree. Like R2 and R4, each stage takes the v3 tree as a parameter and runs on the machine that holds it (Section 5) | Steps 0, 1 and every later stage |

---

## 1. Review of the R1 section of the PDF

### 1.1 What is done well
- RQs, gaps, hypotheses and experiments map one to one, and the scope is clear: R1 is not
  responsible for STOP or for choosing views.
- H3 (EDL) explicitly says it is "not assumed to beat simple methods", which avoids drawing the
  target after shooting the arrow.
- E3 requires "Normal-only development, tested on unseen shifts" and E4 requires "thresholds
  reselected on validation only"; both match the v3 protocol.

### 1.2 Questions to settle before starting

| # | Issue | Why it matters | Suggested fix |
|---|---|---|---|
| 1 | **The motivating number is weakly tied to R1.** The PDF uses "Entropy Oracle utility 0.718 under occlusion" as the overall motivation, but that number reflects a **view-selection** (R4) problem, not a fusion problem | Reviewers will ask why a fusion method should fix it | Add more direct R1 evidence: final_test Front-only accuracy under occlusion is only 57.67%; bottle Front-only under occlusion is 0.06; the current mean fusion brings the wrong probabilities of occluded views in with equal weight. Also compute a "high-confidence error share" (fraction of errors with MSP ≥ 0.9), which directly supports Gap 1 |
| 2 | **E2 does not say the automatic stop is switched off** | The current protocol stops automatically when fused entropy ≤ 0.7 nats after ≥ 2 views. Changing the fusion changes the entropy, hence the stop time and the number of views seen, so "only the fusion changes" no longer holds | E2 always uses **fixed-length view sequences** (no automatic stop, no learned STOP). The fusion–stop interaction is tested separately in E4 |
| 3 | **The three RQ1 scores are highly correlated** | Entropy, MSP and Margin are monotone or near-monotone functions of the same softmax vector; their error-detection AUROCs usually differ by about 0.01, so few meaningful conclusions are possible | Compare **genuinely different families**: (a) softmax (Entropy / MSP / Margin), (b) cross-view consistency (agreement, JS divergence), (c) learned reliability (logistic regression predicting "is this view correct"), (d) optionally EDL. Besides AUROC, add AURC (area under the risk–coverage curve) and the high-confidence error rate |
| 4 | **Quality-aware and confidence-weighted may be the same thing** | If the quality features come only from the softmax probabilities, quality-aware is just confidence-weighted with more parameters | Ablate: **Q-img** (OpenCV image-quality features only: brightness, contrast, Laplacian sharpness, dark-pixel ratio), **Q-prob** (uncertainty and consistency features only), **Q-all** (both). Only a win by Q-img or Q-all supports "quality-aware" |
| 5 | **The H2 "conflict / uneven quality" subsets are not defined in advance** | Choosing subsets after seeing results is p-hacking | **Pre-register** the definitions in `docs/r1_fusion.md`, e.g. conflict = the argmaxes of the observed views are not all equal; uneven quality = max − min of per-view MSP ≥ 0.4 |
| 6 | **Learned weights trained on Normal only may never learn to down-weight occluded views** | Normal data has almost no low-quality views, so the model has no chance to learn that pattern. This is itself the question E3 answers, but it should be stated up front | Two tracks: **Track A (main conclusion)** strictly Normal-only; **Track B (secondary)** like R3, training and selecting on real shift renders of train/policy_val (R3 already does this and declares it a protocol change). Report the two tracks separately |
| 7 | **The interface with R3 has a hidden problem** | R3's `policy/stop_rules.py::signals_from_fused` assumes mean fusion and inverts it with `p_k = k·f_k − (k−1)·f_{k−1}` to recover per-view posteriors. Once R1 changes the fusion, that inversion is wrong | R1 outputs an `EvidenceState` that directly provides per-view posteriors, weights, the fused posterior and several uncertainties. R3 reads it instead of inverting (Section 7) |
| 8 | **The evaluation sample is small** | dev_test has only 12 objects (2 per class); a single mug moves accuracy by several points; final_test has already been used 4 times | Base statistics on the **object-level paired bootstrap**, as in v3. Pre-register a few main comparisons to limit multiple comparisons. ECE is very unstable on 120 scenes, so NLL and Brier are primary and ECE secondary (adaptive ECE may be added) |
| 9 | **The PDF does not say which features or data the EDL head is trained on** | Using the production head's outputs on train objects as features is "in-sample" and overconfident | Every training that needs a "is this view correct" label uses the **strict OOF bank** (fold recognizers' outputs on held-out objects). The EDL head is trained on the frozen 512-d embeddings with object-grouped cross-validation |

---

## 2. Existing assets (reusable as is)

| Asset | Location | R1 use |
|---|---|---|
| Fusion rules `mean` / `geo` | `policy/offline.py::fuse_probabilities` (`FUSION_RULES`), `evaluation/view_ceilings.py::fuse` (also `maxconf` / `latest`) | Baselines; new rules are added with the same signature |
| Replay environment | `policy/offline.py::OfflineEpisode` (fusion in `_recognition`), `run_episode` | E2 fixed-sequence replay and E4 closed-loop replay |
| Protocol | `ShiftProtocol(stop_threshold, fusion, min_views)`, `CONFIDENCE_STOP_MIN_VIEWS=2` | Swapping the fusion in E4 |
| Entropy | `vision/uncertainty.py::predictive_entropy` | — |
| ECE / NLL / temperature | `vision/calibration.py::classification_metrics` (15 bins) and `fit_temperature` | Calibration metrics for E1 and E2 |
| Feature bank | `policy/feature_bank.py::FeatureBank`, fields `probabilities [G,6,6]`, `embeddings [G,6,512]`, `positions`, `radii`; `for_split(..., allow_final_test=False)` guards the final test | Data source of every offline experiment |
| Logit recovery | `vision/model.py::forward_with_embedding`, `logits = backbone.fc(embedding)` | Exact logits from a checkpoint's `fc` and the bank's embeddings (needed for the energy score and EDL) |
| Formal-run artifacts | `D:\robot_rl\YCB_Camera_Demo\outputs\methodology_v3_formal_20261020\{recognizer,bank,oof_recognizers,strict_bank,protocol,bc,ppo,benchmark}` on the teammate machine (not in Git) | Recognizers, temperature (1.330), banks, strict bank, BC/PPO checkpoints, episodes.jsonl |
| Real-shift train/val banks | R3 run tree `outputs\r3_stopping_aws_20261107` (`bank`, `strict_bank` stages) | Only if Track B starts (deferred, see D3) |
| R3 risk model and signals | `origin/feature/r3-stop-diagnostics:policy/stop_rules.py` (`RiskModel`, Newton logistic regression) | Its logistic implementation can be reused for the reliability model |
| Statistics and reporting | `evaluation/robustness.py`, `scripts/report_methodology_v3.py` (object-level bootstrap, OOD drop) | Same statistical conventions |
| AWS runs | R3 branch `cloud/aws/` | Reusable if E4 level 3 retrains PPO |

**Fixed facts** (from the v3 results; cite them in the report):
- Fixed-sequence order: FRONT → CLOSER → TOP → BACK → LEFT → RIGHT, budget 4 views.
- Stop rule: fused entropy ≤ 0.7 nats after at least 2 views.
- Cost weight 0.02, utility = correct − 0.02 × normalized movement cost.
- Strict OOF features have mean entropy 0.739 versus 0.480 for production features: **strict
  features are clearly less confident**. A reliability model trained on the strict bank sees a
  distribution shift when applied to production features; R3 handles this by selecting thresholds
  on production-feature policy_val, and R1 does the same.

---

## 3. Key design decisions (align with the team before starting)

### 3.1 What is frozen
The production ResNet18 and its temperature, the 3 fold recognizers, the strict OOF assignment, all
BC/PPO checkpoints, the view set, the budget, the cost definition and the object split. **R1 does not
retrain the recognizer backbone.**

### 3.2 Data roles in R1 (Track A, current)

| Data | Conditions | Track A use |
|---|---|---|
| strict OOF train bank (72 objects) | Normal only | Train the reliability model and EDL head (label: is this view or step correct); fit the Mahalanobis class means and covariance; object-grouped K-fold CV for regularization |
| `calibration` (12 objects) | Normal only | Temperature scaling only (new heads such as EDL also fit their temperature here) |
| `policy_val` (18 objects) | Normal only | Select fusion hyperparameters (β, γ, pool form); reselect the stop threshold in E4 |
| `dev_test` (12 objects) | Normal, low light, occlusion | **The only evaluation set.** Low light and occlusion appear only here |
| `recognizer_val` | — | Not used |
| `final_test` | — | **Never used for any selection.** Whether to run one frozen report (fifth use) is a team decision; new generalization claims wait for the independent instances added in M0 |

Track B is deferred. If it starts, strict train and policy_val gain real low light and occlusion,
matching R3's protocol; see Step 10.

### 3.3 Pre-registration (completed in Step 3, committed before dev_test is touched for the first time)

The authoritative version is `docs/r1_fusion.md` (pre-registration v1, 2026-11-23); where this summary
and that file differ, that file wins. It adds a third main comparison (C3: best non-softmax score,
chosen on policy_val, vs entropy) and a scale-free T3.

- Main comparisons (only these count as "main conclusions"): quality-aware (Q-all) vs mean, and
  confidence-weighted vs mean, on the three dev_test conditions, fixed sequence k = 2, 3, 4,
  metrics accuracy and NLL.
- The H2 subset definitions (Section 1.2, item 5).
- Main H1 metrics: error-detection AUROC and AURC, reported per condition.

---

## 4. Step-by-step plan

> Each step has **goal / what to do / outputs / acceptance**. File names follow the repository's
> existing style (as in R3: `policy/r3_pipeline.py`, `scripts/run_r3_*.py`, `docs/results/r3_*`).

### Step 0 · Branch, environment and data access (about 0.5 day) — code done
- **What to do**
  1. Branch `feature/r1-evidence-fusion` from `develop`. Track A needs only code already on develop
     and **does not depend on the R3 branch**. To reuse the logistic implementation of R3's
     `RiskModel`, cherry-pick only `policy/stop_rules.py`.
  2. **Do not copy the v3 tree** (D4). Every R1 script takes it as `--formal-run <v3 tree>` (or
     `formal_run` in the config) and runs on the machine that holds it (Section 5). The artifacts a
     stage reads are listed under `artifacts:` in `configs/r1_fusion.yaml`. R3's shifted banks are
     not needed (Track B deferred), and **nothing from the final test is read** (its bank lives in
     separate `final_test_cache/` and `final_test/` directories that R1 never opens).
  3. `configs/r1_fusion.yaml` holds the paths, data roles, seeds `[11, 23, 37]`, cost 0.02,
     `max_views: 4`, `track: A`, `normal_only: true`. Like v3's `_assert_selection_clean`, the
     pipeline rejects any shifted group that reaches training or selection.
- **Acceptance**: `python -m pytest -q` passes; `load_feature_bank()` loads every bank and the
  fingerprints match the v3 record (`docs/results/methodology_v3/evidence.json`: production
  `f268201d…`, strict `8ae62e62…`, 1,980 groups each).

### Step 1 · Baseline reproduction and frozen-backbone check (about 1 day) — code done, waiting for the run on the data machine
- **What was built**: `evaluation/r1_sanity.py` (checks), `scripts/r1_sanity.py` (command line),
  `tests/test_r1_sanity.py` (8 tests on a synthetic formal-run tree). The script is read-only: it
  trains nothing, selects nothing, writes only `sanity.json` and never loads the final test. Four
  checks:
  1. **Logit recovery.** `softmax(fc(e)/T)` from the production checkpoint's `fc` and the bank's
     embeddings is compared with the bank's `probabilities` on every non-train production group (the
     production bank's train rows hold v3's out-of-fold probabilities, which R1 never reads), and each
     fold head likewise on its held-out strict-bank train rows (tolerance 1e-4, float32 GPU vs float64
     CPU). If it holds, logits can be recovered offline exactly.
  2. **Frozen backbone.** Every non-`fc` tensor (weights and BN buffers) of each fold checkpoint is
     compared with the production checkpoint, and the embeddings of the same training images in the
     production and strict banks are compared (tolerance 1e-4; the backbone tensors must be
     bit-identical). If they match, every later head can be trained on embeddings alone.
  3. **Fixed-sequence reproduction.** `OfflineEpisode` + the frozen protocol from
     `protocol/selection.json` (`stop_threshold 0.7`, `fusion mean`, `min_views 2`, `max_views 4`) +
     `FixedSequencePolicy` are replayed on policy_val and dev_test and compared episode by episode with
     the recorded benchmark (probabilities 1e-6, normalized cost 1e-6) and with the published table (dev_test Normal 98.33% / low light 93.33% /
     occlusion 95.83%; policy_val Normal 90.56%).
  4. **Re-fusion.** For every recorded benchmark episode of every method, mean-fusing the bank rows of
     the visited views must reproduce the recorded final posterior. This licenses E4 level 1.
- **Output**: `docs/results/r1/sanity.json`
- **Acceptance**: all four checks pass (Section 5.3). If anything fails, stop and find out why before
  Step 2.

### Step 2 · Headroom diagnostic: how much room does fusion have? (about 1 day, go/no-go gate) — code done, waiting for the run on the data machine
- **Goal**: before investing effort, find out how much "changing the fusion" can gain at most.
- **What was built**: `evaluation/r1_headroom.py` (diagnostic only, reads labels), `scripts/r1_headroom.py`
  (command line), `tests/test_r1_headroom.py`. For every view subset that starts with FRONT and has
  size k = 1..4 (26 subsets: 1 + 5 + 10 + 10, see `view_ceilings.SUBSETS`) it computes:
  - mean and geo accuracy;
  - the **any-correct rate**: at least one observed view is right on its own. The **privileged
    oracle-weight** fusion (weight only the correct views) is right on exactly these scenes, so the two
    are the same number;
  - the **weighted-pool ceiling** (`grid_linear`, `grid_log`): some nonnegative weighting on a simplex
    grid (step 0.1, plus equal weights) makes the linear / log pool right. This is a lower bound on the
    best accuracy any weighted fusion can reach, and it can exceed any-correct, because wrong views can
    pool into a right answer;
  - the shares of conflict and uneven-quality subsets, and mean / any-correct accuracy on the conflict
    subsets (where the headroom concentrates);
  - an object-level bootstrap interval of the policy_val gap any-correct − mean over k = 2..4.

  Data: Normal **policy_val** (production features) and the Normal strict OOF train bank only.
  **dev_test is not looked at**: the script requests only the `val` and `train` splits (tested).
- **A Track A limitation**: with Normal data only, the headroom under shift cannot be measured. For
  shift, refer only to v3 results that are **already public**: the dev_test clairvoyant ceiling and
  "recoverable failures are 70–94%". These numbers are already in `docs/methodology_v3_result.md`,
  so citing them is not a new peek.
- **Decision** (computed by the script on the policy_val gap any-correct − mean, averaged over k = 2..4)
  - Gap ≥ 3 points (`accuracy_lead`), or the public v3 shift results show clear room: proceed as
    planned with accuracy as the lead metric.
  - Gap < 2 points (`reliability_lead`): shift R1's main conclusion to **probability reliability**
    (NLL, ECE, error detection) and state honestly in the docs that "accuracy headroom is limited".
  - In between (`borderline`): decide with the public v3 shift results and record the reasoning.
  The script's outcome is an input; the final call is written into `docs/r1_fusion.md` (Step 3).
- **Outputs**: `docs/results/r1/headroom.csv` (by dataset and k), `headroom_subsets.csv` (by dataset
  and subset, fixed-sequence prefixes flagged), `headroom.json` (inputs, bootstrap, decision), and a
  conclusion paragraph in `docs/r1_fusion.md`.

### Step 3 · Design document and pre-registration (about 0.5 day) — written (`docs/r1_fusion.md`); headroom paragraph and team sign-off pending
- **What to do**: write `docs/r1_fusion.md` (structured like `docs/r3_stopping.md`): problem, frozen
  items, data-role table (Section 3.2), method list and hyperparameter grids, pre-registered main
  comparisons and subset definitions, metrics, statistics, known limitations. **dev_test is not
  touched before this commit.**
- **Acceptance**: the team (especially the R3 and R4 owners) confirms the interfaces and data roles.

### Step 4 · Uncertainty and reliability evaluation module (about 2 days) — code done
- **New files**: `vision/reliability.py` and `tests/test_r1_reliability.py`
- **Principle** (D2): the PDF's Entropy, MSP and Margin and AUROC, NLL and ECE are **all kept**. Each
  added score represents a **different source** of uncertainty, rather than yet another way of
  writing the softmax.

#### 4.1 Uncertainty scores (larger = more uncertain)

| Score | Definition | Source / family | Level | Priority |
|---|---|---|---|---|
| Entropy (original) | H(p) = −Σ p log p | softmax | single view, fused | required |
| MSP (original) | 1 − max p | softmax | single view, fused | required |
| Margin (original) | 1 − (p₍₁₎ − p₍₂₎) | softmax | single view, fused | required |
| **Energy** | −T·logsumexp(z/T), z recovered from `fc(embedding)` in Step 1 | logit space (Liu et al., NeurIPS 2020). Unaffected by softmax normalization; keeps the overall logit magnitude | single view | **recommended** |
| **Cross-view disagreement MI** | MI = H(p̄) − (1/k) Σ H(pᵢ), total entropy minus mean per-view entropy | multi-view disagreement. Splits total uncertainty into "each view is uncertain" and "views contradict each other", the same form as ensemble BALD. This is the signal unique to R1 that a single-view model lacks | fused (k ≥ 2) | **recommended (most important)** |
| **Agreement** | fraction of observed views whose argmax ≠ fused argmax | multi-view disagreement (discrete). Same definition as R3's `agreement` signal, which eases integration | fused (k ≥ 2) | **recommended** |
| **Mahalanobis distance** | distance to the nearest class centre (class means and shared covariance fitted only on Normal strict train embeddings; Lee et al., NeurIPS 2018) | feature space / distribution shift. Softmax scores detect "classes are hard to separate"; this detects "this image does not look like the training images", so it is most likely to help under low light | single view | **recommended** |
| Gini / DOCTOR | 1 − Σ p² (Granese et al., NeurIPS 2021) | softmax | single view, fused | optional (cheap, but highly correlated with MSP) |
| kNN distance | cosine distance to the k-th nearest Normal train embedding (Sun et al., ICML 2022) | feature space | single view | optional (non-parametric alternative to Mahalanobis) |
| EDL vacuity | u = K / S | evidential | single view, fused | optional (H3, Step 7) |

Notes:
- Energy and Mahalanobis are legitimate under Track A because they use only Normal train and
  calibration data.
- MI and Agreement are defined only for k ≥ 2. k = 1 is reported separately, not mixed with other k.

#### 4.2 Evaluation metrics

| Metric | Question it answers | Priority |
|---|---|---|
| Error-detection **AUROC** (original, positive = wrong) | does the score rank wrong samples first | required |
| **NLL**, **ECE** (original, 15 bins, reuse `classification_metrics`) | probability quality, calibration | required |
| **AURC** and **E-AURC** (Geifman et al., ICLR 2019) | how risk changes with coverage when rejecting by uncertainty. E-AURC removes the effect of the classifier's own accuracy, so conditions can be compared directly | **recommended** |
| **AUPR-Error** | with few errors (Normal accuracy ≈ 90%+), AUROC tends to look optimistic; AUPR is more sensitive | **recommended** |
| **FPR@95%TPR** | how many correct samples are flagged when catching 95% of errors; the most direct reference for R3's stop threshold | **recommended** |
| **High-confidence error rate** | fraction of errors with MSP ≥ 0.9, directly tied to Gap 1 | **recommended** |
| **Selective accuracy@coverage** | accuracy when keeping only the 80% and 90% most confident samples | **recommended** |
| **Brier score** | complements NLL; less sensitive to extreme probabilities | **recommended** |
| **Adaptive ECE** (equal-mass bins) | each dev_test condition has only 120 scenes; with 15 equal-width bins many are nearly empty and ECE is unstable; equal-mass bins are more stable | **recommended** |
| **Uncertainty response under shift** | rise of mean uncertainty from Normal to shift divided by the accuracy drop (after Ovadia et al., NeurIPS 2019). A ratio near 0 means "more wrong without knowing it" | **recommended** |
| Reliability diagram | visual calibration | figures |

- **Tests**
  - Check AUROC, AURC, E-AURC and FPR@95 against small hand-computed examples.
  - Perfect ranking gives AUROC = 1 and E-AURC = 0.
  - AUROC is invariant to monotone transforms of the score.
  - MI = 0 when all per-view posteriors are equal.
  - Mahalanobis returns 0 at a training class centre.

### Step 5 · E1 · Uncertainty comparison (about 1 day) — code done (`run_r1.py --stage e1`)
- **What to do** (`scripts/run_r1.py --stage e1`)
  1. **Single view**: on every `[6]` probability row of the three dev_test conditions × 6 views,
     compute the 4.2 metrics for every single-view score of 4.1.
  2. **Fused**: along the fixed sequence (NoSTOP, D1), compute the same metrics at steps k = 1..4,
     adding MI and Agreement. This is the setting R3 actually uses.
  3. Compare raw (T = 1) with temperature-scaled (T = 1.330) to test Guo et al.'s finding: does a T
     fitted on Normal still work under shift?
  4. **Score combination** (optional): fit a small logistic regression on Normal strict train that
     combines Entropy, MI and Mahalanobis, to test whether signals from different sources are
     complementary.
  5. (Optional, after Step 7) EDL vacuity `u = K/S`.
- **How to read it**
  - The three original softmax scores are expected to differ very little; report them together as
    "softmax".
  - Focus on whether **the ranking of the three families** (softmax, cross-view disagreement, feature
    space) **changes across conditions**, e.g. is MI best under occlusion and Mahalanobis best under
    low light. That is more informative than "whose entropy is smaller" and answers H1 directly.
- **Outputs**: `docs/results/r1/e1_uncertainty.csv` (rows: score × level × k × condition; columns:
  AUROC, AUPR-Err, FPR@95, AURC, E-AURC, SelAcc@80/90, NLL, ECE, aECE, Brier, HighConfErr), plus
  risk–coverage curves and reliability diagrams.
- **Statistics**: bootstrap over the 12 objects for AUROC and E-AURC intervals. One pre-registered
  main comparison: the best non-softmax score vs Entropy.

### Step 6 · Fusion module (about 2 days) — code done
- **New files**: `policy/r1_fusion.py` and `tests/test_r1_fusion.py`
- **Common interface** (must be **causal**: reads only observed views):

  ```python
  @dataclass(frozen=True)
  class EvidenceState:
      per_view_probs: np.ndarray      # [k,6] calibrated posteriors of the observed views
      per_view_reliability: np.ndarray  # [k]  reliability score or weight
      fused_probs: np.ndarray         # [6]
      uncertainty: dict               # entropy / msp / margin / agreement / (evidential_u)

  class Fuser(Protocol):
      name: str
      def fuse(self, probs: np.ndarray, view_ids: tuple[int, ...],
               features: np.ndarray | None) -> EvidenceState: ...
  ```

- **Methods**

  | Name | Formula | Hyperparameters (selected on policy_val) |
  |---|---|---|
  | `mean` | p̄ = (1/k) Σ pᵢ | — |
  | `geo` | p ∝ exp((1/k) Σ log pᵢ) | — |
  | `conf_lin` | p = Σ wᵢpᵢ / Σ wᵢ, wᵢ = exp(−β·Hᵢ) | β ∈ {0, .5, 1, 2, 4, 8}; **β = 0 must equal mean bit for bit** (a test) |
  | `conf_log` | p ∝ exp(Σ wᵢ log pᵢ), wᵢ as above, normalized | same |
  | `quality_*` | wᵢ = r̂ᵢ (reliability model of Step 7), linear or log pool | pool form; weight sharpening γ (wᵢ ∝ r̂ᵢ^γ) |
  | `evidential` (optional) | one Dirichlet per view, combined with the reduced Dempster rule of TMC (Han et al.) | EDL KL annealing coefficient |
  | `oracle_weight` (diagnostic only) | weight only the correct views | never part of any comparison or selection |

- **Tests**
  - Every method is invariant to view order (so subset enumeration is valid).
  - With k = 1 the output equals that view's posterior (except evidential).
  - With all weights equal, `conf_lin` equals `mean`.
  - Outputs are normalized and finite.
  - Unobserved views are never read: replacing their data with NaN leaves the result unchanged.
- **Hooking into replay**: add an optional `fuser=None` argument to `OfflineEpisode`; `None` takes
  the existing `fuse_probabilities` path. **The default behaviour must be bit-for-bit unchanged**, so
  every existing v3 test keeps passing. Do not change the `asdict` fields of `ShiftProtocol`, because
  they are written into frozen recipes.

### Step 7 · Reliability model (the core of quality-aware fusion) (about 2–3 days) — code done (`r1_quality_bank.py`, `run_r1.py --stage reliability`)
- **New files**: `policy/r1_reliability_model.py`; optionally `vision/quality_features.py` (OpenCV)
- **Per-view features xᵢ**
  - **prob group**: Hᵢ, MSPᵢ, marginᵢ, energy score, view one-hot (6-d), JS divergence to the
    leave-one-out mean of the other observed views (0 when k = 1, plus a k = 1 indicator).
  - **img group** (needs the raw renders; run once on the data machine and cache as
    `quality_bank.npz [G,6,Q]`):
    - mean brightness, dark-pixel ratio (< 30/255)
    - RMS contrast, Laplacian variance (sharpness)
    - Canny edge density, mean HSV saturation
    - foreground–background contrast: the background is fixed, so a simple threshold approximates it
  - (Optional) **emb group**: embedding L2 norm and the minimum distance to the training class centres
    (a feature-space OOD score)
- **Label**: yᵢ = 1[argmax of view i alone = true class]. **Only strict OOF probabilities may be
  used**, because the production head is in-sample on train objects.
- **Model**: L2-regularized logistic regression, reusing the Newton implementation of R3's
  `RiskModel`; interpretable and hard to overfit. Choose L2 by object-grouped 3-fold CV (reuse the
  `strict_oof` folds). Fit once on all of strict train, then **freeze** and record its hash.
- **Three variants**: `quality_img`, `quality_prob`, `quality_all` (the ablation of Section 1.2,
  item 4).
- **Calibration shift**: strict features are less confident than production features. Fusion uses
  only the **relative size** of r̂ as weights, and the sharpening γ is selected on production-feature
  policy_val, which absorbs the shift.
- **Output**: `docs/results/r1/reliability_model.json` (coefficients, CV NLL and AUROC, feature
  importance).
- **Optional EDL head** (H3): train a linear head on the frozen 512-d embeddings with evidence =
  softplus(fc(e)), Sensoy et al.'s loss and KL annealing. Object-grouped CV gives OOF Dirichlets for
  train objects; temperature-scale on calibration. A few minutes on a CPU. **Requires Step 1's frozen
  backbone check to pass.**

### Step 8 · Select hyperparameters on policy_val and freeze (about 0.5 day) — code done (`run_r1.py --stage select`)
- **What to do**: for each fusion method, select hyperparameters on Normal policy_val by mean **NLL**
  (primary) and accuracy (secondary) over fixed-sequence k = 2..4. Break ties toward the simpler
  setting (smaller β or γ).
- **Output**: `docs/results/r1/selection_frozen.json` with the selected hyperparameters, the sha256 of
  every model and bank, and `test_evaluated: false`.
- **Acceptance**: the pipeline's `evaluate` stage refuses to run when this file is missing (the same
  receipt mechanism as v3 and R3).

### Step 9 · E2 · Fusion comparison (main experiment) (about 1.5 days) — code done (`--stage e2`)
- **What to do**: evaluate on dev_test with **NoSTOP** (D1): automatic stop off, learned STOP masked,
  only the fusion changes. Every method sees exactly the same view sequence per scene (asserted).
  Sequence sources:
  1. **Fixed sequence** (FRONT → CLOSER → TOP → BACK), evaluated at every k = 1..4;
  2. **All 26 FRONT-first subsets** (order-free, since every method is order-invariant), averaged by k;
  3. **Replay of the view sequences methods actually took**: read the visited lists of Full BC,
     PPO-* and Random from v3's `episodes.jsonl` and re-fuse with each new method;
  4. (Diagnostic) all-view fusion at k = 5, 6.
- **Metrics**:
  - accuracy, NLL, ECE, Brier, and accuracy-vs-views curves;
  - OOD drop (Normal minus shift);
  - **rescue / harm rates** relative to mean (new method right while mean is wrong, and the reverse);
  - the same metrics on the conflict and uneven-quality subsets (H2);
  - per-class accuracy, especially bottle-occlusion, mug-normal, camera/can-low light.
- **Statistics**: average seeds within a scene, then 10,000 paired bootstrap resamples over the 12
  objects for 95% intervals. Only pre-registered main comparisons count as conclusions; everything
  else is descriptive.
- **Outputs**: `docs/results/r1/e2_*.csv` and accuracy–views and NLL–views curves.

### Step 10 · E3 · OOD robustness (about 1 day, mostly reorganizing E2) — code done (`--stage e3`)
- **What to do (Track A)**
  1. Every method is developed and selected on Normal only; report each method's dev_test low-light
     and occlusion performance and its OOD drop.
  2. **Weight diagnostic**: the reliability model's mean weight under occlusion for occluded views
     (FRONT/CLOSER) versus unoccluded views (BACK); under low light, each view's weight change relative
     to Normal. This directly tests whether a model that has only seen Normal down-weights bad views on
     its own.
  3. Uncertainty response: cite E1's "uncertainty response under shift" to say whether failures under
     shift are "known to be uncertain" or "confidently wrong".
- **Outputs**: `docs/results/r1/e3_ood.csv`, `e3_weights_by_view.csv`

#### When Track B starts (the definition of "results are bad", pre-registered now)
After Track A's E2 and E3 are complete and frozen, Track B starts if **any one** of these holds:
- **T1**: under **both** low light and occlusion, the bootstrap intervals of `quality_all` minus mean
  for accuracy and NLL contain 0 or lie below it (no visible gain).
- **T2**: the weight diagnostic shows that under occlusion the mean weight of occluded views
  (FRONT/CLOSER) is **not lower** than that of unoccluded views (BACK): the model has not learned to
  down-weight bad views.
- **T3**: every E1 score's error-detection AUROC drops by more than 0.1 from Normal to shift, and the
  uncertainty response is close to 0 (made precise in `docs/r1_fusion.md`: mean score rises by less than
  0.2 Normal standard deviations).

When Track B starts:
- Ask the R3 owner to merge `feature/r3-stop-diagnostics` into develop, or cherry-pick its `prepare`,
  `bank` and `strict_bank` stages; use R3's shifted banks.
- Retrain the reliability model and reselect the fusion hyperparameters on strict train and
  policy_val with Normal + real low light / occlusion; everything else unchanged.
- **The report must state**: (1) Track B's shifts are no longer unseen; (2) Track B was **decided
  after seeing Track A's dev_test results**, so dev_test is reused and Track B's conclusions are
  exploratory and secondary; (3) Track A remains the main conclusion with shifts unseen at selection.

### Step 11 · E4 · Policy integration (three levels, each adding more) — levels 1–2 code done (`--stage e4`); level 3 not implemented
- **Level 1 · Decision-level swap (about 0.5 day)**: view sequences and stop times identical to the
  v3 replay; only the **final prediction** uses the new fusion. Question: with the same observations,
  does a different fusion get more right?
- **Level 2 · In-loop swap, frozen policies (about 1.5 days)**: `OfflineEpisode(fuser=...)` feeds the
  new fusion into both the probability and entropy parts of the 531-d state and into the automatic stop
  decision. The frozen Full BC and the 4 PPO variants (3 seeds each) run as is.
  - (a) Threshold kept at 0.7. Note that geo and log-pool lower entropy overall and may stop earlier.
  - (b) Reselect the entropy threshold per fusion method on policy_val with R3's grid
    {0.3, …, 1.3}. **This only adapts the existing rule to the new entropy scale; it is not a new stop
    rule**, to stay out of R3's scope.
  - Report accuracy, views, cost, utility and termination-reason shares, plus the "state distribution
    shift": how the entropy and MSP distributions under the new fusion differ from BC's training
    distribution.
- **Level 3 · Retrained policies (optional, if compute allows)**: rebuild demonstrations on the strict
  bank with the new fusion and retrain Full BC (cheap). Retrain only the most robust PPO,
  PPO-Scratch-NoSTOP (200 updates × 256 episodes × 3 seeds), possibly via R3's `cloud/aws` flow. Report
  **separately** from level 2.
- **Outputs**: `docs/results/r1/e4_level{1,2,3}.csv`

### Step 12 · Report, freeze and hand-off (about 1.5 days) — report script done (`report_r1.py`); result write-up pending
- **What to do**
  1. `scripts/report_r1.py`: generate the compact evidence under `docs/results/r1/` from the run tree
     (CSV, JSON, sha256 of every file in `evidence.json`), formatted like
     `docs/results/r3_stopping/README.md`.
  2. `docs/r1_fusion_result.md`:
     - A. Protocol facts
     - B. Headroom
     - C. E1
     - D. E2
     - E. E3
     - F. E4
     - G. Interpretation and limitations: sample size, dev_test is a repeated benchmark, Track B's
       protocol change, no multiple-comparison correction
  3. final_test: **not run** by default. If the team decides to report it, run it once via
     `--allow-final-test` only after everything is frozen, labelled "fifth use".
  4. Update the README workstream section. Open a PR to `develop`.

---

## 5. Running on the machine that holds the v3 run

The v3 formal-run tree (`methodology_v3_formal_20261020`) and the renders exist only on the teammate
machine with the full data. Like R2 and R4, R1 does not copy them: the teammate runs the R1 scripts
there and sends back `docs/results/r1/`. All R1 code is written and tested on synthetic data; the real
runs need **two hand-offs**, because the pre-registration requires the headroom conclusion to be recorded
before anything reads `dev_test`.

| Hand-off | Runs | Touches dev_test? | Then, on the R1 side |
|---|---|---|---|
| 1 | Step 1 sanity, Step 2 headroom, quality bank, `run_r1.py --stage reliability`, `--stage select` | No (the quality bank reads dev_test renders but no labels or results) | read the gate and the headroom; record the headroom call in `docs/r1_fusion.md`; team sign-off |
| 2 | `run_r1.py --stage evaluate` (E1–E4), `report_r1.py` | Yes, after the freeze | write `docs/r1_fusion_result.md` |

### 5.1 What the machine needs

The completed v3 tree, unchanged, and the renders its banks reference. Paths relative to the tree, as in
`artifacts:` of `configs/r1_fusion.yaml`:

| Path | Content | Used by |
|---|---|---|
| `recognizer/best.pt`, `recognizer/calibration.json` | production ResNet18, temperature 1.330 | Step 1; energy scores |
| `bank/` | production feature bank (1,980 groups, no final test) | every step |
| `strict_bank/` with `fold_records.json` | strict OOF bank and fold records | Steps 1, 2, 7 |
| `oof_recognizers/fold_0..2/{best.pt,calibration.json}` | the three fold recognizers | Step 1; strict-train energy |
| `protocol/selection.json` | frozen protocol | Step 1 |
| `benchmark/episodes.jsonl`, `benchmark/selection_frozen.json` | recorded episodes; the freeze (with the BC / PPO checkpoint paths) | Steps 1, 9, 11 |
| `bc/`, `ppo/` checkpoints named in the benchmark freeze | frozen policies | E4 thresholds (select) and E4 level 2 |
| the renders under each group's `source_root` | six-view images | quality bank only |

`final_test_cache/`, `final_test/`, `analysis/` are never read; every script refuses banks or episodes with
final-test groups. If the tree or the renders moved, checkpoints are re-rooted automatically and renders
are mapped with `--root-map OLD=NEW`.

Python: the project's existing environment (numpy, PyYAML, torch, opencv). **No GPU is used** and do not
change the CUDA install. Steps 1 and 2 take under a minute; the quality bank reads 11,880 images; the
`select` stage replays every frozen policy on policy_val for every fusion method and E4 threshold, and the
evaluation stages do the same on dev_test, so allow up to about an hour on a CPU in total.

### 5.2 Run

The branch must be pushed before the teammate can fetch it.

```powershell
git fetch origin
git switch feature/r1-evidence-fusion
python -m pytest -q tests/test_r1_sanity.py tests/test_r1_headroom.py tests/test_r1_reliability.py tests/test_r1_fusion.py tests/test_r1_models.py tests/test_r1_pipeline.py tests/test_feature_bank.py tests/test_methodology_v3.py
$v3Root = 'D:/robot_rl/YCB_Camera_Demo/outputs/methodology_v3_formal_20261020'
$r1Args = @('--config', 'configs/r1_fusion.yaml', '--formal-run', $v3Root, '--output-dir', 'docs/results/r1')
```

**Hand-off 1** (nothing reads dev_test labels or results):

```powershell
# Step 1: sanity gate (exit code 1 if any check fails; sanity.json is still written).
python scripts/r1_sanity.py @r1Args
if ($LASTEXITCODE -ne 0) { Write-Warning 'R1 sanity gate did not pass; send docs/results/r1 and the console output' }

# Step 2: headroom diagnostic (Normal policy_val and strict train only); runs even if Step 1 failed.
python scripts/r1_headroom.py @r1Args
if ($LASTEXITCODE -ne 0) { throw 'R1 headroom failed' }

# Step 7 input: image-quality features of every bank view (label-free).
python scripts/r1_quality_bank.py --config configs/r1_fusion.yaml --formal-run $v3Root --output docs/results/r1/quality_bank.npz
if ($LASTEXITCODE -ne 0) { throw 'R1 quality bank failed' }

# Steps 7-8: fit the reliability models and EDL heads, then select and freeze on policy_val.
# Both refuse to run unless the Step 1 gate passed.
python scripts/run_r1.py @r1Args --stage reliability
python scripts/run_r1.py @r1Args --stage select
```

**Hand-off 2** (only after the R1 owner has recorded the headroom call and the team has signed off; same
checkout, nothing deleted from `docs/results/r1/`):

```powershell
git pull
python scripts/run_r1.py @r1Args --stage evaluate
if ($LASTEXITCODE -ne 0) { throw 'R1 evaluation failed' }
python scripts/report_r1.py --output-dir docs/results/r1
```

The scripts write only under `docs/results/r1/` and never modify the v3 tree. `select` never overwrites
an existing `selection_frozen.json`; the evaluation stages record `code_matches_freeze`, which is `false`
if R1 code changed between the hand-offs.

### 5.3 What to send back and how it is judged

After each hand-off send back the whole `docs/results/r1/` folder (a few MB at most: summaries, small
model files, the quality bank; no images), either as files or committed to the branch, plus the console
output and `git rev-parse HEAD`.

`sanity.json` and `headroom.json` record `inputs.matches_v3_record`, which must be `true` for both banks
(production `f268201d…`, strict `8ae62e62…`); `sanity.json` also hashes the episodes (`ef2c567a…`) and the
freeze (`8c1eae23…`) of `docs/results/methodology_v3/evidence.json`.

| Check (`sanity.json` → `checks.*`) | Passes when | If it fails |
|---|---|---|
| `logit_recovery` | `max_abs_diff` ≤ 1e-4 for `production` (non-train groups) and every `fold_k`, `argmax_agreement` = 1 | Energy scores and EDL heads cannot be computed from the banks; check the temperature and checkpoint first, otherwise logits must be re-extracted from images |
| `frozen_backbone` | every `checkpoints.fold_k_vs_production.differing_tensors` = 0 and `embeddings.max_abs_diff` ≤ 1e-4 | **Decides Step 7.** If the backbones differ (e.g. BN statistics updated during head training), new heads (Mahalanobis, EDL) must not be trained on cached embeddings alone; the plan is revised |
| `fixed_sequence` | for `val` and `test`, `published.passed` and `benchmark.mismatches` = 0 (cost within 1e-6) | The offline replay differs from v3; stop and diagnose before any experiment |
| `refusion` | `prediction_mismatches` = 0 and `max_abs_diff` ≤ 1e-6 | E4 level 1 cannot re-fuse the recorded episodes as is |

`passed: true` at the top level means Step 1 is complete; `run_r1.py` refuses every stage otherwise.

**Revision 2026-11-23 (first run on the real v3 tree, before any selection).** Three checks were scoped
or toleranced too tightly for the real data; nothing else changed. (1) The production bank's 1,440
train groups hold v3's out-of-fold probabilities, so the production head cannot reproduce them (its
non-train rows match to 1.9e-7); the production check now covers non-train groups only. (2) The fold
backbones are bit-identical to production, but the two banks' train embeddings differ by up to 3.7e-5
(58% of groups bit-identical, relative gap ≤ 0.3%), consistent with GPU nondeterminism; `embedding_atol`
went from 1e-5 to 1e-4. (3) Replayed fixed-sequence episodes match the recorded ones in views,
predictions, probabilities and termination, but normalized cost differs by up to 1.2e-7 on macOS
arm64 (NumPy 2.5.5); the same replay on the Windows recording machine (NumPy 2.2.6) matched exactly
(commit b2a566f), so the gap is cross-platform floating-point noise. The hard-coded 1e-9 became
`cost_atol: 1e-6`.

Step 2 has no pass/fail: `headroom.json` → `decision.outcome` (`accuracy_lead`, `borderline`,
`reliability_lead`) and the interval of the policy_val gap are read by the R1 owner, who records the call in
`docs/r1_fusion.md` before hand-off 2. After hand-off 1, also check `reliability_model.json` (CV log loss and
chosen L2 per model) and `selection_frozen.json` (selected settings, C3 score, E4 thresholds). After hand-off
2, `README.md` (from `report_r1.py`) summarizes C1–C3 and the Track B triggers.

---

## 6. Schedule (one person full time, about 3–4 weeks)

| Week | Steps | Milestone |
|---|---|---|
| 1 | Steps 0–4 | baseline reproduced; headroom gate decided; design doc and pre-registration committed |
| 2 | Steps 5–8 | E1 done; fusion module and reliability model done; `selection_frozen.json` written |
| 3 | Steps 9–11 (levels 1, 2) | E2, E3, E4 levels 1 and 2 done |
| 4 | Step 11 (level 3, optional), Step 12 | report and PR; interfaces handed to R3, R4 |

**Minimum viable version if time runs short**: Steps 0–2 and 4–6, plus `quality_prob` from Step 7
(prob features only), then Steps 8, 9, 10 (Track A only) and Step 11 level 1. This version needs no
raw images and runs entirely on a CPU.

---

## 7. Interfaces with other directions (for integration)

- **To R3**: `EvidenceState` (per-view posteriors, reliability, fused posterior, uncertainty dict).
  R3's `signals_from_fused` reads `per_view_probs` directly instead of inverting the mean. E1's AUROC
  and AURC tables can serve as R3's basis for choosing risk signals.
- **To R4**: `fused_probs` (more reliable class probabilities) for computing confusable class pairs.
- **In integration ablations**: R1's switch is `fuser="mean"` versus `fuser=<selected method>`.
  Everything else (view policy, stop rule, R2's reachability mask and cost) stays fixed.

---

## 8. Pitfall checklist (check at the end of every step)

- [ ] Did any selection or tuning use dev_test or final_test?
- [ ] Do the reliability-model and EDL training labels come from strict OOF, not from the production
      head's in-sample outputs?
- [ ] Is the automatic stop off in E2? Do all methods see **exactly the same** view sequences?
- [ ] With the new code's default arguments, is the v3 replay bit-for-bit unchanged (`pytest` passes)?
- [ ] Are Track B conclusions reported separately from Track A?
- [ ] Do main conclusions come only from pre-registered comparisons, with everything else marked
      descriptive?
- [ ] Is ECE always backed by NLL and Brier in the report?
- [ ] If quality-aware wins, do the Q-img and Q-prob ablations rule out "confidence-weighted in a
      different form"?

---

## 9. References (as in the PDF)

- Guo et al., ICML 2017 — temperature scaling. E1's calibration baseline.
- Sensoy et al., NeurIPS 2018 — EDL. The optional evidential head and vacuity.
- Han et al., TPAMI 2023 — Trusted Multi-View Classification. The reduced Dempster rule used by the
  `evidential` fusion.
- Fan et al., CVPR 2024 — Evidential Active Recognition. Related work for E4 and integration.

Sources of the additional E1 metrics:
- Liu et al., NeurIPS 2020, *Energy-based Out-of-distribution Detection* — energy score.
- Lee et al., NeurIPS 2018, *A Simple Unified Framework for Detecting Out-of-Distribution Samples and
  Adversarial Attacks* — Mahalanobis distance.
- Sun et al., ICML 2022, *Out-of-Distribution Detection with Deep Nearest Neighbors* — kNN distance
  (optional).
- Granese et al., NeurIPS 2021, *DOCTOR: A Simple Method for Detecting Misclassification Errors* —
  Gini score (optional).
- Geifman, Uziel & El-Yaniv, ICLR 2019, *Bias-Reduced Uncertainty Estimation for Deep Neural
  Classifiers* — AURC and E-AURC.
- Ovadia et al., NeurIPS 2019, *Can You Trust Your Model's Uncertainty? Evaluating Predictive
  Uncertainty Under Dataset Shift* — calibration and uncertainty under shift.
- Lakshminarayanan et al., NeurIPS 2017, *Deep Ensembles* / Depeweg et al., ICML 2018 — the
  decomposition total entropy = expected entropy + mutual information (MI); R1 treats views as
  ensemble members.
