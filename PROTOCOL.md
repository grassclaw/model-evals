# Four-Axis Model Evaluation Protocol

Every study in `grassclaw/model-evals` evaluates models on the same four empirical axes.
The goal is operational readiness for security and decision pipelines, not leaderboard
marketing copy.

Every reported figure carries an epistemic tag:

- **Verified** -- produced by running code in this repository against a checksum-pinned
  dataset split (with command, model ID, and receipt recorded).
- **Reported** -- stated by a named primary or secondary source fetched on the study date.
- **Inferred** -- an engineering conclusion drawn from verified and reported evidence.
- **Not run (why)** -- legal verdict whenever a live API run has not yet been executed.
  Placeholder or estimated metrics are never substituted for live measurements.

---

## Axis 1 -- Held-out accuracy

Models are evaluated strictly on an unseen, SHA-256-pinned test split. Thresholds and any
post-hoc calibrators are tuned exclusively on the training split.

For binary tasks with ground truth $y_i \in \{0, 1\}$ and mean predicted probability
$\bar{p}_i \in [0, 1]$ across repeats (decision $\hat{y}_i = \mathbb{1}[\bar{p}_i \ge 0.5]$):

- **Accuracy**, **Precision**, **Recall**, **F1**
- **PR-AUC** (average precision across probability thresholds, important under class
  imbalance) and **ROC-AUC**
- **Confusion matrix** (`TP`, `FP`, `TN`, `FN`)

Every hosted or neural model is evaluated alongside a cheap, deterministic classical
baseline (zero-dependency TF-IDF + L2-regularized logistic regression) on the identical
held-out split to test whether the model earns its operational dependency.

---

## Axis 2 -- Repeatability (test-retest determinism)

Each held-out item $i$ is evaluated $k$ times ($k = 5$ default) with byte-identical inputs
and a **pinned versioned model ID** (moving aliases such as `jev-latest` are refused by
default).

- **Item flip rate**: fraction of items whose binary decisions $\hat{y}_{i,1}, \dots,
  \hat{y}_{i,k}$ are not identical across all $k$ repeats.
- **Pairwise agreement**: fraction of unordered repeat pairs $(r, s)$ that agree on the
  binary decision, averaged across items.
- **Mean / Max probability drift**: $\max_{r,s} |p_{i,r} - p_{i,s}|$ summarized by mean
  and worst-case maximum across the held-out set.
- **Boundary-band flip rate**: flip rate restricted to items whose mean probability sits
  inside the configured abstention band $[t_{\text{low}}, t_{\text{high}}]$ (default
  $[0.30, 0.70]$), where small probability jitter flips automated actions.

---

## Axis 3 -- Cost and latency per item

Recorded per live API call or local inference invocation:

- **Wall-clock latency**: `p50`, `p95`, `p99`, and `mean` milliseconds measured with
  `time.perf_counter()` around each single-item call.
- **Token usage**: mean and total `usage.input_tokens` (billable) and `usage.output_tokens`
  (currently free on TypeSafe Jev).
- **Unit economics**: exact USD per 1,000 items computed from billed tokens at the pinned
  list price recorded in `config.json` (plus marginal API cost `$0.00` for local baselines).

---

## Axis 4 -- Calibration ("does stated 80% mean right ~80% of the time?")

Probability outputs are useful for automated routing only when stated probabilities match
empirical accuracy.

### Probability vs. TypeSafe `confidence`

Verified from TypeSafe's `confidence.md` and OpenAPI 3.1.0 schema:

- A **`noul`** answer (`{type: "noul", noul: p}`) returns $p = P(y = 1 \mid x)$ directly.
- A **`choice`** answer (`{type: "choice", choice, confidence, probabilities}`) returns
  both the full distribution `probabilities` and a rescaled spread statistic
  $\text{confidence} = (p_{\max} - \frac{1}{n}) / (1 - \frac{1}{n})$.

Calibration **must** be measured against raw predicted probability ($p$ for `noul`, or
`probabilities[positive_class]` / $p_{\max}$ for `choice`), **not** the rescaled
`confidence` statistic (for 2 options, `confidence = 0.50` corresponds to $p_{\max} = 0.75$).

### Metrics

Let predicted confidence for item $i$ be $\hat{c}_i = \max(\bar{p}_i, 1 - \bar{p}_i) \in
[0.5, 1.0]$ (for top-class calibration) or $\bar{p}_i \in [0, 1]$ (for positive-class
calibration, partitioned into $M = 10$ uniform bins $B_1, \dots, B_M$):

- **Expected Calibration Error (ECE)**:
  $$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$
- **Maximum Calibration Error (MCE)**:
  $$\text{MCE} = \max_{m : |B_m| > 0} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$
- **Brier score** (strictly proper scoring rule):
  $$\text{Brier} = \frac{1}{N} \sum_{i=1}^{N} (\bar{p}_i - y_i)^2$$
- **Reliability diagram**: observed positive rate vs. mean predicted probability per bin,
  rendered against the $y = x$ perfect-calibration diagonal.
- **Selective abstention**: accuracy and coverage when items in $[t_{\text{low}},
  t_{\text{high}}]$ are routed to human or System 2 review instead of acted on automatically.
