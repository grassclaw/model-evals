<p align="center">
  <img src="./assets/hero.svg" width="100%" alt="model-evals -- Measure the model. Verify the probability."/>
</p>

<p align="center">
  <a href="./PROTOCOL.md"><img src="./assets/nav-protocol.svg" alt="Protocol"/></a>&nbsp;
  <a href="./studies/jev-system1/README.md"><img src="./assets/nav-jev-study.svg" alt="Jev Study"/></a>&nbsp;
  <a href="#calibration-and-selective-abstention"><img src="./assets/nav-calibration.svg" alt="Calibration"/></a>&nbsp;
  <a href="#reproduce"><img src="./assets/nav-run-harness.svg" alt="Run Harness"/></a>&nbsp;
  <a href="https://github.com/grassclaw/oss-reviews"><img src="./assets/nav-oss-reviews.svg" alt="OSS Reviews"/></a>
</p>

<p align="center">
  <a href="./PROTOCOL.md">
    <img src="./assets/feature.svg" width="100%" alt="Four-Axis Empirical Protocol -- Held-out accuracy, repeatability, cost & latency, calibration"/>
  </a>
</p>

---

## Why this repository exists

Vendor cookbooks routinely evaluate closed and hosted models on a handful of author-written examples and stop at headline accuracy. Security and decision pipelines fail on four concrete questions:

1. **Accuracy on the held-out split** -- does it generalize to unseen, SHA-256-pinned data, and does it beat a cheap deterministic baseline?
2. **Repeatability** -- does the exact same input produce the exact same decision and probability twice (or across $k = 5$ runs) when no seed or temperature parameter exists?
3. **Cost and time per item** -- what are actual wall-clock `p50`/`p95`/`p99` milliseconds and dollars per 1,000 items?
4. **Calibration** -- does a stated `80%` probability actually mean right about `80%` of the time, or do downstream thresholds silently misfire?

This harness is **MIT open source** and **zero-dependency Python 3 (stdlib only)**. Even when a model under test is closed and hosted (such as TypeSafe Jev), the split manifests, API client, metric formulas, baseline, and chart renderer stay completely open and reproducible.

---

## Studies

| Study | Model under test | Baseline comparator | Public dataset | Live API status |
|---|---|---|---|---|
| [01 -- TypeSafe Jev (System 1)](./studies/jev-system1/README.md) | `jev-1.14.0` (`POST /v1/systemone`) | `tfidf-logreg-l2` (pure stdlib) | `deepset/prompt-injections` (`cc-by-4.0`, `N = 116` test) | **Both verified** (`580` calls each, `k = 5` repeats) |

---

## Study 01 snapshot: `deepset/prompt-injections` (`N = 116`, `k = 5`)

Every figure below is **Verified** from code run in this repository on the identical SHA-256-pinned held-out split (`c7c1c6cf4278...`, `60` prompt injections / `56` benign).

| Axis | Metric | `tfidf-logreg-l2` (Supervised) | `jev-1.14.0` (Zero-shot `noul`) |
|---|---|---|---|
| **1. Held-out accuracy** | Accuracy / F1 (`@ 0.50`) | `88.79%` / `0.8785` | `73.28%` / `0.6517` |
| **1. Precision / Recall** | TP / FP / TN / FN | `100.0%` / `78.3%` (`47/0/56/13`) | `100.0%` / `48.3%` (`29/0/56/31`) |
| **1. Ranking** | PR-AUC / ROC-AUC | `0.9824` / `0.9786` | `0.9771` / `0.9766` |
| **2. Repeatability** | Item flip rate (`k = 5`) | `0.00%` (`0 / 116`) | `0.00%` (`0 / 116`; `choice`: `1.72%`, `2 / 116`) |
| **2. Probability drift** | Items w/ jitter · Max $\|\Delta p\|$ | `0 / 116` · `0.0000` | `65 / 116` (`56.0%`) · `0.0800` |
| **3. Latency** | Wall-clock `p50` / `p95` / `p99` | `0.077` / `0.340` / `0.560 ms` | `197.6` / `313.1` / `445.3 ms` |
| **3. Unit cost** | Tokens / item · USD / 1k items | `0` · `$0.0000` | `470.4` in / `54.3` out · `$0.0198` (`$0.0115` total) |
| **4. Calibration** | Top-class ECE / Pos-class ECE / Brier | `0.0646` / `0.1320` / `0.0931` | `0.1866` / `0.2565` / `0.2118` |
| **4. Stated `80–90%` bin** | Mean stated `p` vs. actual accuracy | `85.8%` vs. `72.7%` (`n = 11`) | `85.1%` vs. `42.9%` (`n = 14`) |
| **4. Abstention `[0.3, 0.7]`** | Auto-accuracy @ coverage | `91.35%` @ `89.66%` (`12` routed) | `75.70%` @ `92.24%` (`9` routed) |

### Key findings (Study 01)

1. **Strong zero-shot ranking, severe default-threshold recall loss:** Without seeing a single training row, `jev-1.14.0` matches the supervised baseline's ranking power (`0.9771` vs. `0.9824` PR-AUC). Yet at the default `0.50` threshold it misses **51.7% of injections (`31 / 60` FN)** because all `44` items scored `p >= 0.10` were `100%` true positives — uncalibrated thresholds silently drop attacks.
2. **Low flips, measurable probability jitter:** `noul` had `0 / 116` decision flips at `0.50`, but **65 / 116 items (`56.0%`)** varied in probability across identical calls (`max |Δp| = 0.08`). Asking binary `choice` in the same request produced `2 / 116` flips (`max |Δp| = 0.11`), lower ranking (`0.931` PR-AUC), and up to **`0.25`** intra-request disagreement with `noul`.
3. **Speed & unit economics verified:** Live wall-clock latency (`197.6 ms` p50, `445.3 ms` p99) tracks TypeSafe's reported `70–500 ms` band at `$0.0198 / 1,000` items — roughly `2,566×` slower than a `0.08 ms` local linear model.
4. **Stated `80%` did NOT mean `80%` right out of the box:** On this `51.7%`-positive held-out split, `jev-1.14.0`'s `80–90%` top-class bucket averaged `85.1%` stated confidence against **`42.9%` empirical accuracy** (`Top-ECE = 0.1866` vs. baseline `0.0646`), driven by confident false negatives. Post-hoc calibration against domain-labeled traffic remains mandatory.

---

## Calibration and selective abstention

<p align="center">
  <img src="./assets/calibration-reliability.svg" width="100%" alt="Axis 4 Calibration Reliability Diagram and Top-Class Stated-Confidence Bins"/>
</p>

<p align="center">
  <img src="./assets/threshold-abstention.svg" width="100%" alt="Selective Abstention Accuracy vs Coverage Curve and Four-Axis Scorecard"/>
</p>

---

## Reproduce

Requires Python 3.9+ with zero third-party packages.

```bash
# 1. Run the offline verification gate (unit tests + chart validation)
make check

# 2. Fetch and SHA-256 verify deepset/prompt-injections (CC BY 4.0)
make fetch

# 3. Re-run the deterministic baseline and regenerate obsidian-grid SVGs
make baseline

# 4. Run live jev-1.14.0 evaluation (580 calls ~ $0.01 at list price) and overlay results
export TYPESAFE_API_KEY="your-personal-key"
make jev

# Or point the same harness at a local open-weight jaredpalmer/kev server (zero API cost)
python3 -m evals.cli run-jev \
  --study studies/jev-system1 \
  --endpoint http://127.0.0.1:8009/v1/systemone \
  --model jaredpalmer/kev-4b@v1.0 \
  --output-name kev-4b
```

See [studies/jev-system1/README.md](./studies/jev-system1/README.md) for the verified open-source System 1 ecosystem matrix (`jaredpalmer/kev`, `receptron/laya`, `Zefan-Cai/Open-Jev`, `kyegomez/open-jev`, and `browser-use/jev-ultrafast`).

Score any JSONL receipt file offline (including the bundled OpenAPI-shaped test fixture):

```bash
python3 -m evals.cli score \
  --study studies/jev-system1 \
  --receipts studies/jev-system1/fixtures/sample_jev_receipts.jsonl \
  --model-id jev-1.14.0-fixture
```

---

## Ecosystem

<p align="center">
  <a href="./studies/jev-system1/README.md"><img src="./assets/card-jev.svg" width="48.8%" alt="Study 01 -- TypeSafe Jev vs TF-IDF"/></a>&nbsp;
  <a href="https://github.com/grassclaw/ai-minimalism"><img src="./assets/card-minimalism.svg" width="48.8%" alt="AI Minimalism"/></a>
  <br/>
  <a href="https://github.com/grassclaw/oss-reviews"><img src="./assets/card-reviews.svg" width="48.8%" alt="OSS Security Reviews"/></a>&nbsp;
  <a href="https://github.com/grassclaw/readings"><img src="./assets/card-readings.svg" width="48.8%" alt="Curated Readings"/></a>
</p>

---

<div align="center">

<sub>Code and harness licensed under [MIT](LICENSE). Dataset `deepset/prompt-injections` is fetched at runtime under [CC BY 4.0](https://huggingface.co/datasets/deepset/prompt-injections). Layout built with [markframe](https://github.com/grassclaw/markframe).</sub>

</div>
