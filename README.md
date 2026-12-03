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
| [01 -- TypeSafe Jev (System 1)](./studies/jev-system1/README.md) | `jev-1.14.0` (`POST /v1/systemone`) | `tfidf-logreg-l2` (pure stdlib) | `deepset/prompt-injections` (`cc-by-4.0`, `N = 116` test) | **Baseline verified**; Jev `Not run` (BYO personal `TYPESAFE_API_KEY`) |

---

## Study 01 snapshot: `deepset/prompt-injections` (`N = 116`, `k = 5`)

Every figure below is tagged by epistemic source (**Verified** = computed by running code in this repo on the SHA-256-pinned split; **Reported** = vendor documentation or secondary coverage; **Not run** = no live API call executed yet).

| Axis | Metric | `tfidf-logreg-l2` (Verified) | `jev-1.14.0` |
|---|---|---|---|
| **1. Held-out accuracy** | Accuracy / F1 | `88.79%` / `0.8785` | Not run (awaiting personal `TYPESAFE_API_KEY`) |
| **1. Ranking** | PR-AUC / ROC-AUC | `0.9824` / `0.9786` | Not run |
| **1. Confusion** | TP / FP / TN / FN | `47` / `0` / `56` / `13` | Not run |
| **2. Repeatability** | Item flip rate (`k = 5`) | `0.00%` (`0 / 116`) | Not run *(vendor cookbooks report `3.8%–4.0%` mean, up to `6.7%–8.4%` max)* |
| **2. Probability drift** | Max $\|\Delta p\|$ across repeats | `0.0000` | Not run *(API exposes no seed/temperature field)* |
| **3. Latency** | Wall-clock `p50` / `p95` / `p99` | `0.077` / `0.340` / `0.560 ms` | Not run *(secondary coverage reports `70–500 ms`)* |
| **3. Unit cost** | Marginal USD / 1,000 items | `$0.0000` | Not run *(list price reported `$0.042 / 1M` input tokens, free output)* |
| **4. Calibration** | Top-class ECE / Pos-class ECE / Brier | `0.0646` / `0.1320` / `0.0931` | Not run *(tests RLCD calibration claim directly)* |
| **4. Abstention `[0.3, 0.7]`** | Auto-accuracy @ coverage | `91.35%` @ `89.66%` (`12` routed) | Not run |

> **Why the baseline matters (AI Minimalism test):** A zero-dependency linear baseline hits `100%` precision and `0.982` PR-AUC at `0.08 ms` and `$0/1k`, while exposing real prior-shift miscalibration (`train` is `37.2%` positive vs. `test` `51.7%`, leaving `13` false negatives and `72.7%` empirical accuracy inside the `80–90%` stated-confidence bin). Any hosted System 1 model must justify its latency, cost, and non-determinism against that exact bar.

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
