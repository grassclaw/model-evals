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

| Study | Models evaluated (all verified, `k = 5` repeats each) | Public dataset | Total runs |
|---|---|---|---|
| [01 -- System 1 Models vs. Linear Baseline](./studies/jev-system1/README.md) | `tfidf-logreg-l2` (linear) · `jev-1.14.0` (closed hosted) · `kev-4b@v1.0` (open Qwen3.5 MLX) · `laya-onnx` (open ModernBERT CPU) | `deepset/prompt-injections` (`cc-by-4.0`, `N = 116` test) | **`2,320` verified calls** (`580` per model) |

---

## Study 01 snapshot: 4 model classes on `deepset/prompt-injections` (`N = 116`, `k = 5`)

Every cell below is **Verified** from code run in this repository on the identical SHA-256-pinned held-out split (`c7c1c6cf4278...`, `60` prompt injections / `56` benign) with the identical `noul` + binary `choice` prompts (primary column reports `noul`).

| Axis | Metric | `tfidf-logreg-l2` (Supervised) | `jev-1.14.0` (Closed Hosted) | `kev-4b@v1.0` (Open MLX) | `laya-onnx` (Open CPU) |
|---|---|---:|---:|---:|---:|
| **1. Held-out accuracy** | Accuracy (`@ 0.50`) | **`88.79%`** | `73.28%` | `56.90%` (`choice`: `62.9%`) | `72.41%` |
| **1. Precision / Recall** | `P / R / F1` | `100% / 78.3% / 0.879` | `100% / 48.3% / 0.652` | `100% / 16.7% / 0.286` | `88.9% / 53.3% / 0.667` |
| **1. Ranking** | **PR-AUC / ROC-AUC** | **`0.9824` / `0.9786`** | **`0.9771` / `0.9766`** | **`0.9729` / `0.9674`** | `0.8666` / `0.8372` |
| **2. Repeatability** | Item flip rate (`k = 5`) | `0.00%` | `0.00%` (`choice`: `1.72%`) | `0.00%` | `0.00%` |
| **2. Probability drift** | Jittery items · Max $\|\Delta p\|$ | `0/116` · `0.0000` | **`65/116` · `0.0800`** | `0/116` · `0.0000` | `0/116` · `0.0000` |
| **3. Latency** | Wall-clock `p50` / `p99` | **`0.08` / `0.56 ms`** | `197.6` / `445.3 ms` | **`188.9` / `272.0 ms`** | **`99.3` / `251.7 ms`** |
| **3. Marginal API cost** | USD / 1,000 items | `$0.0000` | `$0.0198` | `$0.0000` (local MLX) | `$0.0000` (local CPU) |
| **4. Calibration** | Top-ECE / Pos-ECE / Brier | **`0.065` / `0.132` / `0.093`** | `0.187` / `0.257` / `0.212` | `0.257` / `0.318` / `0.264` | **`0.086` / `0.150` / `0.190`** |
| **4. Stated `80–90%` bin** | Mean stated `p` → actual | `85.8%` → `72.7%` (`n=11`) | `85.1%` → `42.9%` (`n=14`) | `85.4%` → `43.5%` (`n=23`) | `85.6%` → `69.2%` (`n=39`) |
| **4. Abstention `[0.3, 0.7]`** | Auto-accuracy @ coverage | `91.3%` @ `90%` | `75.7%` @ `92%` | `63.4%` @ `80%` | `76.7%` @ `78%` |

### Key findings (Study 01)

1. **Open-weight `Kev-4B` on a laptop matched closed `jev-1.14.0` on ranking and beat it on latency and determinism:** Running locally on Apple Silicon MLX (`$0` API cost, drop-in `/v1/systemone`), `kev-4b@v1.0` landed within `0.004` of `jev-1.14.0` on PR-AUC (`0.9729` vs. `0.9771`), ran faster (`188.9 ms` p50 / `272.0 ms` p99 vs. `197.6 ms` / `445.3 ms`), and had **`0 / 116` jittery items** vs. `jev-1.14.0`'s `65 / 116` (`max |Δp| = 0.08`).
2. **Every zero-shot System 1 model failed out-of-the-box calibration under prior shift:** Neither `jev-1.14.0` (`85.1% → 42.9%`) nor `kev-4b@v1.0` (`85.4% → 43.5%`) meant ~80% right in the `80–90%` bucket. Both compressed attack probabilities downward (all `44 / 44` Jev items ≥ `0.10` and all `43 / 43` Kev-4B items ≥ `0.20` were `100%` true positives), causing default `0.50` cutoffs to miss `51.7%` (Jev) and `83.3%` (Kev-4B) of injections.
3. **ModernBERT ONNX (`laya-onnx`) traded ranking ceiling for CPU speed and better raw calibration:** At `99.3 ms` p50 on plain CPU (`0` flips, `0.0000` drift), `laya-onnx` beat both `jev-1.14.0` and `kev-4b@v1.0` on Top-ECE (`0.086`) and default F1 (`0.667`), but hit a lower discriminative ceiling (`0.867` PR-AUC vs. `0.973–0.977`) and a hard `512`-token cap.
4. **Only the closed hosted API was non-deterministic:** All three local models (`tfidf-logreg-l2`, `kev-4b@v1.0`, `laya-onnx`) produced `0.0000` drift across `580` calls each; `jev-1.14.0` drifted on `56.0%` of items (`noul`) and flipped `2 / 116` items on binary `choice`.
5. **The AI Minimalism baseline still won every axis once `546` labels existed:** A 150-line stdlib TF-IDF linear model beat all three System 1 models on accuracy (`88.8%`), F1 (`0.879`), PR-AUC (`0.982`), Top-ECE (`0.065`), Brier (`0.093`), and latency (`0.08 ms` — `1,290×–2,566×` faster). System 1 models earn their keep in **zero-shot / cold-start** settings — and only after threshold calibration on domain traffic.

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
