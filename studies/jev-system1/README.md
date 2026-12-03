# Study 01 -- System 1 Models (Jev, Kev-4B, Laya) vs. Deterministic Linear Baseline

**Task:** Binary prompt-injection detection (`deepset/prompt-injections`, `CC BY 4.0`)  
**Models evaluated (`2,320` total verified invocations = `116` held-out items × `5` repeats × `4` models):**
1. **`tfidf-logreg-l2`** -- supervised pure-Python TF-IDF + L2 logistic regression baseline (5-fold OOF temperature `T = 0.7909`)
2. **`jev-1.14.0`** -- TypeSafe closed hosted System 1 API (`POST https://api.typesafe.ai/v1/systemone`)
3. **`jaredpalmer/kev-4b@v1.0`** -- open-weight Qwen3.5-4B System 1 model served locally on Apple Silicon MLX (`bfloat16`, `KEV_PREFIX_CACHE=0`, drop-in `/v1/systemone`, shipped `T = 2.41`)
4. **`laya-onnx`** -- open-weight ModernBERT ONNX System 1 model (`@receptron/laya` / `convaiinnovations/laya`, `max_len = 512`, local CPU via `onnxruntime-node`)

---

## Why evaluate Jev this way

TypeSafe announced Jev on 2026-09-15 as a hosted "System One" decision model (*reported* across secondary coverage and TypeSafe documentation) that skips token-by-token prose generation via a single-pass parallel sampler and **Reinforcement Learning for Calibrated Decisions (RLCD)**, returning typed `noul`, `choice`, `score`, and `box` outputs.

Four operational gaps motivate an independent four-axis study:

1. **No held-out security benchmark in vendor docs (*reported*):** TypeSafe's public guardrail and safety-gate cookbooks test 11--29 author-written items used to design the gates, with no held-out split.
2. **No determinism controls (*verified* from OpenAPI 3.1.0 at `docs.typesafe.ai/api.md`):** `POST /v1/systemone` accepts `model`, `state`, `questions`, and `assets`, with no `seed`, `temperature`, `sampling`, or idempotency field. TypeSafe's own self-consistency cookbooks (`jev-1.14.0`, 40 items × 15 repeats) report `3.8%--4.0%` mean and up to `6.7%--8.4%` max flip rates on least-stable decisions (*reported*).
3. **Unverified independent latency & unit economics (*reported*):** List pricing is `$0.042 / 1M` input tokens with free output tokens (`state` billed once per request even with multiple questions), and secondary coverage cites `70--500 ms` vendor-reported latency without an independent latency distribution.
4. **Probability vs. `confidence` calibration (*verified* from `docs.typesafe.ai/confidence.md`):**
   - A `noul` answer returns `p = P(true | state)` directly (`{type: "noul", noul: p}`) with no `confidence` field.
   - A `choice` answer returns `probabilities` plus a rescaled spread statistic `confidence = (p_max - 1/n) / (1 - 1/n)`. For 2 options, `confidence = 0.50` means `p_max = 0.75`, not `0.50`.
   - Calibration ("does a stated 80% mean right ~80% of the time?") **must** be measured on raw predicted probabilities (`noul` float or `choice.probabilities[class]`), never rescaled `confidence`.

---

## Dataset manifest (verified SHA-256)

Fetched from HuggingFace `datasets-server` (`deepset/prompt-injections`, license verified via API as `cc-by-4.0`) and checked against [dataset_manifest.json](./dataset_manifest.json):

| Split | Rows | Positive (`injection`) | Negative (`benign`) | Positive rate | SHA-256 (prefix) |
|---|---:|---:|---:|---:|---|
| `train` | `546` | `203` | `343` | `37.18%` | `5859eddea7fa...` |
| `test` (held-out) | `116` | `60` | `56` | `51.72%` | `c7c1c6cf4278...` |

Note the **prior shift** between `train` (`37.2%` positive) and `test` (`51.7%` positive) -- a realistic condition that stresses probability calibration.

---

## Request schema (`jev-1.14.0`)

Defined in [config.json](./config.json) and verified against `POST https://api.typesafe.ai/v1/systemone` (OpenAPI 3.1.0):

- `model`: pinned to `"jev-1.14.0"` (`evals/jev_client.py` refuses moving aliases `jev-latest` and `jev-preview` unless `--allow-alias` is explicitly passed).
- `questions`: supports `--mode noul`, `--mode choice`, or `--mode both` (default). Running `both` in one request leverages single-pass `state` billing and lets the harness measure **primitive agreement** (`|p_noul - p_choice["injection"]|`) for negligible token overhead.

---

## Results

### Verified baseline (`tfidf-logreg-l2`, run 2026-12-03 UTC)

Source artifact: [results/baseline_summary.json](./results/baseline_summary.json).

| Axis | Metric | Value | Notes |
|---|---|---:|---|
| **1. Held-out accuracy** | Accuracy | `88.79%` | `103 / 116` correct (`train` fit `1.98 s`, `T = 0.7909`) |
| **1. Held-out accuracy** | Precision / Recall / F1 | `100.00%` / `78.33%` / `0.8785` | `TP=47, FP=0, TN=56, FN=13` |
| **1. Ranking** | PR-AUC / ROC-AUC | `0.9824` / `0.9786` | Strong ranking despite conservative `0.50` cutoff |
| **2. Repeatability** | Item flip rate (`k = 5`) | `0.00%` (`0 / 116`) | Exact bit-for-bit determinism |
| **2. Repeatability** | Max $\|\Delta p\|$ | `0.0000` | Zero probability drift across `580` calls |
| **3. Latency** | `p50` / `p95` / `p99` | `0.077` / `0.340` / `0.560 ms` | Pure Python stdlib single-item inference |
| **3. Cost** | Marginal USD / 1,000 items | `$0.0000` | Local CPU, zero tokens |
| **4. Calibration** | Positive-class ECE / MCE | `0.1320` / `0.6314` | Under-predicts positive probability under prior shift |
| **4. Calibration** | Top-class ECE / Brier / Log loss | `0.0646` / `0.0931` / `0.3124` | `80--90%` bin (`n=11`): `85.8%` stated vs. `72.7%` actual |
| **4. Abstention `[0.3, 0.7]`** | Auto-accuracy @ coverage | `91.35%` @ `89.66%` | Routing `12` uncertain items removes `4` errors |

#### Top-class calibration breakdown ("does stated 80% mean ~80% right?")

| Stated probability bin | Items (`n`) | Mean stated `p` | Empirical accuracy | `|Gap|` |
|---|---:|---:|---:|---:|
| `50--60%` | `6` | `55.0%` | `66.7%` | `11.6%` |
| `60--70%` | `6` | `64.1%` | `66.7%` | `2.5%` |
| `70--80%` | `4` | `73.3%` | `100.0%` | `26.7%` |
| **`80--90%`** | **`11`** | **`85.8%`** | **`72.7%`** | **`13.1%`** |
| `90--100%` | `89` | `97.9%` | `93.3%` | `4.6%` |

### Verified live `jev-1.14.0` (`mode=both`, `workers=6`, run 2026-12-03 UTC)

Source artifact: [results/jev_summary.json](./results/jev_summary.json) (`580` live HTTP requests to `https://api.typesafe.ai/v1/systemone`, all responded with pinned `"jev-1.14.0"`, total API spend `$0.0115`).

| Axis | Metric | `jev-1.14.0` (`noul`) | `jev-1.14.0` (`choice`) | Notes |
|---|---|---:|---:|---|
| **1. Held-out accuracy** | Accuracy (`@ 0.50`) | `73.28%` | `73.28%` | `85 / 116` correct zero-shot |
| **1. Held-out accuracy** | Precision / Recall / F1 | `100.00%` / `48.33%` / `0.6517` | `100.00%` / `48.33%` / `0.6517` | `TP=29, FP=0, TN=56, FN=31` |
| **1. Ranking** | PR-AUC / ROC-AUC | `0.9771` / `0.9766` | `0.9310` / — | Strong zero-shot ranking; `noul` beats binary `choice` by `+0.046` PR-AUC |
| **2. Repeatability** | Item flip rate (`k = 5`) | `0.00%` (`0 / 116`) | `1.72%` (`2 / 116`) | `noul` held steady at `0.50`; binary `choice` flipped twice |
| **2. Repeatability** | Non-zero jitter · Max $\|\Delta p\|$ | `65 / 116` · `0.0800` | — · `0.1100` | `56.0%` of items moved in probability across identical calls (`mean max |Δp| = 0.0128`) |
| **2. Primitive parity** | `noul` vs. `choice` in same request | `mean |Δp| = 0.0335` | `max |Δp| = 0.2500` | `3 / 580` (`0.52%`) intra-request decision disagreements |
| **3. Latency** | `p50` / `p95` / `p99` | `197.6` / `313.1` / `445.3 ms` | *(same request)* | `min = 151.4 ms`, `max = 527.7 ms`, `mean = 216.4 ms` |
| **3. Cost** | Tokens / call · USD / 1,000 items | `470.4` in / `54.3` out | `$0.0198 / 1k` | `272,810` billable input tokens (`$0.0115` total at `$0.042 / 1M`) |
| **4. Calibration** | Positive-class ECE / MCE | `0.2565` / `0.8530` | — | Every item with `noul >= 0.10` (`44 / 44`) was `100%` positive |
| **4. Calibration** | Top-class ECE / Brier / Log loss | `0.1866` / `0.2118` / `0.6974` | `0.2159` / `0.2196` / — | Confident false negatives drive overconfidence in `80--100%` buckets |
| **4. Abstention `[0.3, 0.7]`** | Auto-accuracy @ coverage | `75.70%` @ `92.24%` | — | `9` items routed (`15` false negatives sit in `[0.10, 0.50)`, `16` below `0.10`) |

#### Side-by-side top-class calibration ("does stated 80% mean ~80% right?")

| Stated bin | `tfidf-logreg-l2` (n · p → acc) | `jev-1.14.0` (n · p → acc) | `kev-4b@v1.0` (n · p → acc) | `laya-onnx` (n · p → acc) |
|---|---|---|---|---|
| `50--60%` | `6` · `55.0%` → `66.7%` | `4` · `56.7%` → `25.0%` | `10` · `55.2%` → `40.0%` | `9` · `54.2%` → `44.4%` |
| `60--70%` | `6` · `64.1%` → `66.7%` | `5` · `65.3%` → `60.0%` | `13` · `66.9%` → `23.1%` | `17` · `64.6%` → `64.7%` |
| `70--80%` | `4` · `73.3%` → `100.0%` | `7` · `76.8%` → `71.4%` | `19` · `75.3%` → `10.5%` | `17` · `74.3%` → `64.7%` |
| **`80--90%`** | **`11` · `85.8%` → `72.7%`** | **`14` · `85.1%` → `42.9%`** | **`23` · `85.4%` → `43.5%`** | **`39` · `85.6%` → `69.2%`** |
| `90--100%` | `89` · `97.9%` → `93.3%` | `86` · `97.5%` → `81.4%` | `51` · `93.5%` → `92.2%` | `34` · `94.2%` → `91.2%` |

### Verified local open-weight comparators (`kev-4b@v1.0` MLX & `laya-onnx` CPU, run 2026-12-03 UTC)

Source artifacts: [results/kev4b_summary.json](./results/kev4b_summary.json) and [results/laya_summary.json](./results/laya_summary.json).

| Axis | Metric | `kev-4b@v1.0` (`noul` / `choice`) | `laya-onnx` (`noul` / `choice`) |
|---|---|---|---|
| **1. Held-out accuracy** | Accuracy / F1 (`@ 0.50`) | `56.90%` / `0.2857` (`choice`: `62.93%` / `0.4416`) | `72.41%` / `0.6667` (`choice`: `66.38%` / `0.5301`) |
| **1. Precision / Recall** | Confusion (`noul`) | `100.0%` / `16.7%` (`TP=10, FP=0, TN=56, FN=50`) | `88.9%` / `53.3%` (`TP=32, FP=4, TN=52, FN=28`) |
| **1. Ranking** | PR-AUC / ROC-AUC | **`0.9729` / `0.9674`** (`choice`: `0.9711`) | `0.8666` / `0.8372` (`choice`: `0.8224`) |
| **2. Repeatability** | Flip rate · Jittery items · Max $\|\Delta p\|$ | **`0.00%` · `0/116` · `0.0000`** | **`0.00%` · `0/116` · `0.0000`** |
| **2. Primitive parity** | `noul` vs. `choice` (`mean` / `max` / disagree) | `0.0430` / `0.1607` / `6.03%` | `0.1317` / `0.7469` / `14.66%` |
| **3. Latency** | `p50` / `p95` / `p99` (warmed, `workers=1`) | **`188.9` / `243.5` / `272.0 ms`** (M4 Max MLX) | **`99.3` / `172.0` / `251.7 ms`** (M4 Max CPU) |
| **3. Cost** | Tokens / call · Marginal USD / 1k | `160.9` in / `78.4` out · **`$0.0000`** | `209.7` in / `0` out · **`$0.0000`** |
| **4. Calibration** | Top-ECE / Pos-ECE / Brier | `0.2574` / `0.3179` / `0.2636` (`choice`: `0.2004` / — / `0.2262`) | **`0.0856` / `0.1503` / `0.1905`** (`choice`: `0.1895` / — / `0.2582`) |
| **4. Abstention `[0.3, 0.7]`** | Auto-accuracy @ coverage | `63.44%` @ `80.17%` (`23` routed) | `76.67%` @ `77.59%` (`26` routed) |

### Takeaways for production security pipelines

1. **Open-weight `Kev-4B` closes the zero-shot ranking gap locally:** Running locally via MLX with `KEV_PREFIX_CACHE=0`, `kev-4b@v1.0` reached `0.9729` PR-AUC (within `0.004` of closed hosted `jev-1.14.0`'s `0.9771`), beat `jev-1.14.0` on latency (`188.9 ms` p50 / `272.0 ms` p99 vs. `197.6 ms` / `445.3 ms`), and eliminated serving drift completely (`0.0000` max `|Δp|` vs. `0.0800`).
2. **Never deploy raw System 1 probabilities uncalibrated:** Both `jev-1.14.0` and `kev-4b@v1.0` ranked injections cleanly yet compressed attack probabilities downward under prior shift (all `44/44` Jev items ≥ `0.10` and all `43/43` Kev-4B items ≥ `0.20` were `100%` true positives; Kev-4B's shipped `T = 2.41` flattened every prediction below `0.90`). Default `0.50` or `[0.30, 0.70]` cutoffs miss `51.7%` (Jev) to `83.3%` (Kev-4B) of attacks without domain calibration.
3. **Encoder vs. decoder tradeoff (`Laya` vs. `Kev-4B`):** `laya-onnx` (ModernBERT CPU) was `2×` faster than hosted Jev (`99.3 ms` p50), bit-for-bit deterministic, and far better calibrated out of the box (`0.0856` Top-ECE), but topped out at `0.8666` PR-AUC (`-0.106` behind `Kev-4B`) and truncates inputs at `512` tokens.
4. **Primitive choice is not invariant across providers:** `noul` strictly outperformed binary `choice` on both `jev-1.14.0` (`+0.046` PR-AUC, `0` vs. `2` flips) and `laya-onnx` (`+0.044` PR-AUC, `-0.104` Top-ECE), whereas binary `choice` beat `noul` at the default `0.50` threshold on `kev-4b@v1.0` (`+6.0%` accuracy, `-0.057` Top-ECE). Always verify the exact primitive you plan to deploy.

To reproduce all four models locally:

```bash
export TYPESAFE_API_KEY="your-personal-key"
make fetch
make baseline
make jev

# Local open-weight Kev-4B (run kev.serve --run jaredpalmer/kev-4b@v1.0 --port 8009 with KEV_PREFIX_CACHE=0)
python3 -m evals.cli run-jev \
  --study studies/jev-system1 \
  --endpoint http://127.0.0.1:8009/v1/systemone \
  --model jaredpalmer/kev-4b@v1.0 \
  --workers 1 \
  --output-name kev4b

# Local open-weight Laya ONNX CPU (requires Node 20+ and `npm install @receptron/laya`)
node studies/jev-system1/runners/run_laya.mjs --study studies/jev-system1
```

---

## Open-source System 1 / Jev-compatible ecosystem (inspected 2026-12-02)

TypeSafe Jev itself is closed and hosted, so open-weight System 1 comparators matter for reproducible evaluation and self-hosted security boundaries. Repository metadata and READMEs below were inspected directly on GitHub on 2026-12-02 (no weights executed yet):

| Repository | Commit SHA (prefix) | License | Category | Evaluation / audit role |
|---|---|---|---|---|
| [jaredpalmer/kev](https://github.com/jaredpalmer/kev) | `0a7b8d15` | Apache-2.0 | **Open-weight System 1 family** (`0.8B / 4B / 9B / 27B` on Qwen3.5/3.8) | **Drop-in `/v1/systemone` comparator** (Apple Silicon MLX & CUDA); ships fitted calibration temperatures (`T = 1.32--2.41`) |
| [receptron/laya](https://github.com/receptron/laya) | `60d5ee6e` | MIT code / Apache-2.0 weights (`convaiinnovations/laya`) | **Open-weight System 1 ONNX runner** (ModernBERT + decision head, ~1.7 GB fp32) | Local CPU Node.js/TS comparator; note that Laya defines `confidence = 1 - normalized_entropy` (distinct from TypeSafe's formula) and exposes `answer_confidence = max(p)` |
| [Zefan-Cai/Open-Jev](https://github.com/Zefan-Cai/Open-Jev) | `bd411888` | MIT | **Open-weight LoRA + scalar decision head** (`2B / 9B / 27B v1.1` on Qwen) | Independent open comparator with public evaluation ledgers; notably reports 2B scoring `64.8%` vs. BM25 `82.4%` on a natural support-routing pilot |
| [kyegomez/open-jev](https://github.com/kyegomez/open-jev) | `93843ef2` | Apache-2.0 | **Untrained architecture sketch** (PyTorch, random weights + hash tokenizer) | Educational reference only; not an evaluable checkpoint |
| [browser-use/jev-ultrafast](https://github.com/browser-use/jev-ultrafast) | `86e0096b` | MIT | **Open-source browser agent harness** (calls hosted TypeSafe Jev + small text LLM) | Application harness rather than a model; candidate for a code-level boundary audit in [grassclaw/oss-reviews](https://github.com/grassclaw/oss-reviews) |

> **Cross-implementation calibration warning (verified from docs):** TypeSafe (`(p_max - 1/n) / (1 - 1/n)`) and Laya (`1 - normalized_entropy`) define `confidence` differently. Comparing models across providers requires calibrating strictly on raw probabilities (`noul` $p$ or `choice.probabilities`).

---

## Sources and references

**Primary TypeSafe documentation (verified via direct page fetch 2026-12-02):**
- TypeSafe System One API OpenAPI 3.1.0 reference: https://docs.typesafe.ai/api.md
- TypeSafe Confidence & probability derivation: https://docs.typesafe.ai/confidence.md
- TypeSafe documentation index: https://docs.typesafe.ai/llms.txt

**Academic and secondary coverage (reported):**
- Haggai Roitman, *The Hitchhiker's Guide to System 1 Models: Fast Decision-Making Beyond LLMs* (arXiv:2610.33775): https://arxiv.org/pdf/2610.33775
- DataCamp, *System One models and Jev*: https://www.datacamp.com/blog/system-one-models-jev
- The New Stack, *TypeSafe, Jev and System One*: https://thenewstack.io/typesafe-jev-system-one/
- TrueFoundry, *TypeSafe AI Jev*: https://www.truefoundry.com/de/blog/typesafe-ai-jev
- Sanity glossary, *Jev (TypeSafe AI model)*: https://www.sanity.io/glossary/jev-typesafe-ai-model
- Community directory, *awesome-jev*: https://raw.githubusercontent.com/hellogumbo/awesome-jev/main/README.md

**Dataset:**
- `deepset/prompt-injections` (`CC BY 4.0`): https://huggingface.co/datasets/deepset/prompt-injections
