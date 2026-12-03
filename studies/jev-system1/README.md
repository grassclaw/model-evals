# Study 01 -- TypeSafe Jev (System 1) vs. Deterministic Classical Baseline

**Task:** Binary prompt-injection detection (`deepset/prompt-injections`, `CC BY 4.0`)  
**Target model:** `jev-1.14.0` (`POST https://api.typesafe.ai/v1/systemone`, closed hosted API)  
**Baseline comparator:** `tfidf-logreg-l2` (pure Python stdlib word 1--2 + char 3--5 TF-IDF with L2 logistic regression and 5-fold out-of-fold temperature calibration)  
**Evaluation design:** `N = 116` held-out items × `k = 5` identical repeats (`580` total invocations per model)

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

### Live Jev (`jev-1.14.0`)

Source artifact: [results/jev_summary.json](./results/jev_summary.json).

- **Status:** `Not run (awaiting personal TYPESAFE_API_KEY)`. No placeholder or inferred scores are shown.
- **Estimated run cost:** `116` items × `5` repeats = `580` calls; at ~`350` input tokens/call (~`203k` tokens total) and `$0.042 / 1M` input tokens, the entire 5-repeat held-out study costs under `$0.01`.

To execute the live run and automatically update both summary JSONs and obsidian-grid SVG charts:

```bash
export TYPESAFE_API_KEY="your-personal-key"
make fetch
make jev
```

To run the exact same four-axis protocol against a **local open-weight `jaredpalmer/kev` server** (Apache-2.0, Apple Silicon MLX or CUDA, drop-in `/v1/systemone` API, zero API cost):

```bash
# In another terminal, serve Kev-4B locally on port 8009 (see github.com/jaredpalmer/kev)
python3 -m evals.cli run-jev \
  --study studies/jev-system1 \
  --endpoint http://127.0.0.1:8009/v1/systemone \
  --model jaredpalmer/kev-4b@v1.0 \
  --output-name kev-4b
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
