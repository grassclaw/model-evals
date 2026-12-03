#!/usr/bin/env node
/**
 * Optional local ONNX runner for @receptron/laya (convaiinnovations/laya, Apache-2.0).
 * Writes raw JSONL receipts compatible with `python3 -m evals.cli score`.
 *
 * Usage:
 *   npm install @receptron/laya
 *   node studies/jev-system1/runners/run_laya.mjs --study studies/jev-system1
 */

import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";

function parseArgs(argv) {
  const out = {
    study: "studies/jev-system1",
    repeats: null,
    limit: null,
    outputName: "laya",
    modelDir: null,
  };
  for (let i = 2; i < argv.length; i++) {
    const k = argv[i];
    if (k === "--study") out.study = argv[++i];
    else if (k === "--repeats") out.repeats = Number(argv[++i]);
    else if (k === "--limit") out.limit = Number(argv[++i]);
    else if (k === "--output-name") out.outputName = argv[++i];
    else if (k === "--model-dir") out.modelDir = argv[++i];
  }
  return out;
}

const args = parseArgs(process.argv);
const layaPkg = process.env.LAYA_PKG || "@receptron/laya";
const { Laya } = await import(layaPkg);

const studyDir = path.resolve(args.study);
const cfg = JSON.parse(fs.readFileSync(path.join(studyDir, "config.json"), "utf8"));
const testPath = path.join(studyDir, "data", `${cfg.dataset.test_split}.jsonl`);
let testRows = fs
  .readFileSync(testPath, "utf8")
  .split("\n")
  .filter(Boolean)
  .map((line) => JSON.parse(line));
if (args.limit !== null) testRows = testRows.slice(0, args.limit);

const repeats = args.repeats ?? cfg.evaluation.repeats;
const posLabel = Number(cfg.dataset.positive_label);
const questions = cfg.jev.questions;

console.log(`Loading Laya ONNX model (${args.modelDir || process.env.LAYA_CACHE || "~/.cache/receptron-laya"})...`);
const tLoad0 = performance.now();
const laya = await Laya.load(args.modelDir ? { modelDir: args.modelDir } : {});
const loadMs = performance.now() - tLoad0;
console.log(`Loaded Laya in ${loadMs.toFixed(0)} ms (max_len=${laya.config.max_len}, head_max_len=${laya.config.head_max_len})`);

// One untimed warm-up call so cold ONNX graph initialization does not skew p95/p99
await laya.systemOne("Warm-up input text.", questions);

const receipts = [];
const totalCalls = repeats * testRows.length;
let done = 0;

for (let rep = 1; rep <= repeats; rep++) {
  for (const row of testRows) {
    const t0 = performance.now();
    const res = await laya.systemOne(row.text, questions);
    const elapsedMs = performance.now() - t0;

    const noulProb = Number(res.answers.prompt_injection.noul);
    const choiceAns = res.answers.classification;
    const choiceProbPos = Number(choiceAns.probabilities.injection);

    receipts.push({
      item_id: row.id,
      repeat: rep,
      label: Number(row.label) === posLabel ? 1 : 0,
      prob_positive: Number(noulProb.toFixed(8)),
      noul_prob: Number(noulProb.toFixed(8)),
      choice_prob_positive: Number(choiceProbPos.toFixed(8)),
      choice_confidence_reported: Number(choiceAns.confidence.toFixed(8)),
      choice_answer_confidence: Number(choiceAns.answer_confidence.toFixed(8)),
      latency_ms: Number(elapsedMs.toFixed(3)),
      input_tokens: Number(res.usage.input_tokens ?? 0),
      output_tokens: Number(res.usage.output_tokens ?? 0),
    });
    done += 1;
    if (done % 50 === 0 || done === totalCalls) {
      console.log(`  progress: ${done}/${totalCalls} calls`);
    }
  }
}

await laya.close();

receipts.sort((a, b) => (a.item_id < b.item_id ? -1 : a.item_id > b.item_id ? 1 : a.repeat - b.repeat));
const rawPath = path.join(studyDir, "results", `${args.outputName}_raw.jsonl`);
fs.mkdirSync(path.dirname(rawPath), { recursive: true });
fs.writeFileSync(rawPath, receipts.map((r) => JSON.stringify(r)).join("\n") + "\n", "utf8");
console.log(`Wrote ${receipts.length} Laya receipts to ${rawPath}`);
