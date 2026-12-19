/**
 * Reproducible training and evaluation run.
 *
 *   npm run eval
 *
 * Same generator, same models and same metrics as the browser console, so the
 * numbers in research/results.json and in the Research tab agree by
 * construction.
 */

import { writeFileSync, mkdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

import { FRAUD_RATE, ROWS, generateTransactions, splitTransactions } from '../src/engine/data';
import { ALGORITHMS, IMBALANCE, runMatrix, trainPipeline, scoreRows, evaluate, permutationImportance } from '../src/engine/pipeline';
import { FEATURES } from '../src/engine/data';

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, '..');

const rows = generateTransactions();
const { train, test } = splitTransactions(rows);
const frauds = rows.filter((row) => row.isFraud === 1).length;

console.log(`transactions ${rows.length}  fraud ${frauds} (${((frauds / rows.length) * 100).toFixed(2)}%)  target rate ${(FRAUD_RATE * 100).toFixed(2)}%`);
console.log(`train ${train.length}  test ${test.length}  test fraud ${test.filter((r) => r.isFraud === 1).length}`);

const started = Date.now();
const matrix = runMatrix(train, test);
console.log(`matrix built in ${Date.now() - started} ms`);

const header = ['algorithm', 'imbalance', 'prec', 'recall', 'f1', 'PR-AUC', 'ROC-AUC', 'cost', 'trainMs'];
console.log('\n' + header.map((h) => h.padEnd(12)).join(''));
for (const row of matrix.rows) {
  console.log(
    [
      row.algorithm.padEnd(12),
      row.imbalance.padEnd(12),
      row.precision.toFixed(3).padEnd(12),
      row.recall.toFixed(3).padEnd(12),
      row.f1.toFixed(3).padEnd(12),
      row.averagePrecision.toFixed(3).padEnd(12),
      row.rocAuc.toFixed(3).padEnd(12),
      row.cost.toFixed(0).padEnd(12),
      String(row.trainMs).padEnd(12),
    ].join(''),
  );
}
console.log(`\nisolation forest (unsupervised, top 2% flagged): precision ${matrix.isolation.precision.toFixed(3)}  recall ${matrix.isolation.recall.toFixed(3)}`);

const best = matrix.rows.reduce((a, b) => (b.averagePrecision > a.averagePrecision ? b : a), matrix.rows[0]);
const pipeline = trainPipeline(train, best.algorithm, best.imbalance);
const scores = scoreRows(pipeline, test);
const evaluation = evaluate(scores, test, evaluationThreshold(scores));
const importance = permutationImportance(pipeline, test);

function evaluationThreshold(s: Float64Array): number {
  return evaluate(s, test, 0.5).recommended.threshold;
}

console.log(`\nbest by PR-AUC: ${best.algorithm} + ${best.imbalance} (${best.averagePrecision.toFixed(3)})`);
console.log(`at the cost-minimising threshold ${evaluationThreshold(scores).toFixed(2)}: precision ${evaluation.confusion.precision.toFixed(3)} recall ${evaluation.confusion.recall.toFixed(3)} cost $${evaluation.cost.toFixed(0)}`);

console.log('\npermutation importance (drop in PR-AUC when shuffled)');
importance
  .map((value, i) => ({ feature: FEATURES[i].label, value }))
  .sort((a, b) => b.value - a.value)
  .forEach((row) => console.log(`  ${row.feature.padEnd(16)} ${row.value.toFixed(4)}`));

const payload = {
  generatedAt: new Date().toISOString(),
  rows: rows.length,
  fraudRate: frauds / rows.length,
  targetFraudRate: FRAUD_RATE,
  train: train.length,
  test: test.length,
  testFrauds: test.filter((row) => row.isFraud === 1).length,
  matrix: matrix.rows,
  isolation: matrix.isolation,
  best: {
    algorithm: best.algorithm,
    imbalance: best.imbalance,
    threshold: evaluationThreshold(scores),
    precision: evaluation.confusion.precision,
    recall: evaluation.confusion.recall,
    cost: evaluation.cost,
    averagePrecision: evaluation.averagePrecision,
  },
  importance: importance.map((value, i) => ({ feature: FEATURES[i].id, label: FEATURES[i].label, value })),
};

mkdirSync(join(root, 'research'), { recursive: true });
writeFileSync(join(root, 'research', 'results.json'), JSON.stringify(payload, null, 2) + '\n');
console.log('\nwrote research/results.json');
