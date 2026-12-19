/**
 * Training and evaluation pipeline.
 *
 * One place that knows how to turn transactions into a trained model, how to
 * score a set, how to measure it, and how to run the full algorithm x imbalance
 * matrix the Research tab displays.
 */

import { Transaction, featureMatrix } from './data';
import {
  TrainedModel,
  trainForest,
  trainGbm,
  trainIsolationForest,
  trainLogistic,
  trainTree,
  standardise,
  smote,
  IsolationModel,
} from './models';
import { Confusion, averagePrecision, bestThreshold, confusion, costCurve, rocAuc, CostPoint } from './metrics';
import { mulberry32 } from './rng';

export type Algorithm = 'logistic' | 'tree' | 'forest' | 'gbm';
export type Imbalance = 'none' | 'weights' | 'smote';

export const ALGORITHMS: Array<{ id: Algorithm; label: string; blurb: string }> = [
  { id: 'logistic', label: 'Logistic regression', blurb: 'Linear in the features, calibrated by construction, easiest to explain.' },
  { id: 'tree', label: 'Decision tree', blurb: 'One interpretable tree. Learns thresholds, overfits quickly without a depth limit.' },
  { id: 'forest', label: 'Random forest', blurb: 'Bagged trees with feature subsampling. Strong on tabular data, harder to read.' },
  { id: 'gbm', label: 'Gradient boosting', blurb: 'Boosted shallow trees on logistic loss. Usually the best ranking here.' },
];

export const IMBALANCE: Array<{ id: Imbalance; label: string; blurb: string }> = [
  { id: 'none', label: 'None', blurb: 'Train on the raw class distribution and let the threshold do the work.' },
  { id: 'weights', label: 'Class weights', blurb: 'Weight the positive class so the loss treats a missed fraud as expensive.' },
  { id: 'smote', label: 'SMOTE', blurb: 'Interpolate synthetic frauds between nearest minority neighbours before training.' },
];

export interface TrainedPipeline {
  algorithm: Algorithm;
  imbalance: Imbalance;
  model: TrainedModel;
  mean: number[];
  std: number[];
  trainMs: number;
  positives: number;
  rows: number;
  /** Platt scaling fitted on a held-out slice: calibrated = sigmoid(a * logit(p) + b). */
  calibration: { a: number; b: number };
}

function logit(p: number): number {
  const clipped = Math.min(1 - 1e-6, Math.max(1e-6, p));
  return Math.log(clipped / (1 - clipped));
}

function fitPlatt(raw: number[], labels: number[]): { a: number; b: number } {
  let a = 1;
  let b = 0;
  for (let iteration = 0; iteration < 300; iteration++) {
    let gradA = 0;
    let gradB = 0;
    for (let i = 0; i < raw.length; i++) {
      const p = 1 / (1 + Math.exp(-(a * raw[i] + b)));
      const error = p - labels[i];
      gradA += error * raw[i];
      gradB += error;
    }
    a -= 0.08 * (gradA / raw.length);
    b -= 0.08 * (gradB / raw.length);
  }
  return { a, b };
}

function classWeights(labels: number[]): number[] {
  const positives = labels.filter((label) => label === 1).length;
  const negatives = labels.length - positives;
  const weight = positives > 0 ? negatives / positives : 1;
  return labels.map((label) => (label === 1 ? weight : 1));
}

export function trainPipeline(train: Transaction[], algorithm: Algorithm, imbalance: Imbalance): TrainedPipeline {
  const started = performance.now();
  // Hold out a slice for probability calibration. Class weighting and SMOTE both
  // distort the output scale, so raw scores are not probabilities until this is
  // fitted; without it every flagged case reads as 99 or 100.
  const calibrationRows = train.filter((_, index) => index % 7 === 0);
  const fitRows = train.filter((_, index) => index % 7 !== 0);

  const rawX = featureMatrix(fitRows);
  const labels = fitRows.map((row) => row.isFraud);
  const { X: scaled, mean, std } = standardise(rawX);

  let X = scaled;
  let y = labels;
  let weights = imbalance === 'weights' ? classWeights(labels) : new Array(labels.length).fill(1);

  if (imbalance === 'smote') {
    const balanced = smote(scaled, labels);
    X = balanced.X;
    y = balanced.y;
    weights = new Array(y.length).fill(1);
  }

  let model: TrainedModel;
  switch (algorithm) {
    case 'logistic':
      model = trainLogistic(X, y, { iterations: 500 });
      break;
    case 'tree':
      model = trainTree(X, y, weights, { maxDepth: 7, minSamplesLeaf: 14 });
      break;
    case 'forest':
      model = trainForest(X, y, weights, { trees: 30, maxDepth: 7, minSamplesLeaf: 14, featureSubset: 3 });
      break;
    case 'gbm':
      model = trainGbm(X, y, weights, { trees: 35, learningRate: 0.16, maxDepth: 3, minSamplesLeaf: 16 });
      break;
  }

  const calibrationRaw = calibrationRows.map((row) => {
    const x = featureMatrix([row])[0].map((value, j) => (value - mean[j]) / std[j]);
    return logit(model.predictOne(x));
  });
  const calibration = fitPlatt(
    calibrationRaw,
    calibrationRows.map((row) => row.isFraud),
  );

  return {
    algorithm,
    imbalance,
    model,
    mean,
    std,
    trainMs: Math.round(performance.now() - started),
    positives: labels.filter((label) => label === 1).length,
    rows: labels.length,
    calibration,
  };
}

export function scoreRows(pipeline: TrainedPipeline, rows: Transaction[]): Float64Array {
  const X = featureMatrix(rows).map((row) => row.map((value, j) => (value - pipeline.mean[j]) / pipeline.std[j]));
  const raw = pipeline.model.predict(X);
  const { a, b } = pipeline.calibration;
  return Float64Array.from(raw, (p) => 1 / (1 + Math.exp(-(a * logit(p) + b))));
}

export interface Evaluation {
  confusion: Confusion;
  averagePrecision: number;
  rocAuc: number;
  cost: number;
  curve: CostPoint[];
  recommended: CostPoint;
  flaggedRate: number;
}

export function evaluate(
  scores: Float64Array,
  rows: Transaction[],
  threshold: number,
  reviewCost = 4,
): Evaluation {
  const labels = rows.map((row) => row.isFraud);
  const amounts = rows.map((row) => row.amount);
  const curve = costCurve(scores, labels, amounts, reviewCost);
  const recommended = bestThreshold(curve);
  const at = confusion(scores, labels, threshold);
  let cost = 0;
  for (let i = 0; i < labels.length; i++) {
    const predicted = scores[i] >= threshold ? 1 : 0;
    if (predicted === 1 && labels[i] === 0) cost += reviewCost;
    if (predicted === 0 && labels[i] === 1) cost += amounts[i];
  }
  return {
    confusion: at,
    averagePrecision: averagePrecision(scores, labels),
    rocAuc: rocAuc(scores, labels),
    cost,
    curve,
    recommended,
    flaggedRate: (at.tp + at.fp) / Math.max(1, labels.length),
  };
}

/** Permutation importance: how much ranking quality drops when a feature is shuffled. */
export function permutationImportance(pipeline: TrainedPipeline, rows: Transaction[], sample = 1200): number[] {
  const subset = rows.slice(0, sample);
  const labels = subset.map((row) => row.isFraud);
  const base = averagePrecision(scoreRows(pipeline, subset), labels);
  const X = featureMatrix(subset);
  const dims = X[0].length;
  const rng = mulberry32(17);
  const out: number[] = [];

  for (let j = 0; j < dims; j++) {
    const column = X.map((row) => row[j]);
    for (let i = column.length - 1; i > 0; i--) {
      const k = Math.floor(rng() * (i + 1));
      [column[i], column[k]] = [column[k], column[i]];
    }
    const scaled = X.map((row, i) => row.map((value, d) => (d === j ? (column[i] - pipeline.mean[d]) / pipeline.std[d] : (value - pipeline.mean[d]) / pipeline.std[d])));
    const raw = pipeline.model.predict(scaled);
    const calibrated = Float64Array.from(raw, (p) => 1 / (1 + Math.exp(-(pipeline.calibration.a * logit(p) + pipeline.calibration.b))));
    const score = averagePrecision(calibrated, labels);
    out.push(Math.max(0, base - score));
  }
  return out;
}

export interface MatrixRow {
  algorithm: Algorithm;
  imbalance: Imbalance;
  precision: number;
  recall: number;
  f1: number;
  averagePrecision: number;
  rocAuc: number;
  cost: number;
  trainMs: number;
  atRecommended: number;
}

export interface MatrixResult {
  rows: MatrixRow[];
  isolation: { precision: number; recall: number; flaggedRate: number };
}

function recommendedThreshold(scores: Float64Array, rows: Transaction[]): number {
  const labels = rows.map((row) => row.isFraud);
  const amounts = rows.map((row) => row.amount);
  return bestThreshold(costCurve(scores, labels, amounts)).threshold;
}

/** Every algorithm against every imbalance strategy, each scored at its cost-minimising threshold. */
export function runMatrix(
  train: Transaction[],
  test: Transaction[],
  onProgress?: (done: number, total: number) => void,
): MatrixResult {
  const rows: MatrixRow[] = [];
  const total = ALGORITHMS.length * IMBALANCE.length + 1;
  let done = 0;

  for (const algorithm of ALGORITHMS) {
    for (const imbalance of IMBALANCE) {
      const pipeline = trainPipeline(train, algorithm.id, imbalance.id);
      const scores = scoreRows(pipeline, test);
      const threshold = recommendedThreshold(scores, test);
      const evaluation = evaluate(scores, test, threshold);
      rows.push({
        algorithm: algorithm.id,
        imbalance: imbalance.id,
        precision: evaluation.confusion.precision,
        recall: evaluation.confusion.recall,
        f1: evaluation.confusion.f1,
        averagePrecision: evaluation.averagePrecision,
        rocAuc: evaluation.rocAuc,
        cost: evaluation.cost,
        trainMs: pipeline.trainMs,
        atRecommended: threshold,
      });
      done++;
      onProgress?.(done, total);
    }
  }

  const { X: scaled, mean, std } = standardise(featureMatrix(train));
  const isolation: IsolationModel = trainIsolationForest(scaled);
  const testX = featureMatrix(test).map((row) => row.map((value, j) => (value - mean[j]) / std[j]));
  const isolationScores = Float64Array.from(testX.map((row) => isolation.score(row)));
  const labels = test.map((row) => row.isFraud);
  const sorted = Array.from(isolationScores).sort((a, b) => b - a);
  const cut = sorted[Math.floor(sorted.length * 0.02)] ?? 0.5;
  const isolationConfusion = confusion(isolationScores, labels, cut);
  onProgress?.(total, total);

  return {
    rows,
    isolation: {
      precision: isolationConfusion.precision,
      recall: isolationConfusion.recall,
      flaggedRate: (isolationConfusion.tp + isolationConfusion.fp) / Math.max(1, labels.length),
    },
  };
}
