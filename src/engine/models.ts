/**
 * Models, implemented here rather than imported.
 *
 *   logistic     L2-regularised logistic regression, trained with gradient descent
 *   tree         CART classification tree with weighted Gini impurity
 *   forest       bagged trees with per-split feature subsampling
 *   gbm          gradient boosted trees on logistic loss (Newton leaf values)
 *   isolation    isolation forest, unsupervised, for anomaly detection
 *
 * Every model exposes the same predict interface so the evaluation harness and
 * the explanation code do not need to know which one they are holding.
 */

import { mulberry32, Rng } from './rng';

export interface TrainedModel {
  name: string;
  predictOne(x: number[]): number;
  predict(X: number[][]): Float64Array;
}

function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

export function standardise(X: number[][]): { X: number[][]; mean: number[]; std: number[] } {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  const mean = new Array(d).fill(0);
  for (const row of X) for (let j = 0; j < d; j++) mean[j] += row[j] / n;
  const std = new Array(d).fill(0);
  for (const row of X) for (let j = 0; j < d; j++) std[j] += (row[j] - mean[j]) ** 2 / n;
  for (let j = 0; j < d; j++) std[j] = Math.sqrt(std[j]) || 1;
  const out = X.map((row) => row.map((value, j) => (value - mean[j]) / std[j]));
  return { X: out, mean, std };
}

/* ------------------------------------------------------------------ */
/* Logistic regression                                                 */
/* ------------------------------------------------------------------ */

export interface LogisticOptions {
  iterations?: number;
  learningRate?: number;
  l2?: number;
  classWeight?: number;
}

export interface LogisticModel extends TrainedModel {
  weights: number[];
  bias: number;
}

export function trainLogistic(
  X: number[][],
  y: number[],
  options: LogisticOptions = {},
): LogisticModel {
  const iterations = options.iterations ?? 400;
  const learningRate = options.learningRate ?? 0.35;
  const l2 = options.l2 ?? 0.002;
  const positiveWeight = options.classWeight ?? 1;
  const d = X[0].length;
  const n = X.length;
  const weights = new Array(d).fill(0);
  let bias = 0;

  const totalWeight = y.reduce((sum, label) => sum + (label === 1 ? positiveWeight : 1), 0);

  for (let iteration = 0; iteration < iterations; iteration++) {
    const gradW = new Array(d).fill(0);
    let gradB = 0;
    for (let i = 0; i < n; i++) {
      let z = bias;
      for (let j = 0; j < d; j++) z += weights[j] * X[i][j];
      const p = sigmoid(z);
      const w = (y[i] === 1 ? positiveWeight : 1) / totalWeight;
      const error = (p - y[i]) * w * n;
      for (let j = 0; j < d; j++) gradW[j] += error * X[i][j];
      gradB += error;
    }
    for (let j = 0; j < d; j++) weights[j] -= learningRate * (gradW[j] / n + l2 * weights[j]);
    bias -= learningRate * (gradB / n);
  }

  return {
    name: 'Logistic regression',
    weights,
    bias,
    predictOne(x: number[]) {
      let z = bias;
      for (let j = 0; j < weights.length; j++) z += weights[j] * x[j];
      return sigmoid(z);
    },
    predict(X: number[][]) {
      return Float64Array.from(X.map((row) => this.predictOne(row)));
    },
  };
}

/* ------------------------------------------------------------------ */
/* Trees                                                               */
/* ------------------------------------------------------------------ */

interface TreeNode {
  leaf: boolean;
  value: number;
  feature?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

interface TreeOptions {
  maxDepth?: number;
  minSamplesLeaf?: number;
  featureSubset?: number;
  rng?: Rng;
  /** Regression trees (used by boosting) minimise variance instead of Gini. */
  regression?: boolean;
}

function gini(positive: number, total: number, weight: number): number {
  if (total <= 0) return 0;
  const p = positive / total;
  return weight * 2 * p * (1 - p);
}

function buildTree(
  X: number[][],
  y: number[],
  weights: number[],
  indices: number[],
  depth: number,
  options: TreeOptions,
): TreeNode {
  const maxDepth = options.maxDepth ?? 6;
  const minLeaf = options.minSamplesLeaf ?? 8;
  const d = X[0].length;

  let positive = 0;
  let totalWeight = 0;
  let sumY = 0;
  for (const i of indices) {
    positive += weights[i] * y[i];
    totalWeight += weights[i];
    sumY += y[i];
  }
  const rate = totalWeight > 0 ? positive / totalWeight : 0;

  if (depth >= maxDepth || indices.length < minLeaf * 2) {
    return { leaf: true, value: options.regression ? sumY / Math.max(1, indices.length) : rate };
  }

  const parentImpurity = gini(positive, totalWeight, totalWeight);
  let best: { feature: number; threshold: number; gain: number } | null = null;

  const featureCount = options.featureSubset ?? d;
  const features: number[] = [];
  if (featureCount >= d) {
    for (let j = 0; j < d; j++) features.push(j);
  } else {
    const rng = options.rng ?? Math.random;
    const pool = Array.from({ length: d }, (_, j) => j);
    for (let k = 0; k < featureCount; k++) {
      const at = Math.floor((rng as () => number)() * pool.length);
      features.push(pool.splice(at, 1)[0]);
    }
  }

  for (const feature of features) {
    const values = indices.map((i) => X[i][feature]).sort((a, b) => a - b);
    const candidates = 8;
    for (let c = 1; c <= candidates; c++) {
      const at = Math.floor((values.length * c) / (candidates + 1));
      const threshold = values[at];
      if (threshold === undefined) continue;
      let leftPos = 0;
      let leftWeight = 0;
      let rightPos = 0;
      let rightWeight = 0;
      for (const i of indices) {
        if (X[i][feature] <= threshold) {
          leftPos += weights[i] * y[i];
          leftWeight += weights[i];
        } else {
          rightPos += weights[i] * y[i];
          rightWeight += weights[i];
        }
      }
      if (leftWeight < minLeaf || rightWeight < minLeaf) continue;

      let gain: number;
      if (options.regression) {
        const meanLeft = leftPos / leftWeight;
        const meanRight = rightPos / rightWeight;
        gain = meanLeft * meanLeft * leftWeight + meanRight * meanRight * rightWeight;
      } else {
        gain = parentImpurity - gini(leftPos, leftWeight, leftWeight) - gini(rightPos, rightWeight, rightWeight);
      }
      if (!best || gain > best.gain) best = { feature, threshold, gain };
    }
  }

  if (!best || best.gain <= 1e-9) {
    return { leaf: true, value: options.regression ? sumY / Math.max(1, indices.length) : rate };
  }

  const left: number[] = [];
  const right: number[] = [];
  for (const i of indices) (X[i][best.feature] <= best.threshold ? left : right).push(i);

  return {
    leaf: false,
    value: options.regression ? sumY / Math.max(1, indices.length) : rate,
    feature: best.feature,
    threshold: best.threshold,
    left: buildTree(X, y, weights, left, depth + 1, options),
    right: buildTree(X, y, weights, right, depth + 1, options),
  };
}

function treeValue(node: TreeNode, x: number[]): number {
  let current = node;
  while (!current.leaf) {
    current = x[current.feature!] <= current.threshold! ? current.left! : current.right!;
  }
  return current.value;
}

export interface TreeModel extends TrainedModel {
  root: TreeNode;
}

export function trainTree(X: number[][], y: number[], weights: number[], options: TreeOptions = {}): TreeModel {
  const indices = X.map((_, i) => i);
  const root = buildTree(X, y, weights, indices, 0, options);
  return {
    name: 'Decision tree',
    root,
    predictOne(x: number[]) {
      return treeValue(root, x);
    },
    predict(X: number[][]) {
      return Float64Array.from(X.map((row) => treeValue(root, row)));
    },
  };
}

export interface ForestOptions extends TreeOptions {
  trees?: number;
}

export function trainForest(X: number[][], y: number[], weights: number[], options: ForestOptions = {}): TrainedModel {
  const treeCount = options.trees ?? 40;
  const rng = mulberry32(4242);
  const roots: TreeNode[] = [];
  const n = X.length;

  for (let t = 0; t < treeCount; t++) {
    const indices: number[] = [];
    for (let i = 0; i < n; i++) indices.push(Math.floor(rng() * n));
    roots.push(
      buildTree(X, y, weights, indices, 0, {
        maxDepth: options.maxDepth ?? 8,
        minSamplesLeaf: options.minSamplesLeaf ?? 6,
        featureSubset: options.featureSubset ?? Math.max(2, Math.round(Math.sqrt(X[0].length))),
        rng,
      }),
    );
  }

  return {
    name: 'Random forest',
    predictOne(x: number[]) {
      let sum = 0;
      for (const root of roots) sum += treeValue(root, x);
      return sum / roots.length;
    },
    predict(X: number[][]) {
      return Float64Array.from(X.map((row) => this.predictOne(row)));
    },
  };
}

/* ------------------------------------------------------------------ */
/* Gradient boosting                                                   */
/* ------------------------------------------------------------------ */

export interface GbmOptions {
  trees?: number;
  learningRate?: number;
  maxDepth?: number;
  minSamplesLeaf?: number;
}

export function trainGbm(X: number[][], y: number[], weights: number[], options: GbmOptions = {}): TrainedModel {
  const treeCount = options.trees ?? 70;
  const learningRate = options.learningRate ?? 0.12;
  const n = X.length;
  const positives = y.reduce((sum, label) => sum + label, 0);
  const base = Math.log((positives + 0.5) / (n - positives + 0.5));

  const scores = new Array(n).fill(base);
  const trees: TreeNode[] = [];
  const indices = X.map((_, i) => i);

  for (let t = 0; t < treeCount; t++) {
    const gradients = new Array(n);
    const hessians = new Array(n);
    for (let i = 0; i < n; i++) {
      const p = sigmoid(scores[i]);
      gradients[i] = weights[i] * (y[i] - p);
      hessians[i] = Math.max(1e-6, weights[i] * p * (1 - p));
    }
    // Stochastic boosting: each tree sees a random 60% of the rows.
    const sampleRng = mulberry32(1000 + t);
    const sample = indices.filter(() => sampleRng() < 0.6);
    const tree = buildTree(X, gradients, hessians, sample, 0, {
      maxDepth: options.maxDepth ?? 3,
      minSamplesLeaf: options.minSamplesLeaf ?? 10,
      regression: true,
    });

    // One pass to find which leaf each row lands in, then Newton-correct it.
    const leafStats = new Map<TreeNode, { g: number; h: number }>();
    for (let i = 0; i < n; i++) {
      let node = tree;
      while (!node.leaf) node = X[i][node.feature!] <= node.threshold! ? node.left! : node.right!;
      const stat = leafStats.get(node) ?? { g: 0, h: 0 };
      stat.g += gradients[i];
      stat.h += hessians[i];
      leafStats.set(node, stat);
    }
    for (const [leaf, stat] of leafStats) leaf.value = stat.g / Math.max(1e-6, stat.h);

    for (let i = 0; i < n; i++) scores[i] += learningRate * treeValue(tree, X[i]);
    trees.push(tree);
  }

  return {
    name: 'Gradient boosting',
    predictOne(x: number[]) {
      let score = base;
      for (const tree of trees) score += learningRate * treeValue(tree, x);
      return sigmoid(score);
    },
    predict(X: number[][]) {
      return Float64Array.from(X.map((row) => this.predictOne(row)));
    },
  };
}

/* ------------------------------------------------------------------ */
/* Isolation forest                                                    */
/* ------------------------------------------------------------------ */

interface IsolationNode {
  leaf: boolean;
  size: number;
  feature?: number;
  threshold?: number;
  left?: IsolationNode;
  right?: IsolationNode;
}

function harmonic(n: number): number {
  if (n <= 1) return 0;
  return 2 * (Math.log(n - 1) + 0.5772156649) - (2 * (n - 1)) / n;
}

function buildIsolation(X: number[][], indices: number[], depth: number, limit: number, rng: Rng): IsolationNode {
  if (depth >= limit || indices.length <= 1) return { leaf: true, size: indices.length };
  const d = X[0].length;
  const feature = Math.floor(rng() * d);
  let min = Infinity;
  let max = -Infinity;
  for (const i of indices) {
    min = Math.min(min, X[i][feature]);
    max = Math.max(max, X[i][feature]);
  }
  if (min === max) return { leaf: true, size: indices.length };
  const threshold = min + rng() * (max - min);
  const left: number[] = [];
  const right: number[] = [];
  for (const i of indices) (X[i][feature] < threshold ? left : right).push(i);
  return {
    leaf: false,
    size: indices.length,
    feature,
    threshold,
    left: buildIsolation(X, left, depth + 1, limit, rng),
    right: buildIsolation(X, right, depth + 1, limit, rng),
  };
}

function pathLength(node: IsolationNode, x: number[], depth = 0): number {
  if (node.leaf) return depth + harmonic(node.size);
  return pathLength(x[node.feature!] < node.threshold! ? node.left! : node.right!, x, depth + 1);
}

export interface IsolationModel {
  score(x: number[]): number;
}

export function trainIsolationForest(X: number[][], options: { trees?: number; sample?: number } = {}): IsolationModel {
  const treeCount = options.trees ?? 60;
  const sampleSize = Math.min(options.sample ?? 256, X.length);
  const limit = Math.ceil(Math.log2(Math.max(2, sampleSize)));
  const rng = mulberry32(99);
  const trees: IsolationNode[] = [];

  for (let t = 0; t < treeCount; t++) {
    const indices: number[] = [];
    for (let i = 0; i < sampleSize; i++) indices.push(Math.floor(rng() * X.length));
    trees.push(buildIsolation(X, indices, 0, limit, rng));
  }
  const normaliser = harmonic(sampleSize);

  return {
    score(x: number[]) {
      let total = 0;
      for (const tree of trees) total += pathLength(tree, x);
      const expected = total / trees.length;
      const score = Math.pow(2, -expected / Math.max(1e-6, normaliser));
      return Math.min(1, Math.max(0, score));
    },
  };
}

/* ------------------------------------------------------------------ */
/* SMOTE                                                               */
/* ------------------------------------------------------------------ */

/** Synthetic minority over-sampling: interpolate between a minority row and its k nearest minority neighbours. */
export function smote(
  X: number[][],
  y: number[],
  k = 5,
  seed = 11,
  maxRatio = 0.2,
): { X: number[][]; y: number[] } {
  const rng = mulberry32(seed);
  const minority = X.filter((_, i) => y[i] === 1);
  const majorityCount = y.length - minority.length;
  // Oversample towards a partial ratio rather than a 1:1 balance: a full
  // balance triples the training set for little extra signal.
  const needed = Math.max(0, Math.round(majorityCount * maxRatio) - minority.length);
  if (minority.length < 2 || needed <= 0) return { X, y };

  const distances = (a: number[], b: number[]) => a.reduce((sum, value, j) => sum + (value - b[j]) ** 2, 0);
  const neighbours = minority.map((point) =>
    minority
      .map((other, index) => ({ index, distance: distances(point, other) }))
      .filter((entry) => entry.distance > 0)
      .sort((a, b) => a.distance - b.distance)
      .slice(0, k)
      .map((entry) => entry.index),
  );

  const syntheticX: number[][] = [];
  const syntheticY: number[] = [];
  for (let i = 0; i < needed; i++) {
    const base = Math.floor(rng() * minority.length);
    const options = neighbours[base];
    if (!options.length) continue;
    const partner = minority[options[Math.floor(rng() * options.length)]];
    const gap = rng();
    syntheticX.push(minority[base].map((value, j) => value + gap * (partner[j] - value)));
    syntheticY.push(1);
  }
  return { X: [...X, ...syntheticX], y: [...y, ...syntheticY] };
}
