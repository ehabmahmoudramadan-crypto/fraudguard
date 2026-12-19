/**
 * Per-transaction explanations.
 *
 * Logistic regression has exact contributions: coefficient times standardised
 * value. Tree ensembles do not, so contributions are estimated by sampling
 * Shapley values: for a number of random feature orderings, add features one at
 * a time and record how much the prediction moves. That is the same idea
 * KernelSHAP and TreeSHAP approximate, done here with permutation sampling so
 * it works for any model behind a predict function.
 */

import { mulberry32 } from './rng';

export interface Contribution {
  feature: number;
  value: number;
  baseline: number;
}

export function sampledShapley(
  predict: (x: number[]) => number,
  x: number[],
  baseline: number[],
  permutations = 48,
  seed = 3,
): number[] {
  const rng = mulberry32(seed);
  const d = x.length;
  const totals = new Array(d).fill(0);

  for (let p = 0; p < permutations; p++) {
    const order = Array.from({ length: d }, (_, i) => i);
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    const current = [...baseline];
    let previous = predict(current);
    for (const feature of order) {
      current[feature] = x[feature];
      const next = predict(current);
      totals[feature] += next - previous;
      previous = next;
    }
  }

  return totals.map((value) => value / permutations);
}

/** Exact contributions for a linear model: weight times the standardised deviation. */
export function linearContributions(weights: number[], x: number[], baseline: number[]): number[] {
  return x.map((value, j) => weights[j] * (value - baseline[j]));
}
