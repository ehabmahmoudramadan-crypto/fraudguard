/** Classification metrics, computed directly from scores and labels. */

export interface Confusion {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  precision: number;
  recall: number;
  f1: number;
  accuracy: number;
}

export function confusion(scores: ArrayLike<number>, labels: number[], threshold: number): Confusion {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  for (let i = 0; i < labels.length; i++) {
    const predicted = scores[i] >= threshold ? 1 : 0;
    if (predicted === 1 && labels[i] === 1) tp++;
    else if (predicted === 1 && labels[i] === 0) fp++;
    else if (predicted === 0 && labels[i] === 0) tn++;
    else fn++;
  }
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  return {
    tp,
    fp,
    tn,
    fn,
    precision,
    recall,
    f1: precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0,
    accuracy: (tp + tn) / Math.max(1, labels.length),
  };
}

/** Area under the precision-recall curve, computed as average precision. */
export function averagePrecision(scores: ArrayLike<number>, labels: number[]): number {
  const pairs = Array.from(scores as ArrayLike<number>).map((score, i) => ({ score, label: labels[i] }));
  pairs.sort((a, b) => b.score - a.score);
  const positives = labels.reduce((sum, label) => sum + label, 0);
  if (positives === 0) return 0;
  let tp = 0;
  let fp = 0;
  let previousRecall = 0;
  let area = 0;
  for (const pair of pairs) {
    if (pair.label === 1) tp++;
    else fp++;
    const recall = tp / positives;
    const precision = tp / (tp + fp);
    area += (recall - previousRecall) * precision;
    previousRecall = recall;
  }
  return area;
}

/** Area under the ROC curve via the rank-sum identity. */
export function rocAuc(scores: ArrayLike<number>, labels: number[]): number {
  const pairs = Array.from(scores as ArrayLike<number>).map((score, i) => ({ score, label: labels[i] }));
  pairs.sort((a, b) => a.score - b.score);
  let rank = 1;
  let positiveRanks = 0;
  let positives = 0;
  let i = 0;
  while (i < pairs.length) {
    let j = i;
    while (j < pairs.length && pairs[j].score === pairs[i].score) j++;
    const averageRank = (rank + (rank + (j - i) - 1)) / 2;
    for (let k = i; k < j; k++) {
      if (pairs[k].label === 1) {
        positiveRanks += averageRank;
        positives++;
      }
    }
    rank += j - i;
    i = j;
  }
  const negatives = pairs.length - positives;
  if (positives === 0 || negatives === 0) return 0.5;
  return (positiveRanks - (positives * (positives + 1)) / 2) / (positives * negatives);
}

export interface CostPoint {
  threshold: number;
  cost: number;
  flagged: number;
  missed: number;
  caught: number;
}

/**
 * Cost-sensitive evaluation: a missed fraud costs the transaction amount, a
 * false alarm costs an analyst review. The cheapest threshold is the one the
 * console recommends.
 */
export function costCurve(
  scores: ArrayLike<number>,
  labels: number[],
  amounts: number[],
  reviewCost = 4,
  steps = 40,
): CostPoint[] {
  const points: CostPoint[] = [];
  for (let s = 0; s <= steps; s++) {
    const threshold = 0.02 + (0.96 * s) / steps;
    let cost = 0;
    let flagged = 0;
    let missed = 0;
    let caught = 0;
    for (let i = 0; i < labels.length; i++) {
      const predicted = scores[i] >= threshold ? 1 : 0;
      if (predicted === 1) {
        flagged++;
        if (labels[i] === 1) caught++;
        else cost += reviewCost;
      } else if (labels[i] === 1) {
        missed++;
        cost += amounts[i];
      }
    }
    points.push({ threshold, cost, flagged, missed, caught });
  }
  return points;
}

export function bestThreshold(points: CostPoint[]): CostPoint {
  return points.reduce((best, point) => (point.cost < best.cost ? point : best), points[0]);
}

export interface CalibrationBin {
  from: number;
  to: number;
  count: number;
  predicted: number;
  observed: number;
}

export function calibration(scores: ArrayLike<number>, labels: number[], bins = 8): CalibrationBin[] {
  const out: CalibrationBin[] = [];
  for (let b = 0; b < bins; b++) {
    const from = b / bins;
    const to = (b + 1) / bins;
    let count = 0;
    let predicted = 0;
    let observed = 0;
    for (let i = 0; i < labels.length; i++) {
      if (scores[i] >= from && scores[i] < to) {
        count++;
        predicted += scores[i];
        observed += labels[i];
      }
    }
    out.push({
      from,
      to,
      count,
      predicted: count ? predicted / count : 0,
      observed: count ? observed / count : 0,
    });
  }
  return out;
}
