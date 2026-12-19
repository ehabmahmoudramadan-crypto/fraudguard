/**
 * A synthetic transaction stream.
 *
 * The generator is deliberately transparent: legitimate and fraudulent rows are
 * drawn from two different distributions, the fraud rate is stated in the
 * interface, and the seed is fixed so the numbers in the Research tab are
 * reproducible. This is not a real card network's data and the app never
 * pretends it is.
 */

import { CATEGORIES } from '../data/merchants';
import { gaussian, lognormal, mulberry32, pick, poisson, Rng, shuffle } from './rng';

export interface Transaction {
  id: string;
  ts: number;
  amount: number;
  hour: number;
  cardPresent: number;
  foreign: number;
  distanceKm: number;
  velocity1h: number;
  accountAgeDays: number;
  merchantRisk: number;
  newDevice: number;
  attempts: number;
  emailRisk: number;
  category: string;
  merchant: string;
  isFraud: number;
}

export const FEATURES = [
  { id: 'amount', label: 'Amount', hint: 'Transaction value in dollars, log-scaled for the model.' },
  { id: 'hour', label: 'Hour', hint: 'Local hour of the transaction, 0-23.' },
  { id: 'cardPresent', label: 'Card present', hint: '1 when the physical card was used at a terminal.' },
  { id: 'foreign', label: 'Foreign', hint: '1 when the transaction country differs from the card country.' },
  { id: 'distanceKm', label: 'Distance', hint: 'Kilometres between the merchant and the cardholder home address.' },
  { id: 'velocity1h', label: 'Velocity 1h', hint: 'Transactions on the same card in the previous hour.' },
  { id: 'accountAgeDays', label: 'Account age', hint: 'Days since the card was issued.' },
  { id: 'merchantRisk', label: 'Merchant risk', hint: 'Category prior: digital goods and electronics rank higher than pharmacy.' },
  { id: 'newDevice', label: 'New device', hint: '1 when the device has not been seen on this account before.' },
  { id: 'attempts', label: 'Attempts', hint: 'Attempts on this card in the last 24 hours.' },
  { id: 'emailRisk', label: 'Email risk', hint: 'Risk of the email domain on the account (disposable, recently registered).' },
  { id: 'hourNight', label: 'Night', hint: '1 between 23:00 and 05:00.' },
] as const;

export type FeatureId = (typeof FEATURES)[number]['id'];

export const FRAUD_RATE = 0.015;
export const ROWS = 16000;

function nightWeight(hour: number): number {
  // traffic peaks in the evening, fraud skews to the small hours
  const day = Math.sin(((hour - 5) / 24) * Math.PI * 2) * 0.5 + 0.5;
  return 0.35 + day;
}

function hourOf(rng: Rng, risky: number): number {
  const weights = Array.from({ length: 24 }, (_, hour) => {
    const day = nightWeight(hour);
    return 0.3 + day * (1 - risky * 0.8) + (1 - day) * risky * 1.6;
  });
  const total = weights.reduce((sum, value) => sum + value, 0);
  let ticket = rng() * total;
  for (let hour = 0; hour < 24; hour++) {
    ticket -= weights[hour];
    if (ticket <= 0) return hour;
  }
  return 12;
}

function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-z));
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/**
 * Features are drawn from one population with a shared latent "riskiness", so
 * the two classes overlap heavily. Labels then come from a probabilistic model
 * over those features, which is why no single column separates fraud from
 * legitimate traffic and why the models disagree at the margin.
 */
function row(rng: Rng, index: number): Transaction {
  const risky = Math.pow(rng(), 2.1);
  const category = pick(rng, CATEGORIES.slice(0, 3).concat(risky < 0.4 ? CATEGORIES.slice(3) : []));
  const amount = Math.min(9000, Math.round(lognormal(rng, 3.7 + 0.4 * risky, 0.85) * 100) / 100);
  const hour = hourOf(rng, risky);
  const distanceKm = Math.round(lognormal(rng, 2.1 + 1.1 * risky, 0.85) * 10) / 10;
  const velocity1h = poisson(rng, 1.1 + 3.1 * risky);
  const accountAgeDays = Math.max(1, Math.round(lognormal(rng, 6.9 - 1.5 * risky, 0.8)));
  const attempts = 1 + poisson(rng, 0.08 + 1.15 * risky);
  const emailRisk = clamp(0.05 + 0.5 * risky + 0.18 * gaussian(rng), 0, 1);
  const cardPresent = rng() < 0.82 - 0.4 * risky ? 1 : 0;
  const foreign = rng() < 0.03 + 0.22 * risky ? 1 : 0;
  const newDevice = rng() < 0.05 + 0.33 * risky ? 1 : 0;

  return {
    id: `TX-${String(940000 + index).padStart(6, '0')}`,
    ts: Date.UTC(2026, 11, 18, 22, 0) - Math.floor(rng() * 36 * 60 * 60 * 1000),
    amount,
    hour,
    cardPresent,
    foreign,
    distanceKm,
    velocity1h,
    accountAgeDays,
    merchantRisk: Math.round(category.risk * 100) / 100,
    newDevice,
    attempts,
    emailRisk: Math.round(emailRisk * 100) / 100,
    category: category.label,
    merchant: pick(rng, category.merchants),
    isFraud: 0,
  };
}

/**
 * Weights of the data-generating process, one per feature in FEATURES order.
 * They are the "true" effects the models have to rediscover from the data.
 */
const TRUE_WEIGHTS = [0.95, 0.35, -0.85, 0.9, 0.7, 0.95, -0.75, 0.8, 1.0, 0.8, 0.95, 0.7];
const NOISE_SD = 0.95;

export function generateTransactions(seed = 20261219, rows = ROWS): Transaction[] {
  const rng = mulberry32(seed);
  const draft: Transaction[] = [];
  for (let i = 0; i < rows; i++) draft.push(row(rng, i));

  // Two passes: build the feature matrix, standardise it, then draw labels from
  // a logistic model over those standardised features plus noise. That keeps the
  // classes heavily overlapping instead of separable by a single column.
  const rawX = draft.map(vector);
  const dims = rawX[0].length;
  const mean = new Array(dims).fill(0);
  for (const row of rawX) for (let j = 0; j < dims; j++) mean[j] += row[j] / rawX.length;
  const std = new Array(dims).fill(0);
  for (const row of rawX) for (let j = 0; j < dims; j++) std[j] += (row[j] - mean[j]) ** 2 / rawX.length;
  for (let j = 0; j < dims; j++) std[j] = Math.sqrt(std[j]) || 1;

  const logits = rawX.map((row) => {
    let z = 0;
    for (let j = 0; j < dims; j++) z += TRUE_WEIGHTS[j] * ((row[j] - mean[j]) / std[j]);
    return z + NOISE_SD * gaussian(rng);
  });

  let low = -20;
  let high = 5;
  for (let step = 0; step < 60; step++) {
    const mid = (low + high) / 2;
    const average = logits.reduce((sum, z) => sum + sigmoid(z + mid), 0) / logits.length;
    if (average > FRAUD_RATE) high = mid;
    else low = mid;
  }
  const intercept = (low + high) / 2;

  return draft
    .map((tx, i) => ({ ...tx, isFraud: rng() < sigmoid(logits[i] + intercept) ? 1 : 0 }))
    .sort((a, b) => b.ts - a.ts);
}

/** Feature vector in the order of FEATURES. */
export function vector(tx: Transaction): number[] {
  return [
    Math.log1p(tx.amount),
    tx.hour,
    tx.cardPresent,
    tx.foreign,
    Math.log1p(tx.distanceKm),
    tx.velocity1h,
    Math.log1p(tx.accountAgeDays),
    tx.merchantRisk,
    tx.newDevice,
    tx.attempts,
    tx.emailRisk,
    tx.hour >= 23 || tx.hour <= 5 ? 1 : 0,
  ];
}

export function featureMatrix(rows: Transaction[]): number[][] {
  return rows.map(vector);
}

export interface Split {
  train: Transaction[];
  test: Transaction[];
}

/** Stratified split so the test set keeps the same fraud rate as the stream. */
export function splitTransactions(rows: Transaction[], testFraction = 0.25, seed = 7): Split {
  const rng = mulberry32(seed);
  const fraud = shuffle(rng, rows.filter((row) => row.isFraud === 1));
  const legit = shuffle(rng, rows.filter((row) => row.isFraud === 0));
  const fraudTest = Math.round(fraud.length * testFraction);
  const legitTest = Math.round(legit.length * testFraction);
  return {
    test: [...fraud.slice(0, fraudTest), ...legit.slice(0, legitTest)].sort((a, b) => b.ts - a.ts),
    train: [...fraud.slice(fraudTest), ...legit.slice(legitTest)].sort((a, b) => b.ts - a.ts),
  };
}
