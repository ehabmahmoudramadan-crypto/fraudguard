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
import { lognormal, mulberry32, pick, poisson, Rng, shuffle } from './rng';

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

function amount(rng: Rng, fraud: boolean): number {
  const value = fraud ? lognormal(rng, 4.75, 0.95) : lognormal(rng, 3.65, 0.85);
  return Math.min(9000, Math.round(value * 100) / 100);
}

function hourOf(rng: Rng, fraud: boolean): number {
  // fraud clusters at night, legitimate traffic during the day
  const weights = Array.from({ length: 24 }, (_, hour) => {
    const day = Math.max(0, Math.sin(((hour - 5) / 24) * Math.PI * 2) * 0.5 + 0.5);
    return fraud ? 0.35 + (1 - day) : 0.25 + day;
  });
  const total = weights.reduce((sum, value) => sum + value, 0);
  let ticket = rng() * total;
  for (let hour = 0; hour < 24; hour++) {
    ticket -= weights[hour];
    if (ticket <= 0) return hour;
  }
  return 12;
}

function row(rng: Rng, isFraud: boolean, index: number): Transaction {
  const fraud = isFraud === true;
  const category = fraud && rng() < 0.55 ? pick(rng, CATEGORIES.slice(0, 3)) : pick(rng, CATEGORIES);
  const hour = hourOf(rng, fraud);
  return {
    id: `TX-${String(940000 + index).padStart(6, '0')}`,
    ts: Date.UTC(2026, 11, 18, 22, 0) - Math.floor(rng() * 36 * 60 * 60 * 1000),
    amount: amount(rng, fraud),
    hour,
    cardPresent: fraud ? (rng() < 0.32 ? 1 : 0) : rng() < 0.82 ? 1 : 0,
    foreign: fraud ? (rng() < 0.36 ? 1 : 0) : rng() < 0.035 ? 1 : 0,
    distanceKm: Math.round((fraud ? lognormal(rng, 3.9, 1.0) : lognormal(rng, 2.1, 0.9)) * 10) / 10,
    velocity1h: poisson(rng, fraud ? 4.2 : 1.15),
    accountAgeDays: Math.round(fraud ? lognormal(rng, 5.0, 0.9) : lognormal(rng, 6.9, 0.8)),
    merchantRisk: Math.round(category.risk * 100) / 100,
    newDevice: fraud ? (rng() < 0.46 ? 1 : 0) : rng() < 0.06 ? 1 : 0,
    attempts: 1 + poisson(rng, fraud ? 1.7 : 0.1),
    emailRisk: Math.round((fraud ? 0.45 + rng() * 0.5 : 0.04 + rng() * 0.25) * 100) / 100,
    category: category.label,
    merchant: pick(rng, category.merchants),
    isFraud: isFraud ? 1 : 0,
  };
}

export function generateTransactions(seed = 20261219, rows = ROWS): Transaction[] {
  const rng = mulberry32(seed);
  const out: Transaction[] = [];
  for (let i = 0; i < rows; i++) {
    const fraud = rng() < FRAUD_RATE;
    // A tenth of the frauds are deliberately quiet, and a small slice of
    // legitimate traffic looks unusual. That is what makes the problem hard.
    const quietFraud = fraud && rng() < 0.12;
    const loudLegit = !fraud && rng() < 0.012;
    const tx = row(rng, fraud, i);
    if (quietFraud) {
      tx.amount = Math.min(tx.amount, 90);
      tx.velocity1h = Math.min(tx.velocity1h, 2);
      tx.newDevice = 0;
      tx.foreign = 0;
      tx.distanceKm = Math.min(tx.distanceKm, 12);
    }
    if (loudLegit) {
      tx.newDevice = 1;
      tx.foreign = 1;
      tx.velocity1h = Math.max(tx.velocity1h, 4);
    }
    out.push(tx);
  }
  return out.sort((a, b) => b.ts - a.ts);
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
