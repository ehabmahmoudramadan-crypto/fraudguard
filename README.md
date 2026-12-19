# FraudGuard

A transaction risk console: four classifiers trained in the browser on a synthetic card stream, a queue that ranks
every transaction, a case view that explains each score, and an evaluation that prices the decision instead of guessing
at it.

**Live demo:** https://ehabmahmoudramadan-crypto.github.io/fraudguard/

Everything runs in the tab. The models are trained on page load, the threshold is yours to move, and nothing is sent
anywhere because there is nowhere to send it.

---

## What it does

- **Transaction analysis** over 16,000 generated transactions with twelve behavioural features: amount, hour,
  card presence, foreign country, distance, hourly velocity, account age, merchant category risk, new device, attempts,
  email-domain risk, night flag.
- **Fraud classification** with logistic regression, a CART tree, a random forest and gradient boosted trees, each
  implemented in this repository.
- **Anomaly detection** with an isolation forest that never sees a label, reported next to the supervised models so the
  difference is visible.
- **Risk scoring** with Platt calibration on a held-out slice, so a score of 65 means roughly a 65% chance of fraud
  rather than an uncalibrated model's opinion.
- **Explainable AI**: per-case contributions by sampled Shapley values, which work for any model behind a predict
  function, shown as a diverging bar chart against the case.
- **Interactive analytics**: score distribution by class, precision-recall curve, cost against threshold, permutation
  importance, and a threshold slider that recomputes the confusion matrix and the expected cost as you drag.

## The research component

The brief asked for four things: handling imbalanced data, comparing algorithms, precision and recall, and
cost-sensitive evaluation. All four are measured on a held-out split, in the browser and in `npm run eval`.

### Imbalanced data

Fraud is 1.52% of the stream (61 frauds in a 4,000-row test set).
Three strategies are compared: train on the raw distribution, weight the positive class, or oversample with SMOTE
towards a 20% ratio.

### Algorithms, at their own best threshold

Each row is scored at the threshold that minimises expected cost for that model, not at 0.5.

| Algorithm | Imbalance | Precision | Recall | F1 | PR-AUC | ROC-AUC | Cost | Train |
| --- | --- | --: | --: | --: | --: | --: | --: | --: |
| Logistic regression | None | 22.3% | 90.2% | 35.7% | 55.5% | 98.2% | $1,229 | 500 ms |
| Logistic regression | Class weights | 22.3% | 90.2% | 35.7% | 55.5% | 98.2% | $1,229 | 469 ms |
| Logistic regression | SMOTE | 29.3% | 86.9% | 43.8% | 58.4% | 98.4% | $1,045 | 523 ms |
| Decision tree | None | 13.5% | 59.0% | 22.0% | 15.4% | 79.5% | $4,118 | 347 ms |
| Decision tree | Class weights | 11.5% | 67.2% | 19.7% | 22.1% | 80.6% | $2,967 | 330 ms |
| Decision tree | SMOTE | 10.0% | 77.0% | 17.7% | 20.6% | 85.5% | $3,088 | 373 ms |
| Random forest | None | 20.7% | 83.6% | 33.2% | 44.4% | 96.8% | $1,420 | 2252 ms |
| Random forest | Class weights | 19.2% | 83.6% | 31.2% | 42.1% | 96.3% | $1,457 | 2068 ms |
| Random forest | SMOTE | 21.1% | 78.7% | 33.2% | 34.4% | 96.6% | $1,650 | 2891 ms |
| Gradient boosting | None | 19.6% | 88.5% | 32.1% | 43.9% | 97.3% | $1,339 | 2491 ms |
| Gradient boosting | Class weights | 14.1% | 88.5% | 24.3% | 31.8% | 95.7% | $1,757 | 2414 ms |
| Gradient boosting | SMOTE | 24.1% | 78.7% | 36.9% | 44.7% | 97.3% | $1,414 | 3044 ms |

Unsupervised baseline: isolation forest, top 2% flagged, precision 30.9%, recall 41.0%.

### Cost-sensitive evaluation

A missed fraud costs the transaction amount; a false alarm costs a four dollar review. That asymmetry is why the
cost-minimising threshold sits far below 0.5, and why a model with lower precision can still be the cheaper one to
run. The Analytics tab plots the whole cost curve and marks your current threshold on it.

### What the numbers mean

- **Accuracy is useless here.** Predicting "never fraud" scores 98.5%. Precision, recall, F1 and PR-AUC are reported instead.
- **PR-AUC is the headline.** At a 1.52% positive rate, chance-level PR-AUC is 1.52%. The best model here reaches 58.4%, which is a 38x lift over chance.
- **The test set has 61 frauds.** Confidence intervals on these ratios are wide; a two point difference between two rows is not a finding.
- **Best by PR-AUC:** Logistic regression with SMOTE, at threshold 0.26: precision 29.3%, recall 86.9%, expected cost $1,045.

### Feature importance

Permutation importance on the test set: how much average precision drops when one feature is shuffled.

| Feature | Drop in PR-AUC |
| --- | --: |
| Attempts | 0.264 |
| Foreign | 0.215 |
| Amount | 0.190 |
| Night | 0.147 |
| Email risk | 0.114 |
| Card present | 0.104 |
| Account age | 0.072 |
| Velocity 1h | 0.053 |
| New device | 0.048 |
| Distance | 0.025 |
| Merchant risk | 0.002 |

The two strongest are the ones the generator weights most heavily, which is a sanity check rather than a discovery: the
generator's true weights are in `src/engine/data.ts`, so the models are being asked to recover a known process.

## What is real, and what is not

| Claim | Reality |
| --- | --- |
| Models | Real. Logistic regression, CART, random forest, gradient boosting and an isolation forest, written in `src/engine/models.ts` with no ML dependency. |
| Training | Real, in the browser, on page load. About two seconds for boosting with class weights. |
| Metrics | Real, computed on a held-out 25% split. |
| Explanations | Real sampled Shapley values, not a mock. They are approximate by construction, which the UI states. |
| Transactions | Synthetic. 16,000 rows from a documented generator with a 1.5% fraud rate, ten times the public card benchmark so a sample this size has enough positives. |
| Analyst decisions | Recorded in the tab only. There is no case management system behind the buttons. |
| Streaming tape | Scrolling through rows that already exist. Nothing arrives live. |
| Server, database, vendor model | None. GitHub Pages serves static files. |

## How it works

```
generator           src/engine/data.ts        documented distributions, seeded, 1.5% positive rate
   │
split               stratified 75 / 25, same fraud rate on both sides
   │
training            src/engine/models.ts      logistic · CART · random forest · boosting · isolation forest
   │                                           class weights · SMOTE
calibration         src/engine/pipeline.ts    Platt scaling on a held-out slice
   │
scoring + decision  threshold → block / review / release
   │
explanation         src/engine/explain.ts     sampled Shapley contributions per case
```

## Project layout

```
src/engine/      data generator, models, metrics, pipeline, explanations
src/components/  case detail, analytics, research, about
src/data/        merchant categories and their risk priors
research/        results.json from the last `npm run eval`
scripts/eval.ts  the same pipeline in Node
```

## Run it locally

```bash
npm install
npm run dev     # http://localhost:5173/fraudguard/
npm run build
npm run eval    # retrains everything in Node and rewrites research/results.json
```

## Deployment

GitHub Pages, built by `.github/workflows/pages.yml` on every push to `main`. Vite's `base` is `/fraudguard/`.

## Limits and next steps

- Synthetic data with engineered features. A real deployment needs entity history, aggregation windows and a feedback
  loop on analyst decisions.
- No drift monitoring, no model registry, no retraining schedule.
- The threshold is set by a cost curve over one test split; production would want a rolling estimate and a review
  budget constraint.
- Explanations are sampled, so two visits can produce slightly different contribution values.

## License

MIT.
