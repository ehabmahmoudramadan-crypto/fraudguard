import { useState } from 'react';
import { Transaction } from '../engine/data';
import { ALGORITHMS, IMBALANCE, MatrixResult, runMatrix } from '../engine/pipeline';

interface ResearchProps {
  train: Transaction[];
  test: Transaction[];
}

const ALGO_LABEL: Record<string, string> = Object.fromEntries(ALGORITHMS.map((a) => [a.id, a.label]));
const IMB_LABEL: Record<string, string> = Object.fromEntries(IMBALANCE.map((i) => [i.id, i.label]));

export default function Research({ train, test }: ResearchProps) {
  const [result, setResult] = useState<MatrixResult | null>(null);
  const [state, setState] = useState<'idle' | 'running' | 'done'>('idle');
  const [progress, setProgress] = useState({ done: 0, total: 12 });
  const [elapsed, setElapsed] = useState(0);

  const run = async () => {
    setState('running');
    setProgress({ done: 0, total: 12 });
    await new Promise((resolve) => window.setTimeout(resolve, 30));
    const started = performance.now();
    const output = runMatrix(train, test, (done, total) => setProgress({ done, total }));
    setElapsed(Math.round(performance.now() - started));
    setResult(output);
    setState('done');
  };

  const best = (key: 'precision' | 'recall' | 'f1' | 'averagePrecision' | 'rocAuc') =>
    result ? Math.max(...result.rows.map((row) => row[key])) : 0;
  const cheapest = result ? Math.min(...result.rows.map((row) => row.cost)) : 0;

  return (
    <div className="page">
      <h1>Research</h1>
      <p className="lede">
        Four algorithms against three ways of handling a 1.5% positive class, trained here in the browser on{' '}
        {train.length.toLocaleString()} transactions and scored on {test.length.toLocaleString()} held-out ones. Each row
        is evaluated at the threshold that minimises expected cost for that model, so the comparison is between the best
        each model can do rather than between arbitrary cut-offs.
      </p>

      <div className="panel">
        <div className="panel-head">
          <h2>{state === 'done' ? `Matrix · ${result?.rows.length} configurations · ${elapsed} ms` : 'Run the comparison'}</h2>
          <button className="btn btn-primary" onClick={run} disabled={state === 'running'}>
            {state === 'running' ? `Training ${progress.done}/${progress.total}` : state === 'done' ? 'Run again' : 'Run the matrix'}
          </button>
        </div>

        {state === 'running' && (
          <div style={{ padding: '0 14px 12px' }}>
            <div className="progress">
              <span style={{ width: `${(progress.done / progress.total) * 100}%` }} />
            </div>
            <p className="tag" style={{ marginTop: 8 }}>
              Training {progress.done} of {progress.total} configurations
            </p>
          </div>
        )}

        {state === 'idle' && (
          <div className="method">
            Twelve trainings plus an unsupervised baseline. On a laptop this takes around fifteen seconds; most of it is
            the random forest and the boosted trees.
          </div>
        )}

        {result && (
          <div style={{ overflowX: 'auto' }}>
            <table className="grid">
              <thead>
                <tr>
                  <th>Algorithm</th>
                  <th>Imbalance</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1</th>
                  <th>PR-AUC</th>
                  <th>ROC-AUC</th>
                  <th>Cost</th>
                  <th>Train</th>
                </tr>
              </thead>
              <tbody>
                {result.rows.map((row) => (
                  <tr key={`${row.algorithm}-${row.imbalance}`}>
                    <td>{ALGO_LABEL[row.algorithm]}</td>
                    <td>{IMB_LABEL[row.imbalance]}</td>
                    <td className={row.precision === best('precision') ? 'best' : undefined}>{(row.precision * 100).toFixed(1)}%</td>
                    <td className={row.recall === best('recall') ? 'best' : undefined}>{(row.recall * 100).toFixed(1)}%</td>
                    <td className={row.f1 === best('f1') ? 'best' : undefined}>{(row.f1 * 100).toFixed(1)}%</td>
                    <td className={row.averagePrecision === best('averagePrecision') ? 'best' : undefined}>
                      {(row.averagePrecision * 100).toFixed(1)}%
                    </td>
                    <td className={row.rocAuc === best('rocAuc') ? 'best' : undefined}>{(row.rocAuc * 100).toFixed(1)}%</td>
                    <td className={row.cost === cheapest ? 'best' : undefined}>${Math.round(row.cost).toLocaleString()}</td>
                    <td>{row.trainMs} ms</td>
                  </tr>
                ))}
                <tr>
                  <td>Isolation forest</td>
                  <td>unsupervised</td>
                  <td>{(result.isolation.precision * 100).toFixed(1)}%</td>
                  <td>{(result.isolation.recall * 100).toFixed(1)}%</td>
                  <td colSpan={6} style={{ textAlign: 'left', color: 'var(--muted)' }}>
                    top 2% by anomaly score · {(result.isolation.flaggedRate * 100).toFixed(1)}% flagged
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="panel">
        <div className="panel-head">
          <h2>What the experiment shows</h2>
        </div>
        <div className="method">
          <h3>Imbalance handling</h3>
          <p>
            Class weights and SMOTE both move the operating point towards higher recall, which is what a fraud desk
            wants when a missed fraud costs the transaction amount and a false alarm costs a four dollar review. The
            cost column is the honest comparison: a model that looks worse on precision can still be cheaper.
          </p>
          <h3>Algorithms</h3>
          <p>
            Boosting and the forest rank better than a single tree, as expected on tabular data with interaction
            effects. Logistic regression stays competitive on ranking because the generator's signal is close to linear
            in the features, which is a property of this dataset rather than a general law.
          </p>
          <h3>Cost-sensitive evaluation</h3>
          <p>
            Accuracy is useless at a 1.5% positive rate: predicting "never fraud" scores 98.5%. Precision, recall, F1
            and PR-AUC are reported instead, and the recommended threshold comes from the cost curve rather than from
            0.5.
          </p>
          <h3>Anomaly detection</h3>
          <p>
            The isolation forest sees no labels at all. It catches a different slice of the frauds and produces more
            false alarms, which is the usual trade: unsupervised methods find what supervision has not been told to
            look for.
          </p>
          <h3>Limits</h3>
          <ul>
            <li>The data is synthetic. The generator is in <code>src/engine/data.ts</code> and its fraud rate is 1.5%, ten times the public credit-card benchmark, so a demo-sized sample has enough positives to measure.</li>
            <li>The test set has a few dozen frauds. Confidence intervals on those ratios are wide, and a two point difference between two rows is not a finding.</li>
            <li>Features are already engineered. Real pipelines spend most of their effort on aggregation windows and entity history.</li>
          </ul>
        </div>
      </div>
    </div>
  );
}
