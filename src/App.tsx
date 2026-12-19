import { useEffect, useMemo, useState } from 'react';
import { FEATURES, generateTransactions, splitTransactions } from './engine/data';
import {
  ALGORITHMS,
  Algorithm,
  Evaluation,
  IMBALANCE,
  Imbalance,
  TrainedPipeline,
  evaluate,
  permutationImportance,
  scoreRows,
  trainPipeline,
} from './engine/pipeline';
import Detail from './components/Detail';
import Analytics from './components/Analytics';
import Research from './components/Research';
import About from './components/About';
import CountUp from './components/CountUp';

type View = 'queue' | 'analytics' | 'research' | 'about';

const ALGO_LABEL: Record<string, string> = Object.fromEntries(ALGORITHMS.map((a) => [a.id, a.label]));
const IMB_LABEL: Record<string, string> = Object.fromEntries(IMBALANCE.map((i) => [i.id, i.label]));

function bandOf(score: number, threshold: number): 'high' | 'review' | 'low' {
  if (score >= Math.max(0.85, threshold)) return 'high';
  if (score >= threshold) return 'review';
  return 'low';
}

function money(value: number) {
  return `$${Math.round(value).toLocaleString('en-US')}`;
}

export default function App() {
  const [view, setView] = useState<View>('queue');
  const [algorithm, setAlgorithm] = useState<Algorithm>('gbm');
  const [imbalance, setImbalance] = useState<Imbalance>('none');
  const [threshold, setThreshold] = useState(0.4);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [decisions, setDecisions] = useState<Record<string, string>>({});
  const [query, setQuery] = useState('');
  const [bandFilter, setBandFilter] = useState<'all' | 'high' | 'review'>('all');
  const [training, setTraining] = useState(true);

  const { rows, train, test } = useMemo(() => {
    const all = generateTransactions();
    const split = splitTransactions(all);
    return { rows: all, train: split.train, test: split.test };
  }, []);

  const [pipeline, setPipeline] = useState<TrainedPipeline | null>(null);
  const [scores, setScores] = useState<Float64Array>(new Float64Array(0));
  const [importance, setImportance] = useState<number[]>([]);

  useEffect(() => {
    let cancelled = false;
    setTraining(true);
    const timer = window.setTimeout(() => {
      const trained = trainPipeline(train, algorithm, imbalance);
      if (cancelled) return;
      const scored = scoreRows(trained, test);
      setPipeline(trained);
      setScores(scored);
      setImportance(permutationImportance(trained, test));
      const recommended = evaluate(scored, test, 0.5).recommended.threshold;
      setThreshold(Math.round(recommended * 100) / 100);
      setTraining(false);
    }, 60);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [train, test, algorithm, imbalance]);

  const evaluation: Evaluation | null = useMemo(
    () => (scores.length ? evaluate(scores, test, threshold) : null),
    [scores, test, threshold],
  );

  const ranked = useMemo(() => {
    if (!scores.length) return [];
    return test.map((txn, i) => ({ txn, score: scores[i] })).sort((a, b) => b.score - a.score);
  }, [scores, test]);

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return ranked
      .filter((row) => {
        if (bandFilter === 'high' && row.score < Math.max(0.85, threshold)) return false;
        if (bandFilter === 'review' && (row.score < threshold || row.score >= Math.max(0.85, threshold))) return false;
        if (!needle) return true;
        return (
          row.txn.id.toLowerCase().includes(needle) ||
          row.txn.merchant.toLowerCase().includes(needle) ||
          row.txn.category.toLowerCase().includes(needle)
        );
      })
      .slice(0, 80);
  }, [ranked, query, bandFilter, threshold]);

  const selected = useMemo(() => {
    const found = ranked.find((row) => row.txn.id === selectedId);
    return found ?? ranked[0] ?? null;
  }, [ranked, selectedId]);

  const caught = useMemo(() => {
    let total = 0;
    test.forEach((txn, i) => {
      if (txn.isFraud === 1 && scores[i] >= threshold) total += txn.amount;
    });
    return total;
  }, [test, scores, threshold]);

  const exposure = useMemo(() => test.reduce((sum, txn) => (txn.isFraud === 1 ? sum + txn.amount : sum), 0), [test]);

  const heat = useMemo(() => {
    if (!scores.length) return [];
    const categories = Array.from(new Set(test.map((row) => row.category)));
    return categories.map((category) => {
      const cells = new Array(24).fill(0).map(() => ({ sum: 0, count: 0 }));
      test.forEach((row, i) => {
        if (row.category !== category) return;
        cells[row.hour].sum += scores[i];
        cells[row.hour].count++;
      });
      return { category, cells: cells.map((cell) => (cell.count ? cell.sum / cell.count : 0)) };
    });
  }, [scores, test]);

  const heatMax = useMemo(() => Math.max(0.001, ...heat.flatMap((row) => row.cells)), [heat]);

  const tape = useMemo(() => ranked.slice(0, 26), [ranked]);

  return (
    <div className="app">
      <header className="topbar">
        <div className="wordmark">
          FRAUD<span>GUARD</span>
        </div>
        <span className="live">
          <i />
          live scoring
        </span>
        <div className="top-mid">
          <span>
            model <b>{ALGO_LABEL[algorithm]}</b>
          </span>
          <span>
            imbalance <b>{IMB_LABEL[imbalance]}</b>
          </span>
          <span>
            threshold <b>{threshold.toFixed(2)}</b>
          </span>
        </div>
        <div className="top-right">
          <span className="tag">{training ? 'training' : `${test.length.toLocaleString()} scored`}</span>
          {training && <span className="spinner" />}
        </div>
      </header>

      <div className="tape" aria-hidden="true">
        <div className="tape-track">
          {[...tape, ...tape].map((row, i) => (
            <span className="tape-cell" key={`${row.txn.id}-${i}`}>
              <i
                className="dot"
                style={{ background: row.score >= 0.7 ? 'var(--red)' : row.score >= 0.3 ? 'var(--amber)' : '#3f4650' }}
              />
              {row.txn.id}
              <b>{money(row.txn.amount)}</b>
              {row.txn.category}
              <b style={{ color: row.score >= 0.7 ? 'var(--red)' : row.score >= 0.3 ? 'var(--amber)' : 'var(--muted)' }}>
                {Math.round(row.score * 100)}
              </b>
            </span>
          ))}
        </div>
      </div>

      <nav className="rail">
        <div className="nav">
          {(
            [
              ['queue', 'Queue'],
              ['analytics', 'Analytics'],
              ['research', 'Research'],
              ['about', 'About'],
            ] as Array<[View, string]>
          ).map(([id, label], index) => (
            <button key={id} data-active={view === id} onClick={() => setView(id)}>
              <i>{String(index + 1).padStart(2, '0')}</i>
              {label}
            </button>
          ))}
        </div>
        <div className="rail-facts">
          <div className="fact-row">
            <span>transactions</span>
            <b>{rows.length.toLocaleString()}</b>
          </div>
          <div className="fact-row">
            <span>fraud rate</span>
            <b>{((rows.filter((r) => r.isFraud === 1).length / rows.length) * 100).toFixed(2)}%</b>
          </div>
          <div className="fact-row">
            <span>train / test</span>
            <b>
              {train.length.toLocaleString()} / {test.length.toLocaleString()}
            </b>
          </div>
          <div className="fact-row">
            <span>features</span>
            <b>{FEATURES.length}</b>
          </div>
          <div className="fact-row">
            <span>trained in</span>
            <b>{pipeline ? `${pipeline.trainMs} ms` : '—'}</b>
          </div>
        </div>
      </nav>

      <main className="main" data-view={view}>
        {view === 'queue' && (
          <>
            <section className="hero">
              <div>
                <h1>Fraud caught at this threshold</h1>
                <div className="hero-figure">
                  <span className="value" style={{ color: 'var(--lime)' }}>
                    <CountUp value={caught} format={(n) => money(n)} />
                  </span>
                  <span className="unit">of {money(exposure)} exposure</span>
                </div>
                <p className="hero-sub">
                  At <b>{threshold.toFixed(2)}</b> the console flags{' '}
                  <b>{evaluation ? evaluation.confusion.tp + evaluation.confusion.fp : 0}</b> of{' '}
                  {test.length.toLocaleString()} test transactions, catches <b>{evaluation?.confusion.tp ?? 0}</b> of{' '}
                  <b>{test.filter((r) => r.isFraud === 1).length}</b> frauds, and leaves{' '}
                  <b>{money(evaluation?.cost ?? 0)}</b> of expected loss on the table.
                </p>
              </div>
              <div>
                <div className="metrics">
                  <div className="metric">
                    <span className="tag">Precision</span>
                    <div className="n">
                      {evaluation ? <CountUp value={evaluation.confusion.precision * 100} format={(n) => `${n.toFixed(1)}%`} /> : '—'}
                    </div>
                    <div className="s">of what we blocked</div>
                  </div>
                  <div className="metric">
                    <span className="tag">Recall</span>
                    <div className="n">
                      {evaluation ? <CountUp value={evaluation.confusion.recall * 100} format={(n) => `${n.toFixed(1)}%`} /> : '—'}
                    </div>
                    <div className="s">of all frauds</div>
                  </div>
                  <div className="metric">
                    <span className="tag">PR-AUC</span>
                    <div className="n">
                      {evaluation ? <CountUp value={evaluation.averagePrecision * 100} format={(n) => `${n.toFixed(1)}%`} /> : '—'}
                    </div>
                    <div className="s">
                      chance {((test.filter((r) => r.isFraud === 1).length / test.length) * 100).toFixed(1)}%
                    </div>
                  </div>
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(24, 1fr)', gap: 2, marginTop: 10 }} aria-hidden="true">
                  {heat.flatMap((row) =>
                    row.cells.map((value, hour) => (
                      <span
                        key={`${row.category}-${hour}`}
                        title={`${row.category} ${String(hour).padStart(2, '0')}:00 · mean risk ${(value * 100).toFixed(0)}`}
                        style={{
                          height: 9,
                          background:
                            value / heatMax > 0.72
                              ? 'var(--red)'
                              : value / heatMax > 0.5
                                ? 'var(--amber)'
                                : value / heatMax > 0.3
                                  ? '#4a4f58'
                                  : '#1d2026',
                        }}
                      />
                    )),
                  )}
                </div>
                <div className="tag" style={{ marginTop: 6 }}>
                  mean risk by category × hour
                </div>
              </div>
            </section>

            <div className="controls">
              <div className="control">
                <label htmlFor="model">Model</label>
                <select id="model" value={algorithm} onChange={(event) => setAlgorithm(event.target.value as Algorithm)}>
                  {ALGORITHMS.map((option) => (
                    <option key={option.id} value={option.id}>
                      {option.label}
                    </option>
                  ))}
                </select>
              </div>
              <div className="control">
                <label htmlFor="imbalance">Imbalance</label>
                <select id="imbalance" value={imbalance} onChange={(event) => setImbalance(event.target.value as Imbalance)}>
                  {IMBALANCE.map((option) => (
                    <option key={option.id} value={option.id}>
                      {option.label}
                    </option>
                  ))}
                </select>
              </div>
              <div className="threshold">
                <label
                  htmlFor="threshold"
                  style={{ fontSize: 9.5, letterSpacing: '0.12em', textTransform: 'uppercase', color: 'var(--muted)' }}
                >
                  Threshold
                </label>
                <input
                  id="threshold"
                  type="range"
                  min={0.02}
                  max={0.95}
                  step={0.01}
                  value={threshold}
                  onChange={(event) => setThreshold(Number(event.target.value))}
                />
                <span className="value">{threshold.toFixed(2)}</span>
              </div>
              <div className="control">
                <input
                  placeholder="Search id, merchant, category"
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  style={{ background: '#15171c', border: '1px solid var(--line)', padding: '6px 9px', fontSize: 12, minWidth: 210 }}
                />
              </div>
              <div className="control">
                {(['all', 'high', 'review'] as const).map((band) => (
                  <button
                    key={band}
                    className="btn"
                    style={bandFilter === band ? { borderColor: 'var(--lime)', color: 'var(--lime)' } : undefined}
                    onClick={() => setBandFilter(band)}
                  >
                    {band}
                  </button>
                ))}
              </div>
            </div>

            <section className="queue">
              <div className="queue-head">
                <h2>Queue · highest risk first</h2>
                <span className="tag">
                  {filtered.length} shown of {ranked.length} scored
                </span>
              </div>
              <div className="rows">
                {filtered.map((row) => {
                  const band = bandOf(row.score, threshold);
                  return (
                    <button
                      key={row.txn.id}
                      className="row"
                      data-active={selected?.txn.id === row.txn.id}
                      onClick={() => setSelectedId(row.txn.id)}
                    >
                      <span className="id">{row.txn.id}</span>
                      <span className="merchant">
                        {row.txn.merchant}
                        <small>
                          {row.txn.category} · {String(row.txn.hour).padStart(2, '0')}:00
                        </small>
                      </span>
                      <span className="amount">{money(row.txn.amount)}</span>
                      <span className="score">
                        <span className="bar" data-band={band}>
                          <span style={{ width: `${Math.round(row.score * 100)}%` }} />
                        </span>
                      </span>
                      <span className="pct num">{Math.round(row.score * 100)}</span>
                      <span className="flag">{decisions[row.txn.id] ?? ''}</span>
                    </button>
                  );
                })}
                {!filtered.length && <div className="empty">Nothing matches that filter.</div>}
              </div>
            </section>

            {selected && pipeline ? (
              <Detail
                txn={selected.txn}
                score={selected.score}
                pipeline={pipeline}
                decision={decisions[selected.txn.id] ?? null}
                threshold={threshold}
                onDecide={(decision) => setDecisions((current) => ({ ...current, [selected.txn.id]: decision }))}
              />
            ) : (
              <aside className="detail">
                <div className="empty">{training ? 'Training the model…' : 'Select a transaction.'}</div>
              </aside>
            )}
          </>
        )}

        {view === 'analytics' && evaluation && (
          <Analytics rows={test} scores={scores} threshold={threshold} evaluation={evaluation} importance={importance} />
        )}

        {view === 'research' && <Research train={train} test={test} />}

        {view === 'about' && <About />}
      </main>

      <footer className="status">
        <span>{training ? 'training model' : 'model ready'}</span>
        <span>
          {ALGO_LABEL[algorithm]} · {IMB_LABEL[imbalance]}
        </span>
        <span>synthetic transactions · 1.5% fraud</span>
        <span className="right">
          <span>no server · everything runs in this tab</span>
        </span>
      </footer>
    </div>
  );
}
