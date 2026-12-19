import { useMemo } from 'react';
import { FEATURES, Transaction } from '../engine/data';
import { Evaluation } from '../engine/pipeline';
import { averagePrecision, confusion } from '../engine/metrics';

interface AnalyticsProps {
  rows: Transaction[];
  scores: Float64Array;
  threshold: number;
  evaluation: Evaluation;
  importance: number[];
}

function axis(width: number, height: number, padding: { l: number; r: number; t: number; b: number }) {
  return {
    x: (value: number, max: number) => padding.l + (value / max) * (width - padding.l - padding.r),
    y: (value: number, max: number) => height - padding.b - (value / max) * (height - padding.t - padding.b),
  };
}

export default function Analytics({ rows, scores, threshold, evaluation, importance }: AnalyticsProps) {
  const width = 640;
  const height = 240;
  const pad = { l: 38, r: 14, t: 16, b: 26 };
  const { x, y } = axis(width, height, pad);

  const histogram = useMemo(() => {
    const bins = 20;
    const legit = new Array(bins).fill(0);
    const fraud = new Array(bins).fill(0);
    rows.forEach((row, i) => {
      const bin = Math.min(bins - 1, Math.floor(scores[i] * bins));
      if (row.isFraud === 1) fraud[bin]++;
      else legit[bin]++;
    });
    return { bins, legit, fraud, maxLegit: Math.max(...legit), maxFraud: Math.max(...fraud, 1) };
  }, [rows, scores]);

  const pr = useMemo(() => {
    const labels = rows.map((row) => row.isFraud);
    const points: Array<{ recall: number; precision: number }> = [];
    for (let t = 1; t >= 0; t -= 0.02) {
      const at = confusion(scores, labels, t);
      points.push({ recall: at.recall, precision: at.precision });
    }
    return { points, ap: averagePrecision(scores, labels) };
  }, [rows, scores]);

  const maxCost = Math.max(...evaluation.curve.map((point) => point.cost), 1);
  const current = evaluation.curve.reduce((best, point) =>
    Math.abs(point.threshold - threshold) < Math.abs(best.threshold - threshold) ? point : best,
  );
  const maxImportance = Math.max(...importance, 1e-6);

  return (
    <div className="page">
      <h1>Analytics</h1>
      <p className="lede">
        Everything on this page is computed on the held-out test set: {rows.length.toLocaleString()} transactions, of
        which {rows.filter((row) => row.isFraud === 1).length} are fraud. Move the threshold in the queue and the
        confusion matrix, the cost and the curve marker follow it.
      </p>

      <div className="metrics" style={{ marginBottom: 16 }}>
        <div className="metric">
          <span className="tag">Precision</span>
          <div className="n">{(evaluation.confusion.precision * 100).toFixed(1)}%</div>
          <div className="s">{evaluation.confusion.tp} of {evaluation.confusion.tp + evaluation.confusion.fp} flagged were fraud</div>
        </div>
        <div className="metric">
          <span className="tag">Recall</span>
          <div className="n">{(evaluation.confusion.recall * 100).toFixed(1)}%</div>
          <div className="s">{evaluation.confusion.tp} of {evaluation.confusion.tp + evaluation.confusion.fn} frauds caught</div>
        </div>
        <div className="metric">
          <span className="tag">Expected cost</span>
          <div className="n">${Math.round(evaluation.cost).toLocaleString()}</div>
          <div className="s">missed amount + $4 per review</div>
        </div>
      </div>

      <div className="panel">
        <div className="panel-head">
          <h2>Score distribution · fraud against legitimate</h2>
          <span className="tag">fraud bars ×{Math.round(histogram.maxLegit / histogram.maxFraud)} for visibility</span>
        </div>
        <div className="chart">
          <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Score distribution">
            {[0, 0.25, 0.5, 0.75, 1].map((tick) => (
              <line key={tick} x1={pad.l} x2={width - pad.r} y1={y(tick, 1)} y2={y(tick, 1)} stroke="#1e2026" />
            ))}
            {histogram.legit.map((count, i) => {
              const barWidth = (width - pad.l - pad.r) / histogram.bins - 3;
              const left = x(i / histogram.bins, 1);
              const legitHeight = (count / histogram.maxLegit) * (height - pad.t - pad.b);
              const fraudHeight = (histogram.fraud[i] / histogram.maxFraud) * (height - pad.t - pad.b);
              return (
                <g key={i}>
                  <rect x={left} y={height - pad.b - legitHeight} width={barWidth} height={legitHeight} fill="#2a2e36" />
                  <rect
                    x={left}
                    y={height - pad.b - Math.max(legitHeight, 1) - fraudHeight}
                    width={barWidth}
                    height={Math.max(fraudHeight, 0)}
                    fill="#ff3b30"
                  />
                </g>
              );
            })}
            <line x1={x(threshold, 1)} x2={x(threshold, 1)} y1={pad.t} y2={height - pad.b} stroke="#d7ff3e" strokeDasharray="3 3" />
            <text x={pad.l} y={height - 8} fill="#5f656e" fontSize="9">0</text>
            <text x={width - pad.r - 6} y={height - 8} fill="#5f656e" fontSize="9">1.0</text>
          </svg>
        </div>
        <div className="legend">
          <span><i style={{ background: '#2a2e36' }} />legitimate</span>
          <span><i style={{ background: '#ff3b30' }} />fraud</span>
          <span><i style={{ background: '#d7ff3e' }} />threshold</span>
        </div>
      </div>

      <div className="panel">
        <div className="panel-head">
          <h2>Precision–recall · average precision {(pr.ap * 100).toFixed(1)}%</h2>
          <span className="tag">chance level {(rows.filter((r) => r.isFraud === 1).length / rows.length * 100).toFixed(2)}%</span>
        </div>
        <div className="chart">
          <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Precision recall curve">
            {[0, 0.25, 0.5, 0.75, 1].map((tick) => (
              <g key={tick}>
                <line x1={pad.l} x2={width - pad.r} y1={y(tick, 1)} y2={y(tick, 1)} stroke="#1e2026" />
                <text x={4} y={y(tick, 1) + 3} fill="#5f656e" fontSize="9">{(tick * 100).toFixed(0)}</text>
              </g>
            ))}
            <polyline
              points={pr.points.map((point) => `${x(point.recall, 1)},${y(point.precision, 1)}`).join(' ')}
              fill="none"
              stroke="#d7ff3e"
              strokeWidth="1.8"
            />
            <line x1={pad.l} x2={width - pad.r} y1={height - pad.b} y2={height - pad.b} stroke="#2a2e36" />
            <text x={width / 2} y={height - 6} fill="#5f656e" fontSize="9" textAnchor="middle">recall</text>
          </svg>
        </div>
        <div className="legend">
          <span><i style={{ background: '#d7ff3e' }} />precision at recall</span>
        </div>
      </div>

      <div className="panel">
        <div className="panel-head">
          <h2>Cost against threshold</h2>
          <span className="tag">missed fraud = amount, false alarm = $4 review</span>
        </div>
        <div className="chart">
          <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Cost curve">
            {[0, 0.5, 1].map((tick) => (
              <g key={tick}>
                <line x1={pad.l} x2={width - pad.r} y1={y(tick, maxCost)} y2={y(tick, maxCost)} stroke="#1e2026" />
                <text x={4} y={y(tick, maxCost) + 3} fill="#5f656e" fontSize="9">${Math.round(tick * maxCost)}</text>
              </g>
            ))}
            <polyline
              points={evaluation.curve.map((point) => `${x(point.threshold, 1)},${y(point.cost, maxCost)}`).join(' ')}
              fill="none"
              stroke="#6ea8ff"
              strokeWidth="1.8"
            />
            <line x1={x(threshold, 1)} x2={x(threshold, 1)} y1={pad.t} y2={height - pad.b} stroke="#d7ff3e" strokeDasharray="3 3" />
            <circle cx={x(threshold, 1)} cy={y(current.cost, maxCost)} r="3.5" fill="#d7ff3e" />
            <text x={x(threshold, 1) + 6} y={y(current.cost, maxCost) - 8} fill="#d7ff3e" fontSize="9">
              ${Math.round(current.cost)}
            </text>
          </svg>
        </div>
        <div className="legend">
          <span><i style={{ background: '#6ea8ff' }} />expected cost</span>
          <span><i style={{ background: '#d7ff3e' }} />your threshold</span>
        </div>
      </div>

      <div className="panel">
        <div className="panel-head">
          <h2>Feature importance · permutation on the test set</h2>
          <span className="tag">drop in average precision when shuffled</span>
        </div>
        <div className="chart">
          <div className="contrib">
            {importance
              .map((value, i) => ({ value, label: FEATURES[i].label }))
              .sort((a, b) => b.value - a.value)
              .map((row) => (
                <div className="contrib-row" key={row.label} style={{ gridTemplateColumns: '110px minmax(0,1fr) 52px' }}>
                  <span>{row.label}</span>
                  <span className="contrib-track">
                    <i style={{ left: 0, width: `${(row.value / maxImportance) * 100}%`, background: '#6ea8ff' }} />
                  </span>
                  <span className="v">{row.value.toFixed(3)}</span>
                </div>
              ))}
          </div>
        </div>
      </div>
    </div>
  );
}
