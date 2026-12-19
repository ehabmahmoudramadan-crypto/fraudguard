import { useMemo } from 'react';
import { FEATURES, Transaction, featureMatrix } from '../engine/data';
import { TrainedPipeline } from '../engine/pipeline';
import { sampledShapley } from '../engine/explain';

interface DetailProps {
  txn: Transaction;
  score: number;
  pipeline: TrainedPipeline;
  decision: string | null;
  threshold: number;
  onDecide: (decision: string) => void;
}

function band(score: number, threshold: number) {
  if (score >= Math.max(0.85, threshold)) return { id: 'high', label: 'Block', color: 'var(--red)' };
  if (score >= threshold) return { id: 'review', label: 'Review', color: 'var(--amber)' };
  return { id: 'low', label: 'Release', color: '#8b929c' };
}

function Gauge({ value, color }: { value: number; color: string }) {
  const radius = 34;
  const circumference = Math.PI * radius;
  const filled = circumference * Math.min(1, Math.max(0, value));
  return (
    <svg className="gauge" width="92" height="56" viewBox="0 0 92 56" aria-hidden="true">
      <path d="M12 48a34 34 0 0 1 68 0" fill="none" stroke="#24262c" strokeWidth="7" />
      <path
        d="M12 48a34 34 0 0 1 68 0"
        fill="none"
        stroke={color}
        strokeWidth="7"
        strokeDasharray={`${filled} ${circumference}`}
        strokeLinecap="butt"
      />
    </svg>
  );
}

export default function Detail({ txn, score, pipeline, decision, threshold, onDecide }: DetailProps) {
  const contributions = useMemo(() => {
    const raw = featureMatrix([txn])[0].map((value, j) => (value - pipeline.mean[j]) / pipeline.std[j]);
    const baseline = new Array(raw.length).fill(0);
    const shapley = sampledShapley((x) => pipeline.model.predictOne(x), raw, baseline, 60);
    return shapley
      .map((value, i) => ({ value, label: FEATURES[i].label, raw: raw[i], feature: FEATURES[i].id }))
      .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
      .slice(0, 7);
  }, [txn, pipeline]);

  const maxContribution = Math.max(...contributions.map((c) => Math.abs(c.value)), 1e-6);
  const state = band(score, threshold);

  return (
    <aside className="detail" aria-label="Case detail">
      <div className="detail-head">
        <div>
          <h2>{txn.merchant}</h2>
          <div className="sub">
            {txn.id} · {txn.category} · {new Date(txn.ts).toLocaleString('en-GB', { hour: '2-digit', minute: '2-digit', day: '2-digit', month: 'short' })}
          </div>
        </div>
        <span className="chip" data-band={state.id}>
          {state.label}
        </span>
      </div>

      <div className="score-block">
        <div className="score-value" style={{ color: state.color }}>
          {Math.round(score * 100)}
          <small>/100</small>
        </div>
        <div className="score-meta">
          risk score
          <br />
          <b>${txn.amount.toFixed(2)}</b> at stake
          <br />
          calibrated probability
          <br />
          line {threshold.toFixed(2)}
        </div>
        <Gauge value={score} color={state.color} />
      </div>

      <div className="section-title">
        <span>Why this score</span>
        <span style={{ textTransform: 'none', letterSpacing: 0 }}>Shapley, sampled</span>
      </div>
      <div className="contrib">
        {contributions.map((contribution) => {
          const width = (Math.abs(contribution.value) / maxContribution) * 50;
          const positive = contribution.value > 0;
          return (
            <div className="contrib-row" key={contribution.feature}>
              <span>{contribution.label}</span>
              <span className="contrib-track">
                <i
                  style={{
                    left: positive ? '50%' : `${50 - width}%`,
                    width: `${width}%`,
                    background: positive ? 'var(--red)' : 'var(--lime)',
                  }}
                />
                <i style={{ left: '50%', width: 1, top: 0, height: '100%', background: '#2c2f36' }} />
              </span>
              <span className="v">{positive ? '+' : ''}{(contribution.value * 100).toFixed(0)}</span>
            </div>
          );
        })}
      </div>

      <div className="section-title">Signals</div>
      <div className="facts-list">
        <div>
          <span>Amount</span>
          <b>${txn.amount.toFixed(2)}</b>
        </div>
        <div>
          <span>Local hour</span>
          <b>{String(txn.hour).padStart(2, '0')}:00</b>
        </div>
        <div>
          <span>Card present</span>
          <b>{txn.cardPresent ? 'Yes' : 'No'}</b>
        </div>
        <div>
          <span>Country</span>
          <b>{txn.foreign ? 'Foreign' : 'Domestic'}</b>
        </div>
        <div>
          <span>Distance from home</span>
          <b>{txn.distanceKm} km</b>
        </div>
        <div>
          <span>Transactions last hour</span>
          <b>{txn.velocity1h}</b>
        </div>
        <div>
          <span>Card age</span>
          <b>{txn.accountAgeDays} days</b>
        </div>
        <div>
          <span>New device</span>
          <b>{txn.newDevice ? 'Yes' : 'No'}</b>
        </div>
        <div>
          <span>Attempts today</span>
          <b>{txn.attempts}</b>
        </div>
        <div>
          <span>Email risk</span>
          <b>{Math.round(txn.emailRisk * 100)}</b>
        </div>
      </div>

      <div className="section-title">Analyst decision</div>
      <div className="decisions">
        {['Block', 'Review', 'Approve'].map((option) => (
          <button key={option} data-done={decision === option} onClick={() => onDecide(option)}>
            {option}
          </button>
        ))}
      </div>
      <p className="note">
        Decisions are recorded in this tab only. There is no case management system behind this console, and the
        transaction stream is synthetic: see the About tab for the generator.
      </p>
    </aside>
  );
}
