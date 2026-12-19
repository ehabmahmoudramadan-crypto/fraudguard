export default function About() {
  return (
    <div className="page">
      <h1>What this console actually does</h1>
      <p className="lede">
        FraudGuard is a static site. The models are trained in your browser when the page loads, on a synthetic
        transaction stream generated in the same tab. There is no server, no database and no vendor model.
      </p>

      <div className="panel">
        <div className="panel-head">
          <h2>Real</h2>
        </div>
        <div className="method">
          <ul>
            <li>Logistic regression, a CART classification tree, a random forest and gradient boosted trees, all implemented in <code>src/engine/models.ts</code> and trained from scratch on page load.</li>
            <li>Class weighting and SMOTE oversampling, implemented rather than imported.</li>
            <li>An isolation forest for unsupervised anomaly detection.</li>
            <li>Precision, recall, F1, average precision (PR-AUC), ROC-AUC, calibration and a cost curve computed on a held-out split.</li>
            <li>Per-transaction explanations by sampled Shapley values, which work for any model behind a predict function.</li>
          </ul>
        </div>
      </div>

      <div className="panel">
        <div className="panel-head">
          <h2>Not real</h2>
        </div>
        <div className="method">
          <ul>
            <li>
              <strong>The transactions.</strong> 16,000 rows drawn from a documented generator with a 1.5% fraud rate.
              Real card fraud runs near 0.17%; the rate is raised so a sample this size contains enough positives to
              evaluate. The generator's true weights are in the source, which makes it a useful test bed and not a
              benchmark.
            </li>
            <li>
              <strong>The analyst decisions.</strong> Block, review and approve are recorded in this tab only. Nothing
              is sent anywhere, because there is nothing to send it to.
            </li>
            <li>
              <strong>Streaming.</strong> The tape at the top scrolls through transactions that already exist in the
              dataset. Nothing arrives live.
            </li>
            <li>
              <strong>Feature engineering.</strong> Velocity, distance and account age arrive pre-computed. In a real
              system those are windowed aggregations over an event store.
            </li>
          </ul>
        </div>
      </div>

      <div className="panel">
        <div className="panel-head">
          <h2>How a score is produced</h2>
        </div>
        <div className="method">
          <ul>
            <li>Features are standardised with the training mean and standard deviation.</li>
            <li>The selected model outputs a probability of fraud for every transaction.</li>
            <li>Your threshold turns that probability into a decision: block, review or release.</li>
            <li>The case panel explains the score by re-running the model with features added in random orders and recording how much each one moved the prediction.</li>
          </ul>
          <h3>Stack</h3>
          <ul>
            <li>React 18 and TypeScript, built with Vite, deployed to GitHub Pages.</li>
            <li>No machine learning dependency: the models are repository code.</li>
            <li><code>npm run eval</code> runs the same pipeline in Node and writes <code>research/results.json</code>.</li>
          </ul>
        </div>
      </div>
    </div>
  );
}
