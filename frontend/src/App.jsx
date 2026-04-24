import { useState } from "react";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL;

const PRIORITY_STYLES = {
  urgent: "priority-badge urgent",
  normal: "priority-badge normal",
  low: "priority-badge low",
};

function formatLatency(value) {
  const latency = Number(value);
  return Number.isFinite(latency) ? `${latency.toFixed(2)} ms` : "N/A";
}

function formatCost(value) {
  const cost = Number(value);
  return Number.isFinite(cost) ? `$${cost.toFixed(6)}` : "N/A";
}

function formatConfidence(value) {
  const confidence = Number(value);
  return Number.isFinite(confidence) ? `${(confidence * 100).toFixed(1)}%` : "N/A";
}

function formatSimilarity(value) {
  const similarity = Number(value);
  return Number.isFinite(similarity) ? similarity.toFixed(3) : "N/A";
}

function getPriorityClass(label) {
  const normalizedLabel = String(label || "").trim().toLowerCase();
  return PRIORITY_STYLES[normalizedLabel] || "priority-badge normal";
}

function getPriorityLabel(label) {
  const normalizedLabel = String(label || "").trim().toUpperCase();
  return normalizedLabel || "UNKNOWN";
}

function getMetadataText(source, keys) {
  const metadata = source?.metadata || {};
  for (const key of keys) {
    const value = metadata[key];
    if (value === null || value === undefined) {
      continue;
    }

    const parsed = String(value).trim();
    if (parsed) {
      return parsed;
    }
  }
  return "";
}

function getSourceQuestion(source) {
  return (
    getMetadataText(source, [
      "question",
      "question_clean",
      "ticket_text",
      "message",
      "description",
      "body",
    ]) ||
    source?.text ||
    "Question not available."
  );
}

function getSourceResponse(source) {
  return (
    getMetadataText(source, [
      "response",
      "response_clean",
      "answer",
      "resolution",
      "reply",
    ]) || "Response not available."
  );
}

function renderMetricChip(label, value) {
  return (
    <span className="metric-chip">
      <span className="metric-label">{label}</span>
      <span className="metric-value">{value}</span>
    </span>
  );
}

function App() {
  const [text, setText] = useState("I was charged twice and no one is responding");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function handleCompare() {
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const res = await fetch(`${API_URL}/compare`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ text }),
      });

      if (!res.ok) {
        const errorData = await res.json().catch(() => null);
        throw new Error(errorData?.detail || `Request failed with status ${res.status}`);
      }

      const data = await res.json();
      setResult(data);
    } catch (err) {
      setError(err.message || "Something went wrong");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app-shell">
      <div className="background-orb orb-a" />
      <div className="background-orb orb-b" />
      <main className="page">
        <header className="header-card">
          <p className="eyebrow">Support Analytics Dashboard</p>
          <h1>Decision Intelligence Assistant</h1>
          <p className="subtitle">
            Compare RAG, non-RAG, ML priority, and LLM zero-shot priority.
          </p>
        </header>

        <section className="input-card">
          <label className="input-label" htmlFor="ticket-input">
            Ticket Text
          </label>
          <textarea
            id="ticket-input"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Enter a customer support ticket..."
          />
          <div className="input-footer">
            <p className="input-hint">
              Submit one ticket to compare output quality, priority prediction, latency, and cost.
            </p>
            <button className="compare-button" onClick={handleCompare} disabled={loading || !text.trim()}>
              {loading ? (
                <>
                  <span className="button-spinner" aria-hidden="true" />
                  Running Comparison
                </>
              ) : (
                "Compare Approaches"
              )}
            </button>
          </div>
        </section>

        {loading && (
          <section className="loading-card" role="status" aria-live="polite">
            <span className="loading-spinner" aria-hidden="true" />
            <div>
              <p className="loading-title">Analyzing your ticket</p>
              <p className="loading-subtitle">
                Retrieving similar tickets, generating responses, and evaluating priority levels.
              </p>
            </div>
          </section>
        )}

        {error && <p className="error">{error}</p>}

        {result && (
          <section className="results-grid">
            <article className="card">
              <h2>RAG Answer</h2>
              <p className="card-body">{result.rag_answer.answer}</p>
              <div className="chip-row">
                {renderMetricChip("Latency", formatLatency(result.rag_answer.latency_ms))}
                {renderMetricChip("Cost", formatCost(result.rag_answer.cost_usd))}
              </div>
            </article>

            <article className="card">
              <h2>Non-RAG Answer</h2>
              <p className="card-body">{result.non_rag_answer.answer}</p>
              <div className="chip-row">
                {renderMetricChip("Latency", formatLatency(result.non_rag_answer.latency_ms))}
                {renderMetricChip("Cost", formatCost(result.non_rag_answer.cost_usd))}
              </div>
            </article>

            <article className="card">
              <h2>ML Priority</h2>
              <div className="priority-row">
                <span className={getPriorityClass(result.ml_priority_prediction.label)}>
                  {getPriorityLabel(result.ml_priority_prediction.label)}
                </span>
              </div>
              <div className="chip-row">
                {renderMetricChip("Latency", formatLatency(result.ml_priority_prediction.latency_ms))}
                {renderMetricChip("Cost", formatCost(result.ml_priority_prediction.cost_usd))}
              </div>
            </article>

            <article className="card">
              <h2>LLM Zero-Shot Priority</h2>
              <div className="priority-row">
                <span className={getPriorityClass(result.llm_zero_shot_priority_prediction.label)}>
                  {getPriorityLabel(result.llm_zero_shot_priority_prediction.label)}
                </span>
              </div>
              <p className="card-body muted">{result.llm_zero_shot_priority_prediction.reason}</p>
              <div className="chip-row">
                {renderMetricChip(
                  "Confidence",
                  formatConfidence(result.llm_zero_shot_priority_prediction.confidence)
                )}
                {renderMetricChip("Latency", formatLatency(result.llm_zero_shot_priority_prediction.latency_ms))}
                {renderMetricChip("Cost", formatCost(result.llm_zero_shot_priority_prediction.cost_usd))}
              </div>
            </article>

            <section className="card sources-card">
              <div className="sources-header">
                <h2>Retrieved Sources</h2>
                <span className="source-count">
                  {(result.rag_answer.retrieved_contexts || []).length} Sources
                </span>
              </div>
              <div className="sources-grid">
                {(result.rag_answer.retrieved_contexts || []).length === 0 && (
                  <p className="empty-text">No relevant sources were retrieved for this ticket.</p>
                )}
                {(result.rag_answer.retrieved_contexts || []).map((source, index) => (
                  <article className="source-card" key={index}>
                    <div className="source-head">
                      <p className="source-title">Source {index + 1}</p>
                      {renderMetricChip("Similarity", formatSimilarity(source.similarity_score))}
                    </div>
                    <div className="source-field">
                      <h3>Question</h3>
                      <p>{getSourceQuestion(source)}</p>
                    </div>
                    <div className="source-field">
                      <h3>Response</h3>
                      <p>{getSourceResponse(source)}</p>
                    </div>
                  </article>
                ))}
              </div>
            </section>
          </section>
        )}
      </main>
    </div>
  );
}

export default App;
