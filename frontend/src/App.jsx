import { useState } from "react";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL;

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
    <div className="page">
      <h1>Decision Intelligence Assistant</h1>
      <p className="subtitle">
        Compare RAG, non-RAG, ML priority, and LLM zero-shot priority.
      </p>

      <div className="input-card">
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Enter a customer support ticket..."
        />
        <button onClick={handleCompare} disabled={loading || !text.trim()}>
          {loading ? "Comparing..." : "Compare"}
        </button>
      </div>

      {error && <p className="error">{error}</p>}

      {result && (
        <div className="results">
          <div className="card">
            <h2>RAG Answer</h2>
            <p>{result.rag_answer.answer}</p>
            <span>Latency: {result.rag_answer.latency_ms} ms</span>
            <span>Cost: ${result.rag_answer.cost_usd}</span>
          </div>

          <div className="card">
            <h2>Non-RAG Answer</h2>
            <p>{result.non_rag_answer.answer}</p>
            <span>Latency: {result.non_rag_answer.latency_ms} ms</span>
            <span>Cost: ${result.non_rag_answer.cost_usd}</span>
          </div>

          <div className="card">
            <h2>ML Priority</h2>
            <p className="label">{result.ml_priority_prediction.label}</p>
            <span>Latency: {result.ml_priority_prediction.latency_ms} ms</span>
            <span>Cost: ${result.ml_priority_prediction.cost_usd}</span>
          </div>

          <div className="card">
            <h2>LLM Zero-Shot Priority</h2>
            <p className="label">{result.llm_zero_shot_priority_prediction.label}</p>
            <p>{result.llm_zero_shot_priority_prediction.reason}</p>
            <span>Confidence: {result.llm_zero_shot_priority_prediction.confidence}</span>
            <span>Latency: {result.llm_zero_shot_priority_prediction.latency_ms} ms</span>
            <span>Cost: ${result.llm_zero_shot_priority_prediction.cost_usd}</span>
          </div>

          <div className="sources">
            <h2>Retrieved Sources</h2>
            {result.rag_answer.retrieved_contexts.map((source, index) => (
              <div className="source-card" key={index}>
                <h3>Source {index + 1}</h3>
                <p>{source.text}</p>
                <span>Similarity: {source.similarity_score.toFixed(3)}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export default App;