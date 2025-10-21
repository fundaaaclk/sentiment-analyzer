// Drop this into: frontend/src/App.jsx
// Start dev server with: npm run dev
// Optional: set backend URL via VITE_API_URL in a .env file (defaults to http://localhost:8000)

import { useEffect, useMemo, useRef, useState } from "react";

const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

export default function App() {
  const [text, setText] = useState("");
  const [model, setModel] = useState("tfidf"); // "tfidf" | "bert"
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const textRef = useRef(null);

  // Fetch metrics periodically
  useEffect(() => {
    let mounted = true;
    const tick = async () => {
      try {
        const r = await fetch(`${API_BASE}/metrics`);
        if (!r.ok) return;
        const data = await r.json();
        if (mounted) setMetrics(data);
      } catch (_) {}
    };
    tick();
    const id = setInterval(tick, 10_000);
    return () => {
      mounted = false;
      clearInterval(id);
    };
  }, []);

  // Keyboard shortcut: Cmd/Ctrl+Enter to analyze
  useEffect(() => {
    const onKey = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        onAnalyze();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const disableAnalyze = useMemo(() => loading || !text.trim(), [loading, text]);

  const onAnalyze = async () => {
    if (disableAnalyze) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const r = await fetch(`${API_BASE}/predict?model=${model}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      if (!r.ok) throw new Error(`Request failed: ${r.status}`);
      const data = await r.json();
      setResult(data);
      setHistory((h) => [
        {
          ts: new Date().toISOString(),
          text: text.slice(0, 120),
          ...data,
        },
        ...h.slice(0, 9),
      ]);
      // focus back to textarea for fast iteration
      setTimeout(() => textRef.current?.focus(), 0);
    } catch (e) {
      setError(e.message || String(e));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gray-50 text-slate-900">
      <header className="mx-auto max-w-4xl px-4 py-6">
        <h1 className="text-3xl font-bold tracking-tight">Sentiment Analyzer</h1>
        <p className="text-sm text-slate-600 mt-1">Backend: <code>{API_BASE}</code></p>
      </header>

      <main className="mx-auto max-w-4xl px-4 pb-24">
        {/* Input Card */}
        <div className="bg-white rounded-2xl shadow-sm border border-slate-200 p-5">
          <div className="flex flex-col gap-3">
            <label className="text-sm font-medium text-slate-700">Review text</label>
            <textarea
              ref={textRef}
              value={text}
              onChange={(e) => setText(e.target.value)}
              rows={6}
              placeholder="Paste a review here…"
              className="w-full rounded-xl border border-slate-300 focus:outline-none focus:ring-2 focus:ring-slate-400 p-3 text-base"
            />

            <div className="flex flex-col sm:flex-row gap-3 items-start sm:items-center justify-between">
              <div className="flex items-center gap-3">
                <label className="text-sm text-slate-700">Model</label>
                <select
                  value={model}
                  onChange={(e) => setModel(e.target.value)}
                  className="rounded-lg border border-slate-300 p-2 text-sm bg-white"
                >
                  <option value="tfidf">TF‑IDF + Logistic Regression</option>
                  <option value="bert">DistilBERT (fine‑tuned)</option>
                </select>
              </div>

              <div className="flex items-center gap-3">
                <button
                  onClick={onAnalyze}
                  disabled={disableAnalyze}
                  className={`px-4 py-2 rounded-xl text-sm font-semibold shadow-sm transition active:scale-[.99] ${
                    disableAnalyze
                      ? "bg-slate-200 text-slate-500 cursor-not-allowed"
                      : "bg-slate-900 text-white hover:bg-black"
                  }`}
                  title="Cmd/Ctrl+Enter"
                >
                  {loading ? "Analyzing…" : "Analyze (⌘/Ctrl+Enter)"}
                </button>

                <button
                  onClick={() => { setText(""); setResult(null); setError(""); }}
                  className="px-3 py-2 rounded-xl text-sm font-medium border border-slate-300 bg-white hover:bg-slate-50"
                >
                  Clear
                </button>
              </div>
            </div>

            {error && (
              <div className="mt-2 text-sm text-red-600">❌ {error}</div>
            )}
          </div>
        </div>

        {/* Result & Metrics */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 mt-4">
          <div className="lg:col-span-2 bg-white rounded-2xl shadow-sm border border-slate-200 p-5">
            <h2 className="text-lg font-semibold">Result</h2>
            {!result ? (
              <p className="text-sm text-slate-600 mt-2">Run an analysis to see output here.</p>
            ) : (
              <div className="mt-3 grid grid-cols-2 sm:grid-cols-3 gap-3 text-sm">
                <Stat label="Label" value={result.label} />
                <Stat label="Score" value={typeof result.score === "number" ? result.score.toFixed(4) : "-"} />
                <Stat label="Latency (ms)" value={result.latency_ms} />
                <Stat label="Req size (B)" value={result.req_size} />
                <Stat label="Res size (B)" value={result.res_size} />
                <Stat label="Model" value={result.model || model} />
              </div>
            )}
          </div>

          <div className="bg-white rounded-2xl shadow-sm border border-slate-200 p-5">
            <h2 className="text-lg font-semibold">Service Metrics</h2>
            {!metrics || !metrics.count ? (
              <p className="text-sm text-slate-600 mt-2">No requests yet.</p>
            ) : (
              <div className="mt-3 grid grid-cols-2 gap-3 text-sm">
                <Stat label="Count" value={metrics.count} />
                <Stat label="Avg (ms)" value={metrics.latency_ms?.avg} />
                <Stat label="p50 (ms)" value={metrics.latency_ms?.p50} />
                <Stat label="p95 (ms)" value={metrics.latency_ms?.p95} />
                <Stat label="Req avg (B)" value={metrics.req_size?.avg} />
                <Stat label="Res avg (B)" value={metrics.res_size?.avg} />
              </div>
            )}
          </div>
        </div>

        {/* History */}
        <div className="bg-white rounded-2xl shadow-sm border border-slate-200 p-5 mt-4">
          <h2 className="text-lg font-semibold">History (last 10)</h2>
          {history.length === 0 ? (
            <p className="text-sm text-slate-600 mt-2">No history yet.</p>
          ) : (
            <ul className="mt-3 space-y-2">
              {history.map((h, i) => (
                <li key={i} className="border border-slate-200 rounded-xl p-3">
                  <div className="flex items-center justify-between text-xs text-slate-500">
                    <span>{new Date(h.ts).toLocaleTimeString()}</span>
                    <span className="uppercase tracking-wide px-2 py-0.5 rounded-full bg-slate-100 text-slate-700">{(h.model || model)}</span>
                  </div>
                  <p className="mt-1 text-sm text-slate-800 line-clamp-3">{h.text}</p>
                  <div className="mt-2 grid grid-cols-2 sm:grid-cols-5 gap-2 text-xs">
                    <Pill label={h.label} />
                    <Pill label={`score ${typeof h.score === "number" ? h.score.toFixed(3) : "-"}`} />
                    <Pill label={`lat ${h.latency_ms}ms`} />
                    <Pill label={`req ${h.req_size}B`} />
                    <Pill label={`res ${h.res_size}B`} />
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
      </main>
    </div>
  );
}

function Stat({ label, value }) {
  return (
    <div className="rounded-xl border border-slate-200 p-3">
      <div className="text-[11px] uppercase tracking-wide text-slate-500">{label}</div>
      <div className="text-base font-semibold mt-0.5">{value ?? "-"}</div>
    </div>
  );
}

function Pill({ label }) {
  return (
    <span className="inline-flex items-center gap-1 px-2 py-1 rounded-full bg-slate-100 text-slate-700 border border-slate-200">
      {label}
    </span>
  );
}
