"""
Lightweight local real-time training and experiment metrics dashboard.

Global context:
    Serves a colorful live web UI at `http://127.0.0.1:<port>` reading
    `logs/live_metrics.jsonl` every second so SAE training curves (MSE, FVU,
    L0, dead latents), rotational recovery progress, and steering sweeps can be
    monitored in real time during GPU runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>GPhyT Neuron Interpretability — Live Metrics Dashboard</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
  h1 { color: #38bdf8; margin-top: 0; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 24px; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 16px; }
  .label { font-size: 12px; text-transform: uppercase; color: #94a3b8; letter-spacing: 0.06em; }
  .value { font-size: 26px; font-weight: 700; color: #f8fafc; margin-top: 6px; }
  canvas { width: 100%; height: 240px; background: #1e293b; border-radius: 12px; border: 1px solid #334155; }
  table { width: 100%; border-collapse: collapse; margin-top: 20px; background: #1e293b; border-radius: 12px; overflow: hidden; }
  th, td { padding: 10px 12px; border-bottom: 1px solid #334155; text-align: left; font-size: 13px; }
  th { color: #38bdf8; }
</style>
</head>
<body>
  <h1>GPhyT Neuron Interpretability — Real-Time Run Dashboard</h1>
  <div class="grid" id="cards"></div>
  <canvas id="chart" width="960" height="240"></canvas>
  <table><thead><tr><th>Time</th><th>Phase</th><th>Step</th><th>Metrics</th></tr></thead><tbody id="rows"></tbody></table>
<script>
async function refresh() {
  const res = await fetch('/api/metrics');
  const data = await res.json();
  const rows = data.events || [];
  const last = rows.length ? rows[rows.length - 1] : null;
  const cards = document.getElementById('cards');
  cards.innerHTML = '';
  const summary = last ? [
    ['Active Phase', last.phase],
    ['Latest Step', last.step],
    ['Val FVU / Metric', (last.val_fvu ?? last.nmse ?? last.target_shift ?? '—')],
    ['Total Events', rows.length],
  ] : [['Status', 'Waiting for live_metrics.jsonl events...']];
  for (const [k, v] of summary) {
    cards.innerHTML += `<div class="card"><div class="label">${k}</div><div class="value">${typeof v === 'number' ? v.toFixed(4) : v}</div></div>`;
  }
  const tbody = document.getElementById('rows');
  tbody.innerHTML = rows.slice(-20).reverse().map(r => {
    const rest = Object.fromEntries(Object.entries(r).filter(([k]) => !['timestamp','phase','step'].includes(k)));
    return `<tr><td>${r.timestamp.slice(11,19)}</td><td>${r.phase}</td><td>${r.step}</td><td><code>${JSON.stringify(rest)}</code></td></tr>`;
  }).join('');

  // Simple SVG-free canvas line chart of val_fvu or train_mse.
  const c = document.getElementById('chart');
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  const pts = rows.filter(r => typeof r.val_fvu === 'number' || typeof r.train_mse === 'number');
  if (pts.length > 1) {
    const ys = pts.map(p => p.val_fvu ?? p.train_mse);
    const minY = Math.min(...ys), maxY = Math.max(...ys) + 1e-9;
    ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2.5; ctx.beginPath();
    pts.forEach((p, i) => {
      const x = 30 + (i / (pts.length - 1)) * (c.width - 60);
      const y = (c.height - 30) - ((ys[i] - minY) / (maxY - minY)) * (c.height - 60);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }
}
refresh();
setInterval(refresh, 1500);
</script>
</body>
</html>
"""


def create_dashboard_app(logs_dir: Path, filename: str = "live_metrics.jsonl") -> FastAPI:
    """Create a FastAPI app serving the live HTML dashboard and `/api/metrics` endpoint."""
    app = FastAPI(title="GPhyT Neuron Interpretability Live Dashboard")
    metrics_file = logs_dir / filename

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return DASHBOARD_HTML

    @app.get("/api/metrics")
    def get_metrics() -> JSONResponse:
        events: List[Dict[str, Any]] = []
        if metrics_file.exists():
            with metrics_file.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            events.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
        return JSONResponse({"events": events[-500:]})

    return app
