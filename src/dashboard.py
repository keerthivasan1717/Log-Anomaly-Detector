"""FastAPI live dashboard streaming journalctl and scoring 15s windows with Autoencoder."""

from __future__ import annotations

import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from src.collector import LogEvent, capture_journal_to_jsonl, read_jsonl, stream_journalctl
from src.features import WindowFeatureExtractor
from src.models.autoencoder import AutoencoderDetector
from src.parser import LogParser


class LiveMonitorState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.status = "initializing"
        self.total_logs = 0
        self.num_clusters = 0
        self.threshold = 0.0
        self.windows: deque[dict] = deque(maxlen=60)
        self.alerts: deque[dict] = deque(maxlen=50)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "status": self.status,
                "total_logs": self.total_logs,
                "num_clusters": self.num_clusters,
                "threshold": round(self.threshold, 4),
                "windows": list(self.windows),
                "alerts": list(self.alerts),
            }


state = LiveMonitorState()


def _train_detector(
    normal_path: Path = Path("data/normal_train.jsonl"),
    window_sec: float = 15.0,
) -> tuple[LogParser, WindowFeatureExtractor, AutoencoderDetector]:
    if not normal_path.exists():
        capture_journal_to_jsonl(normal_path, lines=5000)

    events = list(read_jsonl(normal_path))
    n = len(events)
    train_events = events[: int(n * 0.75)]
    cal_events = events[int(n * 0.75) :]

    parser = LogParser()
    train_parsed = [parser.parse(e.message, unit=e.unit) for e in train_events]
    cal_parsed = [parser.parse(e.message, unit=e.unit) for e in cal_events]

    extractor = WindowFeatureExtractor(window_sec=window_sec, stride_sec=5.0)
    extractor.fit_vocab(train_parsed)

    X_train = np.vstack([w.features for w in extractor.transform_stream(train_events, train_parsed)])
    X_cal = np.vstack([w.features for w in extractor.transform_stream(cal_events, cal_parsed)])

    detector = AutoencoderDetector(input_dim=extractor.feature_dim, epochs=30)
    detector.fit(X_train, threshold_percentile=95.0, X_cal=X_cal)
    return parser, extractor, detector


def _monitor_loop() -> None:
    parser, extractor, detector = _train_detector()
    with state.lock:
        state.threshold = detector.threshold
        state.num_clusters = parser.num_clusters
        state.status = "streaming"

    buffer: deque[tuple[LogEvent, object]] = deque(maxlen=5000)
    last_score_ts = time.time()

    def _score_now() -> None:
        now = time.time()
        cutoff = now - extractor.window_sec
        with state.lock:
            recent = [(ev, p) for ev, p in buffer if ev.timestamp >= cutoff]
        if not recent:
            return
        evs, prs = zip(*recent)
        win = extractor.extract_window(evs, prs, cutoff, now)
        score = float(detector.score(win.features.reshape(1, -1))[0])
        is_anom = score > detector.threshold
        entry = {
            "timestamp": round(now, 2),
            "time_str": time.strftime("%H:%M:%S", time.localtime(now)),
            "score": round(score, 4),
            "threshold": round(detector.threshold, 4),
            "is_anomaly": is_anom,
            "num_logs": win.num_logs,
            "top_templates": win.top_templates,
        }
        with state.lock:
            state.num_clusters = parser.num_clusters
            state.windows.append(entry)
            if is_anom:
                state.alerts.appendleft(entry)

    for ev in stream_journalctl(follow=True, lines=20):
        if state._stop_event.is_set():
            break
        parsed = parser.parse(ev.message, unit=ev.unit)
        with state.lock:
            state.total_logs += 1
            buffer.append((ev, parsed))
        if time.time() - last_score_ts >= extractor.stride_sec:
            _score_now()
            last_score_ts = time.time()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state._stop_event.clear()
    state._thread = threading.Thread(target=_monitor_loop, daemon=True)
    state._thread.start()
    yield
    state._stop_event.set()


app = FastAPI(title="Linux Log Anomaly Detector", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "monitor_status": state.status}


@app.get("/api/state")
def get_state() -> dict:
    return state.snapshot()


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Linux Log Anomaly Detector</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
    h1 { margin: 0 0 16px; font-size: 1.5rem; }
    .cards { display: grid; grid-template-columns: repeat(4, minmax(140px, 1fr)); gap: 12px; margin-bottom: 24px; }
    .card { background: #1e293b; padding: 16px; border-radius: 8px; border: 1px solid #334155; }
    .label { font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; }
    .value { font-size: 1.5rem; font-weight: 700; margin-top: 4px; }
    .panel { background: #1e293b; padding: 16px; border-radius: 8px; border: 1px solid #334155; margin-bottom: 20px; }
    .bars { display: flex; align-items: flex-end; gap: 4px; height: 120px; padding-top: 12px; }
    .bar { flex: 1; background: #38bdf8; border-radius: 2px 2px 0 0; min-width: 6px; }
    .bar.anom { background: #ef4444; }
    .alert { border-left: 4px solid #ef4444; background: #0f172a; padding: 10px 12px; margin-bottom: 8px; border-radius: 4px; }
    code { font-size: 0.8rem; color: #cbd5e1; display: block; margin-top: 4px; }
  </style>
</head>
<body>
  <h1>Linux Log Anomaly Detector (Live journalctl + Drain3 + Autoencoder)</h1>
  <div class="cards">
    <div class="card"><div class="label">Status</div><div class="value" id="status">-</div></div>
    <div class="card"><div class="label">Logs Parsed</div><div class="value" id="logs">0</div></div>
    <div class="card"><div class="label">Drain3 Templates</div><div class="value" id="clusters">0</div></div>
    <div class="card"><div class="label">Threshold (p95 MSE)</div><div class="value" id="thresh">0</div></div>
  </div>
  <div class="panel">
    <div class="label">Recent 15s Window Anomaly Scores (Red = Alert)</div>
    <div class="bars" id="bars"></div>
  </div>
  <div class="panel">
    <div class="label">Recent Alerts</div>
    <div id="alerts" style="margin-top: 10px;">No alerts yet.</div>
  </div>
  <script>
    async function refresh() {
      const r = await fetch('/api/state');
      const d = await r.json();
      document.getElementById('status').textContent = d.status;
      document.getElementById('logs').textContent = d.total_logs;
      document.getElementById('clusters').textContent = d.num_clusters;
      document.getElementById('thresh').textContent = d.threshold;

      const maxScore = Math.max(d.threshold * 1.5, ...d.windows.map(w => w.score), 0.1);
      document.getElementById('bars').innerHTML = d.windows.map(w => {
        const h = Math.max(4, Math.min(100, (w.score / maxScore) * 100));
        return `<div class="bar ${w.is_anomaly ? 'anom' : ''}" style="height:${h}%" title="${w.time_str} | score=${w.score} | logs=${w.num_logs}"></div>`;
      }).join('');

      document.getElementById('alerts').innerHTML = d.alerts.length
        ? d.alerts.map(a => `<div class="alert"><strong>${a.time_str}</strong> — MSE: ${a.score} (threshold ${a.threshold}, ${a.num_logs} logs)<code>${(a.top_templates || []).join(' | ')}</code></div>`).join('')
        : 'No alerts yet.';
    }
    refresh();
    setInterval(refresh, 2000);
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return DASHBOARD_HTML

