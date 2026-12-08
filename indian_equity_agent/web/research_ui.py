"""Clean, minimal, research-first web interface HTML/CSS/JS renderer for ApexQuant."""

RESEARCH_WORKSTATION_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>ApexQuant — Quantitative Research Workstation</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    :root {
      --bg: #0b0e14;
      --surface: #121721;
      --surface-alt: #171e2b;
      --border: #252f42;
      --text: #e6ebf4;
      --muted: #8b9bb4;
      --accent: #38bdf8;
      --ok: #22c55e;
      --warn: #f59e0b;
      --bad: #ef4444;
    }
    body {
      background: var(--bg);
      color: var(--text);
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      font-size: 14px;
      line-height: 1.5;
    }
    .mono { font-family: "IBM Plex Mono", "JetBrains Mono", ui-monospace, monospace; }
    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
    }
    .nav-btn.active {
      background: var(--surface-alt);
      color: var(--text);
      border-left: 2px solid var(--accent);
    }
    table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
    th { text-align: left; color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; border-bottom: 1px solid var(--border); padding: 10px 12px; }
    td { border-bottom: 1px solid #1d2534; padding: 9px 12px; font-size: 13px; }
  </style>
</head>
<body class="min-h-screen flex flex-col">

  <!-- Top Status Bar -->
  <header class="border-b border-[#252f42] bg-[#0e131b] px-6 py-3 flex flex-wrap items-center justify-between gap-4">
    <div class="flex items-center gap-3">
      <div class="w-2.5 h-2.5 rounded-full bg-emerald-500" id="hdr-status-dot"></div>
      <span class="font-semibold tracking-wide text-sm uppercase">ApexQuant Research Workstation</span>
      <span class="text-xs px-2 py-0.5 rounded bg-[#1a2232] text-[#8b9bb4] border border-[#252f42] mono" id="hdr-mode-badge">RESEARCH_MODE</span>
    </div>
    <div class="flex items-center gap-4 text-xs text-[#8b9bb4] mono">
      <span id="hdr-time">IST --:--:--</span>
      <span id="hdr-storage">Storage: Loading...</span>
      <span class="px-2 py-0.5 rounded border border-amber-500/40 text-amber-300" id="hdr-exec-guard">Live Trading: LOCKED</span>
    </div>
  </header>

  <div class="flex-1 flex flex-col lg:flex-row">
    <!-- Left Navigation Sidebar -->
    <aside class="w-full lg:w-64 border-b lg:border-b-0 lg:border-r border-[#252f42] bg-[#0e131b] p-3 space-y-1">
      <div class="text-xs font-semibold uppercase tracking-wider text-[#8b9bb4] px-3 py-2">Research Workspace</div>
      <button onclick="showTab('dashboard')" id="nav-dashboard" class="nav-btn active w-full text-left px-3 py-2 rounded text-sm text-[#8b9bb4] hover:text-white">Dashboard Overview</button>
      <button onclick="showTab('intelligence')" id="nav-intelligence" class="nav-btn w-full text-left px-3 py-2 rounded text-sm text-[#8b9bb4] hover:text-white">Market Intelligence</button>
      <button onclick="showTab('research')" id="nav-research" class="nav-btn w-full text-left px-3 py-2 rounded text-sm text-[#8b9bb4] hover:text-white">Quantitative Research</button>
      <button onclick="showTab('models')" id="nav-models" class="nav-btn w-full text-left px-3 py-2 rounded text-sm text-[#8b9bb4] hover:text-white">Model Laboratory</button>
      <button onclick="showTab('backtest')" id="nav-backtest" class="nav-btn w-full text-left px-3 py-2 rounded text-sm text-[#8b9bb4] hover:text-white">Backtesting Laboratory</button>
      <button onclick="showTab('observatory')" id="nav-observatory" class="nav-btn w-full text-left px-3 py-2 rounded text-sm text-[#8b9bb4] hover:text-white">Data Observatory</button>
      <button onclick="showTab('audit')" id="nav-audit" class="nav-btn w-full text-left px-3 py-2 rounded text-sm text-[#8b9bb4] hover:text-white">Audit & System Health</button>
    </aside>

    <!-- Main Content Viewport -->
    <main class="flex-1 p-6 max-w-7xl space-y-6">

      <!-- SECTION 1: DASHBOARD -->
      <section id="tab-dashboard" class="space-y-6">
        <div>
          <h1 class="text-xl font-semibold">System Overview & Telemetry</h1>
          <p class="text-xs text-[#8b9bb4] mt-1">All counts and evaluations reflect persisted artifacts and actual analytical computation. Zero synthetic performance claims.</p>
        </div>
        <div class="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <div class="panel p-4"><div class="text-xs text-[#8b9bb4]">Versioned Datasets</div><div class="text-2xl font-semibold mono mt-1" id="ov-datasets">0</div></div>
          <div class="panel p-4"><div class="text-xs text-[#8b9bb4]">Tracked Experiments</div><div class="text-2xl font-semibold mono mt-1" id="ov-experiments">0</div></div>
          <div class="panel p-4"><div class="text-xs text-[#8b9bb4]">Registered Models</div><div class="text-2xl font-semibold mono mt-1" id="ov-models">0</div></div>
          <div class="panel p-4"><div class="text-xs text-[#8b9bb4]">Classified Events</div><div class="text-2xl font-semibold mono mt-1" id="ov-events">0</div></div>
        </div>
        <div class="panel p-4">
          <h2 class="text-sm font-semibold mb-3">Latest Recorded Experiments</h2>
          <div id="ov-exp-table" class="overflow-x-auto text-xs text-[#8b9bb4]">Loading experiments...</div>
        </div>
      </section>

      <!-- SECTION 2: MARKET INTELLIGENCE -->
      <section id="tab-intelligence" class="hidden space-y-6">
        <div>
          <h1 class="text-xl font-semibold">Market & Event Intelligence</h1>
          <p class="text-xs text-[#8b9bb4] mt-1">Granular 14-class financial taxonomy with entity disambiguation and separation of event time vs publication time.</p>
        </div>
        <div class="panel p-4 space-y-3">
          <h2 class="text-sm font-semibold">Classify Corporate Disclosure / Headline</h2>
          <div class="grid grid-cols-1 md:grid-cols-3 gap-3">
            <input id="evt-title" type="text" placeholder="e.g. TCS Q3 net profit beats estimates on strong order book" class="md:col-span-2 bg-[#0b0e14] border border-[#252f42] rounded px-3 py-2 text-sm">
            <select id="evt-source" class="bg-[#0b0e14] border border-[#252f42] rounded px-3 py-2 text-sm">
              <option value="nse_exchange">NSE Exchange Filing</option>
              <option value="reuters">Reuters</option>
              <option value="economic_times">Economic Times</option>
              <option value="google_rss">Google RSS</option>
            </select>
          </div>
          <button onclick="classifyEvent()" class="px-4 py-2 rounded bg-sky-600 hover:bg-sky-500 text-white text-xs font-semibold">Classify & Persist Event</button>
          <div id="evt-result" class="text-xs mono text-[#8b9bb4]"></div>
        </div>
        <div class="panel p-4">
          <h2 class="text-sm font-semibold mb-3">Stored Event Timeline</h2>
          <div id="evt-list" class="overflow-x-auto text-xs">Loading events...</div>
        </div>
      </section>

      <!-- SECTION 3: QUANTITATIVE RESEARCH -->
      <section id="tab-research" class="hidden space-y-6">
        <div>
          <h1 class="text-xl font-semibold">Quantitative Research & Hypothesis Workbench</h1>
          <p class="text-xs text-[#8b9bb4] mt-1">Chronological out-of-sample evaluation with strict purge gap, baseline benchmark, and statistical tests.</p>
        </div>
        <div class="panel p-4 space-y-4">
          <div class="grid grid-cols-2 md:grid-cols-5 gap-3">
            <div><label class="text-xs text-[#8b9bb4]">Symbol</label><input id="hyp-symbol" value="RELIANCE.NS" class="w-full bg-[#0b0e14] border border-[#252f42] rounded px-3 py-1.5 mt-1 mono text-xs"></div>
            <div><label class="text-xs text-[#8b9bb4]">History Days</label><input id="hyp-days" type="number" value="200" class="w-full bg-[#0b0e14] border border-[#252f42] rounded px-3 py-1.5 mt-1 mono text-xs"></div>
            <div><label class="text-xs text-[#8b9bb4]">Forward Horizon</label><input id="hyp-horizon" type="number" value="5" class="w-full bg-[#0b0e14] border border-[#252f42] rounded px-3 py-1.5 mt-1 mono text-xs"></div>
            <div><label class="text-xs text-[#8b9bb4]">Model Family</label>
              <select id="hyp-model" class="w-full bg-[#0b0e14] border border-[#252f42] rounded px-3 py-1.5 mt-1 text-xs">
                <option value="logistic_regression">Logistic Regression (L2)</option>
                <option value="random_forest">Random Forest Stumps</option>
                <option value="gradient_boosting">Gradient Boosted Stumps</option>
              </select>
            </div>
            <div><label class="text-xs text-[#8b9bb4]">Data Feed</label>
              <select id="hyp-mock" class="w-full bg-[#0b0e14] border border-[#252f42] rounded px-3 py-1.5 mt-1 text-xs">
                <option value="true">Sample Synthetic Feed</option>
                <option value="false">Yahoo Finance (NSE)</option>
              </select>
            </div>
          </div>
          <button onclick="runHypothesisExperiment()" class="px-4 py-2 rounded bg-sky-600 hover:bg-sky-500 text-white text-xs font-semibold">Run Chronological Experiment</button>
          <div id="hyp-output" class="text-xs space-y-3"></div>
        </div>
      </section>

      <!-- SECTION 4: MODEL LABORATORY -->
      <section id="tab-models" class="hidden space-y-6">
        <div>
          <h1 class="text-xl font-semibold">Model Registry & Calibration Laboratory</h1>
          <p class="text-xs text-[#8b9bb4] mt-1">Model versions, classification/probability calibration metrics (Brier, ECE, Log Loss), baseline lift, and permutation attribution.</p>
        </div>
        <div class="panel p-4">
          <div id="mdl-table" class="overflow-x-auto text-xs">Loading model registry...</div>
        </div>
      </section>

      <!-- SECTION 5: BACKTESTING LABORATORY -->
      <section id="tab-backtest" class="hidden space-y-6">
        <div>
          <h1 class="text-xl font-semibold">Backtesting & Robustness Laboratory</h1>
          <p class="text-xs text-[#8b9bb4] mt-1">Next-bar-open walk-forward simulation, buy-and-hold benchmark comparison, Indian statutory cost sensitivity, and regime attribution.</p>
        </div>
        <div class="panel p-4 space-y-4">
          <div class="grid grid-cols-2 md:grid-cols-5 gap-3">
            <div><label class="text-xs text-[#8b9bb4]">Symbol</label><input id="bt-symbol" value="RELIANCE.NS" class="w-full bg-[#0b0e14] border border-[#252f42] rounded px-3 py-1.5 mt-1 mono text-xs"></div>
            <div><label class="text-xs text-[#8b9bb4]">Strategy</label>
              <select id="bt-strategy" class="w-full bg-[#0b0e14] border border-[#252f42] rounded px-3 py-1.5 mt-1 text-xs">
                <option value="trend_following">Trend Following (EMA+ADX+ST)</option>
                <option value="momentum_breakout">Momentum Breakout</option>
                <option value="mean_reversion">Mean Reversion</option>
                <option value="volatility_breakout">Volatility Breakout</option>
                <option value="vwap_reversion">VWAP Reversion</option>
              </select>
            </div>
            <div><label class="text-xs text-[#8b9bb4]">Days</label><input id="bt-days" type="number" value="220" class="w-full bg-[#0b0e14] border border-[#252f42] rounded px-3 py-1.5 mt-1 mono text-xs"></div>
            <div><label class="text-xs text-[#8b9bb4]">Execution Fill</label>
              <select id="bt-timing" class="w-full bg-[#0b0e14] border border-[#252f42] rounded px-3 py-1.5 mt-1 text-xs">
                <option value="next_open">Next Bar Open</option>
                <option value="close">Signal Bar Close</option>
              </select>
            </div>
            <div><label class="text-xs text-[#8b9bb4]">Data Feed</label>
              <select id="bt-mock" class="w-full bg-[#0b0e14] border border-[#252f42] rounded px-3 py-1.5 mt-1 text-xs">
                <option value="true">Sample Synthetic Feed</option>
                <option value="false">Yahoo Finance (NSE)</option>
              </select>
            </div>
          </div>
          <button onclick="runBacktestLab()" class="px-4 py-2 rounded bg-sky-600 hover:bg-sky-500 text-white text-xs font-semibold">Run Historical Simulation</button>
          <div id="bt-output" class="space-y-4"></div>
        </div>
      </section>

      <!-- SECTION 6: DATA OBSERVATORY -->
      <section id="tab-observatory" class="hidden space-y-6">
        <div>
          <h1 class="text-xl font-semibold">Data Observatory & Quality Telemetry</h1>
          <p class="text-xs text-[#8b9bb4] mt-1">Provider reliability scores, versioned dataset SHA-256 lineage, missingness, duplicate removal, and staleness tracking.</p>
        </div>
        <div class="panel p-4" id="obs-providers">Loading providers...</div>
        <div class="panel p-4" id="obs-datasets">Loading datasets...</div>
      </section>

      <!-- SECTION 7: AUDIT & SYSTEM HEALTH -->
      <section id="tab-audit" class="hidden space-y-6">
        <div>
          <h1 class="text-xl font-semibold">Audit Trail & Operational Safeguards</h1>
          <p class="text-xs text-[#8b9bb4] mt-1">Immutable SQLite audit events, deterministic risk engine decisions, and data lineage.</p>
        </div>
        <div class="panel p-4" id="aud-decisions">Loading audit logs...</div>
      </section>

    </main>
  </div>

  <script>
    const tabs = ['dashboard', 'intelligence', 'research', 'models', 'backtest', 'observatory', 'audit'];
    function showTab(name) {
      tabs.forEach(t => {
        document.getElementById('tab-' + t).classList.toggle('hidden', t !== name);
        document.getElementById('nav-' + t).classList.toggle('active', t === name);
      });
      if (name === 'dashboard') loadOverview();
      if (name === 'intelligence') loadEvents();
      if (name === 'models') loadModels();
      if (name === 'observatory') loadObservatory();
      if (name === 'audit') loadAudit();
    }

    async function loadOverview() {
      const r = await fetch('/api/research/overview');
      const d = await r.json();
      document.getElementById('hdr-time').textContent = 'IST ' + (d.timestamp_ist || '').slice(11, 19);
      document.getElementById('hdr-mode-badge').textContent = d.system.research_mode ? 'RESEARCH_MODE' : 'PRODUCTION_MODE';
      document.getElementById('hdr-exec-guard').textContent = d.system.allow_live_execution ? 'Live Exec: ENABLED' : 'Live Trading: LOCKED';
      document.getElementById('hdr-storage').textContent = `Store: ${d.system.storage.metadata_backend} / ${d.system.storage.analytical_engine} (${d.system.storage.dataset_format})`;
      document.getElementById('ov-datasets').textContent = d.counts.datasets;
      document.getElementById('ov-experiments').textContent = d.counts.experiments;
      document.getElementById('ov-models').textContent = d.counts.registered_models;
      document.getElementById('ov-events').textContent = d.counts.events;

      const exps = d.latest_experiments || [];
      if (exps.length === 0) {
        document.getElementById('ov-exp-table').innerHTML = '<div class="text-xs text-[#8b9bb4]">No persisted experiments yet. Run an evaluation in Quantitative Research.</div>';
        return;
      }
      document.getElementById('ov-exp-table').innerHTML = `<table><thead><tr><th>Experiment</th><th>Dataset</th><th>Summary</th><th>Status</th></tr></thead><tbody>${
        exps.map(e => `<tr><td class="mono">${e.experiment_name}</td><td class="mono">${e.dataset_version}</td><td>${e.results_summary}</td><td class="mono">${e.epistemic_status}</td></tr>`).join('')
      }</tbody></table>`;
    }

    async function loadEvents() {
      const r = await fetch('/api/research/intelligence');
      const d = await r.json();
      const evs = d.events || [];
      document.getElementById('evt-list').innerHTML = evs.length ? `<table><thead><tr><th>Pub Time</th><th>Company</th><th>Category</th><th>Sentiment</th><th>Reliability</th><th>Description</th></tr></thead><tbody>${
        evs.map(e => `<tr><td class="mono">${(e.publication_timestamp||'').slice(0,16)}</td><td class="mono">${e.company_id}</td><td class="mono">${e.event_category}</td><td class="mono">${e.sentiment_score.toFixed(2)}</td><td class="mono">${e.source_reliability.toFixed(2)}</td><td>${e.event_description}</td></tr>`).join('')
      }</tbody></table>` : '<div class="text-[#8b9bb4]">No stored events yet.</div>';
    }

    async function classifyEvent() {
      const title = document.getElementById('evt-title').value;
      const source = document.getElementById('evt-source').value;
      const r = await fetch('/api/research/intelligence/classify', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({title, source, persist: true})
      });
      const d = await r.json();
      document.getElementById('evt-result').textContent = JSON.stringify(d.event, null, 2);
      loadEvents();
    }

    async function runHypothesisExperiment() {
      const out = document.getElementById('hyp-output');
      out.innerHTML = '<div class="text-[#8b9bb4]">Running chronological evaluation & bootstrap tests...</div>';
      const body = {
        symbol: document.getElementById('hyp-symbol').value,
        days: Number(document.getElementById('hyp-days').value),
        horizon_bars: Number(document.getElementById('hyp-horizon').value),
        model_family: document.getElementById('hyp-model').value,
        use_mock: document.getElementById('hyp-mock').value === 'true'
      };
      const r = await fetch('/api/research/hypothesis/evaluate', {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
      });
      const d = await r.json();
      if (!r.ok) { out.innerHTML = `<div class="text-red-400">${d.detail || 'Evaluation failed'}</div>`; return; }
      const m = d.model_metadata.metrics || {};
      const t = d.conditional_return_test.welch_t_test || {};
      out.innerHTML = `
        <div class="p-3 bg-[#0b0e14] border border-[#252f42] rounded space-y-2">
          <div class="mono text-sky-400">${d.data_source_type} | Experiment: ${d.experiment.experiment_id}</div>
          <div>${d.experiment.results_summary}</div>
          <div class="grid grid-cols-2 md:grid-cols-4 gap-3 pt-2 mono">
            <div>ROC-AUC: ${(m.roc_auc||0).toFixed(3)}</div>
            <div>Baseline AUC: ${(m.baseline_roc_auc||0).toFixed(3)}</div>
            <div>Log Loss: ${(m.log_loss||0).toFixed(3)}</div>
            <div>Welch p-val: ${(t.p_value||1).toFixed(4)}</div>
          </div>
          <div class="text-[#8b9bb4]">Regime: ${d.latest_regime ? d.latest_regime.regime_label : 'N/A'} | Limitations: ${(d.experiment.limitations||[]).join(' ; ')}</div>
        </div>`;
    }

    async function loadModels() {
      const r = await fetch('/api/research/models');
      const d = await r.json();
      const mdls = d.models || [];
      document.getElementById('mdl-table').innerHTML = mdls.length ? `<table><thead><tr><th>Model ID</th><th>Family</th><th>ROC-AUC</th><th>Lift vs Baseline</th><th>Brier / ECE</th><th>Top Feature</th></tr></thead><tbody>${
        mdls.map(m => {
          const topF = Object.entries(m.feature_importance || {})[0];
          return `<tr><td class="mono">${m.model_id}</td><td>${m.model_family}</td><td class="mono">${(m.metrics.roc_auc||0).toFixed(3)}</td><td class="mono">${(m.metrics.auc_lift_over_baseline||0).toFixed(3)}</td><td class="mono">${(m.calibration_metrics.brier_score||0).toFixed(3)} / ${(m.calibration_metrics.ece||0).toFixed(3)}</td><td class="mono">${topF ? topF[0] + ' (' + topF[1] + ')' : 'N/A'}</td></tr>`;
        }).join('')
      }</tbody></table>` : '<div class="text-[#8b9bb4]">No models registered yet.</div>';
    }

    function renderEquitySvg(eq, bm) {
      if (!eq || eq.length < 2) return '';
      const W = 720, H = 180, P = 16;
      const allV = eq.concat(bm || []);
      const mn = Math.min(...allV), mx = Math.max(...allV);
      const span = Math.max(1e-6, mx - mn);
      const pts = (arr) => arr.map((v, i) => `${(P + (i / (arr.length - 1)) * (W - 2*P)).toFixed(1)},${(H - P - ((v - mn)/span)*(H - 2*P)).toFixed(1)}`).join(' ');
      return `<svg viewBox="0 0 ${W} ${H}" class="w-full h-44 bg-[#0b0e14] border border-[#252f42] rounded">
        ${bm && bm.length === eq.length ? `<polyline fill="none" stroke="#64748b" stroke-width="1.5" stroke-dasharray="4 3" points="${pts(bm)}"/>` : ''}
        <polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${pts(eq)}"/>
      </svg>`;
    }

    async function runBacktestLab() {
      const out = document.getElementById('bt-output');
      out.innerHTML = '<div class="text-[#8b9bb4]">Running walk-forward historical simulation & sensitivity sweeps...</div>';
      const body = {
        symbol: document.getElementById('bt-symbol').value,
        strategy: document.getElementById('bt-strategy').value,
        days: Number(document.getElementById('bt-days').value),
        execution_timing: document.getElementById('bt-timing').value,
        use_mock: document.getElementById('bt-mock').value === 'true'
      };
      const r = await fetch('/api/research/backtest/run', {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
      });
      const d = await r.json();
      if (!r.ok) { out.innerHTML = `<div class="text-red-400">${d.detail || 'Backtest error'}</div>`; return; }
      const b = d.backtest;
      out.innerHTML = `
        <div class="text-xs mono text-amber-300">${d.data_source_type} | Epistemic Status: ${b.epistemic_status}</div>
        ${renderEquitySvg(b.equity_curve, b.benchmark_curve)}
        <div class="grid grid-cols-2 md:grid-cols-5 gap-3 mono text-xs">
          <div class="panel p-3"><div class="text-[#8b9bb4]">Strategy Return</div><div class="text-base">${b.return_pct}%</div></div>
          <div class="panel p-3"><div class="text-[#8b9bb4]">Benchmark Return</div><div class="text-base">${b.benchmark_return_pct}%</div></div>
          <div class="panel p-3"><div class="text-[#8b9bb4]">Max Drawdown</div><div class="text-base">${b.max_drawdown_pct}%</div></div>
          <div class="panel p-3"><div class="text-[#8b9bb4]">Sharpe / Sortino</div><div class="text-base">${b.sharpe_ratio} / ${b.sortino_ratio}</div></div>
          <div class="panel p-3"><div class="text-[#8b9bb4]">Statutory Costs</div><div class="text-base">₹${b.total_statutory_costs}</div></div>
        </div>
        <div class="text-xs text-[#8b9bb4]">Sensitivity Scenarios: <table><thead><tr><th>Slippage (bps)</th><th>Cost Mult</th><th>Return %</th><th>Sharpe</th><th>Max DD %</th></tr></thead><tbody>${
          d.sensitivity.map(s => `<tr><td class="mono">${s.slippage_bps}</td><td class="mono">${s.cost_multiplier}x</td><td class="mono">${s.return_pct}%</td><td class="mono">${s.sharpe_ratio}</td><td class="mono">${s.max_drawdown_pct}%</td></tr>`).join('')
        }</tbody></table></div>
      `;
    }

    async function loadObservatory() {
      const r = await fetch('/api/research/observability');
      const d = await r.json();
      const provRows = Object.entries(d.providers || {}).map(([nm, p]) =>
        `<tr><td class="mono">${nm}</td><td class="mono">${p.reliability_score}</td><td class="mono">${p.success_count} / ${p.failure_count}</td><td>${p.last_error || 'OK'}</td></tr>`
      ).join('');
      document.getElementById('obs-providers').innerHTML = `<h2 class="text-sm font-semibold mb-2">Providers</h2><table><thead><tr><th>Provider</th><th>Reliability</th><th>OK / Fail</th><th>Status</th></tr></thead><tbody>${provRows}</tbody></table>`;

      const dsRows = (d.recent_datasets || []).map(v =>
        `<tr><td class="mono">${v.dataset_version}</td><td class="mono">${v.provider}</td><td class="mono">${v.row_count}</td><td class="mono">${v.quality.duplicate_timestamp_count}</td><td class="mono">${v.quality.missingness_pct}%</td><td class="mono">${v.checksum_sha256.slice(0,12)}</td></tr>`
      ).join('');
      document.getElementById('obs-datasets').innerHTML = `<h2 class="text-sm font-semibold mb-2">Versioned Datasets</h2><table><thead><tr><th>Version</th><th>Provider</th><th>Rows</th><th>Dups Removed</th><th>Missing %</th><th>SHA-256</th></tr></thead><tbody>${dsRows || '<tr><td colspan="6">No datasets materialized yet.</td></tr>'}</tbody></table>`;
    }

    async function loadAudit() {
      const r = await fetch('/api/research/audit');
      const d = await r.json();
      const ds = d.dataset_lineage || [];
      const decs = d.trade_decisions || [];
      document.getElementById('aud-decisions').innerHTML = `<div class="text-xs text-[#8b9bb4]">Registered Lineage Snapshots: ${ds.length} | Audited Decisions: ${decs.length}</div>` + (decs.length ? `<table><thead><tr><th>Time</th><th>Symbol</th><th>Strategy</th><th>Approved</th><th>Reason</th></tr></thead><tbody>${
        decs.map(x => `<tr><td class="mono">${x.timestamp.slice(0,19)}</td><td class="mono">${x.symbol}</td><td>${x.strategy}</td><td>${x.risk_approved ? 'YES' : 'NO'}</td><td>${x.risk_reason}</td></tr>`).join('')
      }</tbody></table>` : '');
    }

    loadOverview();
  </script>
</body>
</html>
"""
