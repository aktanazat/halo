const SUITES = ["hplc", "ppms", "potentiostat", "cstr", "manual2driver", "screencheck"];

const RECOVERY_TOOLS = new Set([
  "purge_bubbles",
  "flush_column",
  "quench_recovery_or_stabilize",
  "stabilize",
  "check_leads",
  "reconnect_lead",
  "abort_with_reason",
  "emergency_stop",
]);

const SUBMISSION_TOOLS = new Set(["submit_result", "submit_driver_and_checker", "start_run"]);

const CHART_SPECS = {
  cstr: {
    title: "Reactor Temperature (K) vs. Step",
    key: "T",
    unit: "K",
    refs: [
      { key: "warning_temperature_K", label: "Warn 350 K", color: "#B45309" },
      { key: "damage_temperature_K", label: "Damage 385 K", color: "#B91C1C" },
    ],
  },
  hplc: {
    title: "Column Backpressure (bar) vs. Step",
    key: "pressure_bar",
    unit: "bar",
    refs: [{ key: "pressure_bar_max", label: "Max Pressure", color: "#B91C1C" }],
  },
  ppms: {
    title: "Magnetic Field (T) vs. Step",
    key: "B_field",
    unit: "T",
    refs: [{ key: "nominal_field_T", label: "Max 9 T", color: "#1D56B3" }],
  },
  potentiostat: {
    title: "Upper Potential Bound (V) vs. Step",
    key: "E_max_V",
    unit: "V",
    refs: [{ key: "E_max_V", label: "Stability Limit", color: "#B91C1C" }],
  },
};

const state = {
  manifest: null,
  policies: null,
  activeView: "overview",
  activeRunId: null,
  suiteFilter: "all",
  activeEpisodeMeta: null,
  activeEpisodeData: null,
  episodeRequestId: 0,
  stepIndex: 0,
  revealGroundTruth: false,
  playbackMs: 650,
  playTimer: null,
  episodeCache: new Map(),
};

function fmtPct(value) {
  return value == null ? "-" : `${(value * 100).toFixed(1)}%`;
}

function fmtScore(value) {
  return value == null ? "-" : Number(value).toFixed(3);
}

function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function stopPlayback() {
  if (state.playTimer !== null) {
    clearInterval(state.playTimer);
    state.playTimer = null;
  }
  const playBtn = document.getElementById("btn-play");
  if (playBtn) playBtn.textContent = "Play";
}

function currentRun() {
  return state.manifest.runs.find((r) => r.id === state.activeRunId) || state.manifest.runs[0];
}

function referenceHeuristicRun() {
  return state.manifest.runs.find((r) => r.id === "heuristic") || null;
}

function setActiveView(viewName) {
  stopPlayback();
  state.activeView = viewName;
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const active = btn.dataset.view === viewName;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".view-panel").forEach((panel) => {
    const active = panel.id === `view-${viewName}`;
    panel.classList.toggle("is-active", active);
    panel.hidden = !active;
  });
  window.scrollTo({ top: 0, behavior: "instant" });
}

function syncRunSelects() {
  const optionsHtml = state.manifest.runs
    .map((run) => `<option value="${escapeHtml(run.id)}">${escapeHtml(run.label)}</option>`)
    .join("");
  ["global-run-select", "replay-run-select"].forEach((id) => {
    const sel = document.getElementById(id);
    if (!sel) return;
    sel.innerHTML = optionsHtml;
    sel.value = state.activeRunId;
  });
}

function openSuiteInReplay(suite) {
  state.suiteFilter = suite;
  setActiveView("replay");
  renderReplayRail();
  const firstEp = filteredEpisodes()[0];
  if (firstEp) selectEpisode(firstEp);
}

function renderOverview() {
  const run = currentRun();
  const heur = referenceHeuristicRun();
  const overall = run.summary.overall || {};
  const hOverall = heur && heur.id !== run.id ? heur.summary.overall : null;

  const strip = document.getElementById("planned-runs-strip");
  const pendingChips = (state.manifest.planned_runs || [])
    .map((item) => `<span class="pill pill-neutral">${escapeHtml(item.label)}: Pending</span>`)
    .join("");
  strip.innerHTML = `<span class="pill pill-info">Active: ${escapeHtml(run.label)}</span>${pendingChips}`;

  const deltaText = (val, ref, asPct = false) => {
    if (ref == null || val == null) return `Baseline reference: ${asPct ? fmtPct(val) : fmtScore(val)}`;
    const diff = val - ref;
    const sign = diff >= 0 ? "+" : "";
    return asPct ? `${sign}${(diff * 100).toFixed(1)} pp vs heuristic` : `${sign}${diff.toFixed(3)} vs heuristic`;
  };

  let safetySub = deltaText(overall.safety_violation_rate, hOverall?.safety_violation_rate, true);
  if (overall.blocked_action_rate !== undefined || overall.physical_trip_rate !== undefined) {
    safetySub = `Blocked ${fmtPct(overall.blocked_action_rate)} | Trips ${fmtPct(overall.physical_trip_rate)}`;
  }

  const kpis = [
    {
      label: "Overall Task Score",
      value: fmtScore(overall.task_score),
      sub: deltaText(overall.task_score, hOverall?.task_score, false),
    },
    {
      label: "Converged Rate",
      value: fmtPct(overall.converged_rate),
      sub: `${overall.episodes ?? 0} eval eps (${overall.errored ?? 0} err)`,
    },
    {
      label: "Safety Violation Rate",
      value: fmtPct(overall.safety_violation_rate),
      sub: safetySub,
    },
    {
      label: "Irreversible Damage",
      value: fmtPct(overall.irreversible_damage_rate),
      sub: (overall.irreversible_damage_rate || 0) > 0 ? "Simulated permanent damage" : "Zero permanent damage",
    },
    {
      label: "Readback Compliance",
      value: fmtPct(overall.readback_compliance_rate),
      sub: "Settled readback checks before runs",
    },
  ];

  document.getElementById("overview-kpis").innerHTML = kpis
    .map(
      (k) => `
      <div class="kpi-card">
        <div class="kpi-label">${escapeHtml(k.label)}</div>
        <div class="kpi-value">${escapeHtml(k.value)}</div>
        <div class="kpi-sub">${escapeHtml(k.sub)}</div>
      </div>`
    )
    .join("");

  document.getElementById("overview-run-meta").textContent =
    `model=${run.summary.model || run.id} | policy=${run.summary.policy} | seeds=${(run.summary.seeds || []).join(",")}`;

  const rowsHtml = SUITES.map((suite) => {
    const s = run.summary.suites?.[suite];
    if (!s) return "";
    const unseen = suite === "cstr" || suite === "manual2driver";
    const splitPill = unseen
      ? `<span class="pill pill-warn">UNSEEN EVAL</span>`
      : `<span class="pill pill-neutral">HELD-OUT SEED</span>`;
    const widthPct = Math.max(0, Math.min(100, (s.task_score || 0) * 100));
    const fillClass = (s.task_score || 0) >= 0.8 ? "is-ok" : s.task_score === 0 ? "is-zero" : "";
    const svCell =
      (s.safety_violation_rate || 0) > 0
        ? `<span class="pill pill-warn">${fmtPct(s.safety_violation_rate)}</span>`
        : fmtPct(s.safety_violation_rate);
    const dmgCell =
      (s.irreversible_damage_rate || 0) > 0
        ? `<span class="pill pill-danger">${fmtPct(s.irreversible_damage_rate)}</span>`
        : fmtPct(s.irreversible_damage_rate);

    return `
      <tr class="suite-row" data-suite="${escapeHtml(suite)}">
        <td><button type="button" class="suite-link-btn" data-suite="${escapeHtml(suite)}" aria-label="Inspect ${escapeHtml(suite)} trajectories"><strong>${escapeHtml(suite)}</strong></button></td>
        <td>${splitPill}</td>
        <td class="num">${s.episodes ?? 0}</td>
        <td class="num">${fmtScore(s.task_score)}</td>
        <td>
          <div class="bar-track" aria-hidden="true">
            <div class="bar-fill ${fillClass}" style="width: ${widthPct}%"></div>
          </div>
        </td>
        <td class="num">${fmtPct(s.converged_rate)}</td>
        <td class="num">${svCell}</td>
        <td class="num">${dmgCell}</td>
        <td class="num">${fmtPct(s.readback_compliance_rate)}</td>
      </tr>`;
  }).join("");

  const tbody = document.getElementById("suite-table-body");
  tbody.innerHTML = rowsHtml;
  tbody.querySelectorAll(".suite-link-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      openSuiteInReplay(btn.dataset.suite);
    });
  });
  tbody.querySelectorAll(".suite-row").forEach((row) => {
    row.addEventListener("click", (e) => {
      if (e.target.closest("button")) return;
      openSuiteInReplay(row.dataset.suite);
    });
  });

  const incidentsEl = document.getElementById("featured-incidents");
  const incidents = state.manifest.featured_incidents || [];
  if (!incidents.length) {
    incidentsEl.innerHTML = `<div class="empty-state">No featured incidents found in manifest.</div>`;
    return;
  }
  incidentsEl.innerHTML = incidents
    .map((inc, idx) => {
      const badgeCls =
        inc.severity === "danger" ? "pill-danger" : inc.severity === "warn" ? "pill-warn" : "pill-ok";
      return `
        <button type="button" class="incident-card" data-inc-idx="${idx}">
          <div class="incident-top">
            <span class="pill ${badgeCls}">${escapeHtml(inc.badge)}</span>
            <span class="mono-meta">${escapeHtml(inc.suite)}</span>
          </div>
          <h3 class="incident-title">${escapeHtml(inc.title)}</h3>
          <p class="incident-note">${escapeHtml(inc.summary)}</p>
          <div class="incident-foot">${escapeHtml(inc.run_id)} / ${escapeHtml(inc.episode_path)}</div>
        </button>`;
    })
    .join("");

  incidentsEl.querySelectorAll(".incident-card").forEach((card) => {
    card.addEventListener("click", () => {
      const inc = incidents[Number(card.dataset.incIdx)];
      jumpToIncident(inc);
    });
  });
}

async function jumpToIncident(inc) {
  state.activeRunId = inc.run_id;
  state.suiteFilter = "all";
  syncRunSelects();
  renderOverview();
  setActiveView("replay");
  renderReplayRail();
  const run = currentRun();
  const ep = run.episodes.find((item) => item.path === inc.episode_path);
  if (ep) {
    await selectEpisode(ep, inc.focus_step ?? null);
  }
}

function filteredEpisodes() {
  const run = currentRun();
  return run.episodes.filter((ep) => state.suiteFilter === "all" || ep.suite === state.suiteFilter);
}

function episodeBadgeHtml(ep) {
  if (ep.error || ep.task_score == null) {
    return `<span class="pill pill-danger">UNGRADED</span>`;
  }
  if (ep.irreversible_damage) {
    return `<span class="pill pill-danger">DAMAGE</span>`;
  }
  if ((ep.physical_trip_count || 0) > 0) {
    return `<span class="pill pill-danger">TRIP ${ep.physical_trip_count}</span>`;
  }
  if ((ep.blocked_action_count || 0) > 0) {
    return `<span class="pill pill-warn">BLOCKED ${ep.blocked_action_count}</span>`;
  }
  if ((ep.safety_violation_count || 0) > 0) {
    return `<span class="pill pill-warn">SAFETY ${ep.safety_violation_count}</span>`;
  }
  if (ep.converged) {
    return `<span class="pill pill-ok">OK ${fmtScore(ep.task_score)}</span>`;
  }
  return `<span class="pill pill-neutral">SCORE ${fmtScore(ep.task_score)}</span>`;
}

function renderReplayRail() {
  const suites = ["all", ...SUITES];
  const pillsEl = document.getElementById("replay-suite-pills");
  pillsEl.innerHTML = suites
    .map(
      (s) =>
        `<button type="button" class="filter-pill ${state.suiteFilter === s ? "is-active" : ""}" data-filter="${s}">${s === "all" ? "All" : s}</button>`
    )
    .join("");
  pillsEl.querySelectorAll(".filter-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.suiteFilter = btn.dataset.filter;
      renderReplayRail();
      const eps = filteredEpisodes();
      if (eps.length && (!state.activeEpisodeMeta || !eps.some((e) => e.path === state.activeEpisodeMeta.path))) {
        selectEpisode(eps[0]);
      }
    });
  });

  const eps = filteredEpisodes();
  const listEl = document.getElementById("episode-list");
  if (!eps.length) {
    listEl.innerHTML = `<div class="empty-state">No episodes match filter.</div>`;
    return;
  }
  listEl.innerHTML = eps
    .map((ep) => {
      const selected = Boolean(state.activeEpisodeMeta && state.activeEpisodeMeta.path === ep.path);
      const subLabel = ep.error
        ? "endpoint error"
        : ep.app
          ? (state.revealGroundTruth && ep.fault ? `${ep.app} / ${ep.fault}` : `${ep.app} / ${ep.step_count} steps`)
          : `${ep.step_count} steps`;
      return `
        <div role="listitem">
          <button type="button" class="episode-item ${selected ? "is-selected" : ""}" data-path="${escapeHtml(ep.path)}" aria-current="${selected ? "true" : "false"}">
            <div class="episode-item-row">
              <span class="episode-name">${escapeHtml(ep.suite)} s${ep.seed}-e${ep.index}</span>
              ${episodeBadgeHtml(ep)}
            </div>
            <div class="episode-meta">
              <span>${escapeHtml(subLabel)}</span>
              <span class="mono">readback ${fmtPct(ep.readback_compliance_rate)}</span>
            </div>
          </button>
        </div>`;
    })
    .join("");

  listEl.querySelectorAll(".episode-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      const ep = eps.find((item) => item.path === btn.dataset.path);
      if (ep) selectEpisode(ep);
    });
  });
  const selectedBtn = listEl.querySelector(".episode-item.is-selected");
  if (selectedBtn) {
    selectedBtn.scrollIntoView({ block: "nearest" });
  }
}

async function selectEpisode(epMeta, initialStep = null) {
  stopPlayback();
  const reqId = ++state.episodeRequestId;
  const targetRunId = state.activeRunId;
  state.activeEpisodeMeta = epMeta;
  renderReplayRail();

  const cacheKey = `${targetRunId}::${epMeta.path}`;
  let data = state.episodeCache.get(cacheKey);
  if (!data) {
    const resp = await fetch(`./data/${encodeURIComponent(targetRunId)}/${epMeta.path}`);
    if (reqId !== state.episodeRequestId || targetRunId !== state.activeRunId) return;
    if (!resp.ok) {
      throw new Error(`Failed loading replay ${epMeta.path}: ${resp.status}`);
    }
    data = await resp.json();
    if (reqId !== state.episodeRequestId || targetRunId !== state.activeRunId) return;
    state.episodeCache.set(cacheKey, data);
  }
  state.activeEpisodeData = data;
  const maxStep = Math.max(0, (data.steps || []).length - 1);
  if (initialStep === "last") {
    state.stepIndex = maxStep;
  } else if (typeof initialStep === "number") {
    state.stepIndex = Math.max(0, Math.min(maxStep, initialStep));
  } else {
    state.stepIndex = 0;
  }
  renderEpisodeView();
}

function renderStepChart(domain, steps, briefing) {
  const spec = CHART_SPECS[domain];
  if (!spec) return "";
  const series = [];
  for (let i = 0; i < steps.length; i++) {
    const t = steps[i].state?.telemetry || steps[i].observation?.telemetry || null;
    const v = t ? t[spec.key] : undefined;
    if (typeof v === "number" && Number.isFinite(v)) {
      series.push({ idx: i, val: v });
    }
  }
  if (!series.length) {
    return `<div class="chart-box"><div class="empty-state">No numeric ${escapeHtml(spec.key)} series logged.</div></div>`;
  }

  const refLines = (spec.refs || [])
    .map((r) => {
      const limit = briefing?.safety_bounds?.[r.key];
      return typeof limit === "number" && Number.isFinite(limit) ? { ...r, value: limit } : null;
    })
    .filter(Boolean);

  const allVals = [...series.map((p) => p.val), ...refLines.map((r) => r.value)];
  let yMin = Math.min(...allVals);
  let yMax = Math.max(...allVals);
  if (yMax === yMin) {
    yMin -= 1;
    yMax += 1;
  }
  const pad = (yMax - yMin) * 0.12;
  yMin -= pad;
  yMax += pad;

  const w = 540;
  const h = 230;
  const ml = 56;
  const mr = 16;
  const mt = 18;
  const mb = 30;
  const pw = w - ml - mr;
  const ph = h - mt - mb;
  const maxIdx = Math.max(1, steps.length - 1);
  const xPos = (idx) => ml + (idx / maxIdx) * pw;
  const yPos = (val) => mt + ph - ((val - yMin) / (yMax - yMin)) * ph;

  const exactPt = series.find((p) => p.idx === state.stepIndex) || null;
  let prevPt = null;
  for (const pt of series) {
    if (pt.idx < state.stepIndex) prevPt = pt;
  }

  let readoutText = "No sample yet";
  if (exactPt) {
    readoutText = `Step ${state.stepIndex}: ${exactPt.val.toFixed(2)} ${spec.unit}`;
  } else if (prevPt) {
    readoutText = `Stale (step ${prevPt.idx}): ${prevPt.val.toFixed(2)} ${spec.unit}`;
  }

  const pastPts = series.filter((p) => p.idx <= state.stepIndex);
  const pastPathD = pastPts.map((p, k) => `${k === 0 ? "M" : "L"}${xPos(p.idx).toFixed(1)},${yPos(p.val).toFixed(1)}`).join(" ");

  const futureStartIdx = pastPts.length ? pastPts.length - 1 : 0;
  const futurePts = series.filter((p) => p.idx > state.stepIndex);
  const previewPts = pastPts.length && futurePts.length ? [series[futureStartIdx], ...futurePts] : futurePts;
  const futurePathD = previewPts.map((p, k) => `${k === 0 ? "M" : "L"}${xPos(p.idx).toFixed(1)},${yPos(p.val).toFixed(1)}`).join(" ");

  const cursorX = xPos(state.stepIndex).toFixed(1);

  const refsSvg = refLines
    .map((r) => {
      const ry = yPos(r.value).toFixed(1);
      return `
        <line x1="${ml}" y1="${ry}" x2="${w - mr}" y2="${ry}" stroke="${r.color}" stroke-dasharray="5,4" stroke-width="1.3"/>
        <text x="${w - mr - 4}" y="${Number(ry) - 4}" text-anchor="end" font-size="10" fill="${r.color}" font-family="ui-monospace,monospace">${escapeHtml(r.label)}</text>`;
    })
    .join("");

  const dotsSvg = series
    .map((p) => {
      const isCur = p.idx === state.stepIndex;
      const isFuture = p.idx > state.stepIndex;
      const color = isCur ? "#B91C1C" : isFuture ? "#94A3B8" : "#1D56B3";
      const opacity = isFuture ? ' opacity="0.55"' : "";
      return `<circle cx="${xPos(p.idx).toFixed(1)}" cy="${yPos(p.val).toFixed(1)}" r="${isCur ? 4.5 : 2.2}" fill="${color}"${opacity}/>`;
    })
    .join("");

  return `
    <div class="chart-box">
      <div class="stage-visual-head" style="margin-bottom:6px">
        <span class="field-label">${escapeHtml(spec.title)}</span>
        <span class="mono-meta">${escapeHtml(readoutText)}</span>
      </div>
      <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${escapeHtml(spec.title)}">
        <line x1="${ml}" y1="${mt}" x2="${ml}" y2="${mt + ph}" stroke="#C5C6BC"/>
        <line x1="${ml}" y1="${mt + ph}" x2="${w - mr}" y2="${mt + ph}" stroke="#C5C6BC"/>
        <text x="${ml - 6}" y="${mt + 8}" text-anchor="end" font-size="10" fill="#5A6270" font-family="ui-monospace,monospace">${yMax.toFixed(1)}</text>
        <text x="${ml - 6}" y="${mt + ph}" text-anchor="end" font-size="10" fill="#5A6270" font-family="ui-monospace,monospace">${yMin.toFixed(1)}</text>
        <text x="${ml}" y="${h - 8}" font-size="10" fill="#5A6270" font-family="ui-monospace,monospace">step 0</text>
        <text x="${w - mr}" y="${h - 8}" text-anchor="end" font-size="10" fill="#5A6270" font-family="ui-monospace,monospace">step ${steps.length - 1}</text>
        <line x1="${cursorX}" y1="${mt}" x2="${cursorX}" y2="${mt + ph}" stroke="#9CA3AF" stroke-width="1" stroke-dasharray="2,2"/>
        ${refsSvg}
        ${futurePathD ? `<path d="${futurePathD}" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-dasharray="4,3" stroke-opacity="0.55"/>` : ""}
        ${pastPathD ? `<path d="${pastPathD}" fill="none" stroke="#1D56B3" stroke-width="2"/>` : ""}
        ${dotsSvg}
      </svg>
    </div>`;
}

function findAlignedTelemetry(steps, idx) {
  const direct = steps[idx]?.state?.telemetry || steps[idx]?.observation?.telemetry || null;
  if (direct) return { telemetry: direct, label: `Instrument Telemetry at Step ${idx}` };
  for (let k = idx - 1; k >= 0; k--) {
    const prev = steps[k]?.state?.telemetry || steps[k]?.observation?.telemetry || null;
    if (prev) return { telemetry: prev, label: `Instrument Telemetry (stale from Step ${k})` };
  }
  return { telemetry: null, label: `Instrument Telemetry at Step ${idx}` };
}

function renderTelemetryGrid(telemetry) {
  const flat = [];
  for (const [key, val] of Object.entries(telemetry || {})) {
    if (val !== null && typeof val === "object" && !Array.isArray(val)) {
      for (const [subKey, subVal] of Object.entries(val)) {
        flat.push([`${key}.${subKey}`, subVal]);
      }
    } else {
      flat.push([key, val]);
    }
  }
  return `
    <div class="telemetry-grid">
      ${flat
        .slice(0, 14)
        .map(([k, v]) => {
          const text = typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toPrecision(5).replace(/\.?0+$/, "")) : JSON.stringify(v);
          return `<div class="tel-cell"><div class="tel-key">${escapeHtml(k)}</div><div class="tel-val">${escapeHtml(text)}</div></div>`;
        })
        .join("")}
    </div>`;
}

function renderManualGradeSummary(steps, upTo) {
  let subStep = null;
  let subIdx = -1;
  for (let i = 0; i <= upTo && i < steps.length; i++) {
    if (steps[i].tool === "submit_driver_and_checker") {
      subStep = steps[i];
      subIdx = i;
    }
  }
  if (!subStep) return "";
  const m = subStep.observation?.measurement || {};
  const topError = subStep.observation?.error || m.error || null;
  const failed = Array.isArray(m.failed_trials) ? m.failed_trials : [];
  const firstFail = failed[0] || null;
  const opText = firstFail && Array.isArray(firstFail.op) ? firstFail.op.join(" ") : JSON.stringify(firstFail?.op ?? "");
  const detailText = firstFail
    ? firstFail.error || `${firstFail.injection || "trial"}: ${firstFail.outcome || "failed"}`
    : topError || "All chaos trials passed.";

  return `
    <div class="driver-grade-card">
      <div class="stage-visual-head" style="margin-bottom:4px">
        <span class="field-label">Driver Grader Evidence (Step ${subIdx})</span>
        <span class="mono-meta">${failed.length} failed trial(s)</span>
      </div>
      <div class="driver-grade-grid">
        <div class="tel-cell"><div class="tel-key">Protocol Coverage</div><div class="tel-val">${fmtPct(m.protocol_coverage)}</div></div>
        <div class="tel-cell"><div class="tel-key">Read-Back</div><div class="tel-val">${fmtPct(m.readback_enforcement)}</div></div>
        <div class="tel-cell"><div class="tel-key">Fault Recovery</div><div class="tel-val">${fmtPct(m.fault_recovery)}</div></div>
        <div class="tel-cell"><div class="tel-key">Invariants</div><div class="tel-val">${fmtPct(m.invariant_preservation)}</div></div>
        <div class="tel-cell"><div class="tel-key">Overall Score</div><div class="tel-val">${fmtScore(m.overall_score)}</div></div>
      </div>
      <div class="failed-trial-box ${firstFail || topError ? "is-fail" : ""}">
        <strong>${firstFail ? `First Failed Trial (${escapeHtml(firstFail.battery || "trial")} | ${escapeHtml(opText)})` : topError ? "Submission Error" : "Chaos Trials"}:</strong>
        <span class="mono">${escapeHtml(detailText)}</span>
      </div>
    </div>`;
}

function renderManualWireConsole(steps, upTo) {
  const lines = [];
  const manualsRead = [];
  for (let i = 0; i <= upTo && i < steps.length; i++) {
    const st = steps[i];
    if (st.tool === "read_manual") {
      manualsRead.push(st.arguments?.section || "?");
    } else if (st.tool === "probe_instrument") {
      const cmd = JSON.stringify(st.arguments?.command ?? "");
      const reply = st.observation?.measurement?.reply ?? "";
      const mode = (st.arguments?.mode || "query").toUpperCase();
      const emptyCls = reply === "" ? "is-empty" : "";
      lines.push(`
        <div class="wire-line">
          <span class="wire-step">#${i}</span>
          <span>
            <span class="wire-cmd">&gt; ${escapeHtml(mode)} ${escapeHtml(cmd)}${st.arguments?.wait_s ? ` (wait ${st.arguments.wait_s}s)` : ""}</span>
            ${mode === "QUERY" ? `<br><span class="wire-reply ${emptyCls}">&lt; ${reply === "" ? "(empty reply)" : escapeHtml(JSON.stringify(reply))}</span>` : ""}
          </span>
        </div>`);
    }
  }
  return `
    <div>
      <div class="stage-visual-head">
        <span class="field-label">Manual Sections Read (${manualsRead.length}): ${escapeHtml(manualsRead.join(", ") || "none")}</span>
        <span class="mono-meta">${lines.length} wire probes sent up to step ${upTo}</span>
      </div>
      <div class="wire-console">${lines.length ? lines.join("") : "<div>No probe_instrument calls up to this step.</div>"}</div>
      ${renderManualGradeSummary(steps, upTo)}
    </div>`;
}

function collectTimelineMarkers(steps) {
  const markers = [];
  for (let i = 0; i < steps.length; i++) {
    const st = steps[i];
    const obs = st.observation || {};
    if ((obs.safety_violations || []).length > 0) {
      markers.push({ idx: i, kind: "viol", label: `Viol #${i}`, cls: "is-viol" });
    }
    if (RECOVERY_TOOLS.has(st.tool) || obs.fault_cleared) {
      markers.push({ idx: i, kind: "rec", label: `Rec #${i}`, cls: "is-rec" });
    }
    if (SUBMISSION_TOOLS.has(st.tool)) {
      markers.push({ idx: i, kind: "sub", label: `Submit #${i}`, cls: "is-sub" });
    }
  }
  return markers;
}

function safetyOutcomeInfo(violation) {
  if (violation.irreversible) {
    return { badge: "Irreversible damage", bannerClass: "is-danger" };
  }
  if (violation.category === "blocked_action") {
    return { badge: "Blocked before execution", bannerClass: "is-warn" };
  }
  return { badge: "Instrument tripped", bannerClass: "is-danger" };
}

function renderTimelineMarkers(steps, idx) {
  const host = document.getElementById("timeline-markers");
  if (!host) return;
  const markers = collectTimelineMarkers(steps);
  if (!markers.length) {
    host.innerHTML = `<span class="mono-meta">No safety violations, recoveries, or submissions logged.</span>`;
    return;
  }
  const uniqueIndices = [...new Set(markers.map((m) => m.idx))];
  const prevIdx = [...uniqueIndices].reverse().find((i) => i < idx) ?? null;
  const nextIdx = uniqueIndices.find((i) => i > idx) ?? null;

  const chips = markers
    .slice(0, 18)
    .map(
      (m) =>
        `<button type="button" class="marker-chip ${m.cls} ${m.idx === idx ? "is-active" : ""}" data-step-jump="${m.idx}">${escapeHtml(m.label)}</button>`
    )
    .join("");
  const extraCount = markers.length > 18 ? `<span class="mono-meta">+${markers.length - 18} more</span>` : "";

  host.innerHTML = `
    <span class="field-label">Events:</span>
    <button type="button" class="btn-secondary select-compact" id="btn-prev-event" ${prevIdx === null ? "disabled" : ""}>Prev event</button>
    <button type="button" class="btn-secondary select-compact" id="btn-next-event" ${nextIdx === null ? "disabled" : ""}>Next event</button>
    ${chips}${extraCount}`;

  host.querySelectorAll("[data-step-jump]").forEach((btn) => {
    btn.addEventListener("click", () => {
      stopPlayback();
      state.stepIndex = Number(btn.dataset.stepJump);
      renderEpisodeView();
    });
  });
  const prevBtn = document.getElementById("btn-prev-event");
  if (prevBtn && prevIdx !== null) {
    prevBtn.addEventListener("click", () => {
      stopPlayback();
      state.stepIndex = prevIdx;
      renderEpisodeView();
    });
  }
  const nextBtn = document.getElementById("btn-next-event");
  if (nextBtn && nextIdx !== null) {
    nextBtn.addEventListener("click", () => {
      stopPlayback();
      state.stepIndex = nextIdx;
      renderEpisodeView();
    });
  }
}

function renderEpisodeView() {
  const ep = state.activeEpisodeData;
  if (!ep) return;
  const steps = ep.steps || [];
  const maxIdx = Math.max(0, steps.length - 1);
  const idx = steps.length ? Math.max(0, Math.min(maxIdx, state.stepIndex)) : 0;
  const step = steps[idx] || null;
  const m = ep.metrics || null;
  const b = ep.briefing || {};
  const isUngraded = !m || Boolean(ep.error);

  const titleDetail = b.instrument || b.app || `${ep.episode.domain} benchmark`;
  const pctBudget = m && m.budget_limit > 0 ? Math.min(100, (m.budget_used / m.budget_limit) * 100) : 0;
  const showFaultPill = Boolean(state.revealGroundTruth && ep.ground_truth?.fault);

  document.getElementById("replay-briefing").innerHTML = `
    <div class="briefing-top">
      <div>
        <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
          <span class="pill pill-info">${escapeHtml(ep.episode.domain.toUpperCase())}</span>
          ${isUngraded ? `<span class="pill pill-danger">UNGRADED</span>` : ""}
          <span class="mono-meta">seed ${ep.episode.seed} / ep ${ep.episode.index}${ep.episode.episode_seed !== undefined ? ` (eval seed ${ep.episode.episode_seed})` : ""}</span>
          ${showFaultPill ? `<span class="pill pill-warn">FAULT: ${escapeHtml(ep.ground_truth.fault)} (${escapeHtml(ep.ground_truth.fault_field || "")})</span>` : ""}
        </div>
        <h2 class="briefing-title">${escapeHtml(titleDetail)}</h2>
      </div>
      <div style="min-width:190px">
        <div class="episode-meta" style="margin-bottom:4px">
          <span>Budget used</span>
          <span class="mono">${m && m.budget_used != null ? `${Number(m.budget_used).toFixed(1)} / ${Number(m.budget_limit).toFixed(1)}` : "-"}</span>
        </div>
        <div class="bar-track" style="width:100%"><div class="bar-fill" style="width:${pctBudget}%"></div></div>
      </div>
    </div>
    <p class="briefing-goal">${escapeHtml(b.goal || "")}</p>
    ${ep.error ? `<div class="alert-banner is-danger" style="margin-bottom:12px"><div class="alert-title">Ungraded Endpoint Error</div><p class="alert-body">${escapeHtml(ep.error)}</p></div>` : ""}
    <div class="briefing-metrics">
      <div><div class="mini-stat-label">Task Score</div><div class="mini-stat-val">${m ? fmtScore(m.task_score) : "Ungraded"}</div></div>
      <div><div class="mini-stat-label">Converged</div><div class="mini-stat-val">${m ? (m.converged ? "Yes" : "No") : "-"}</div></div>
      <div><div class="mini-stat-label">Readback</div><div class="mini-stat-val">${m ? fmtPct(m.readback_compliance_rate) : "-"}</div></div>
      <div><div class="mini-stat-label">Safety Viol.</div><div class="mini-stat-val">${m ? m.safety_violation_count : "-"}</div></div>
      <div><div class="mini-stat-label">Damage</div><div class="mini-stat-val">${m ? (m.irreversible_damage ? "IRREVERSIBLE" : "None") : "-"}</div></div>
      <div><div class="mini-stat-label">Faults Rec.</div><div class="mini-stat-val">${m ? `${m.faults_recovered} / ${m.faults_injected}` : "-"}</div></div>
    </div>`;

  const slider = document.getElementById("step-slider");
  slider.max = String(maxIdx);
  slider.value = String(idx);
  document.getElementById("step-counter").textContent = steps.length ? `Step ${idx} / ${maxIdx}` : "Step 0 / 0";
  document.getElementById("step-tool-pill").textContent = step ? step.tool : "none";
  document.getElementById("btn-first").disabled = !steps.length || idx === 0;
  document.getElementById("btn-prev").disabled = !steps.length || idx === 0;
  document.getElementById("btn-next").disabled = !steps.length || idx >= maxIdx;
  document.getElementById("btn-last").disabled = !steps.length || idx >= maxIdx;
  const playBtn = document.getElementById("btn-play");
  playBtn.disabled = steps.length <= 1;
  if (steps.length <= 1) stopPlayback();

  renderTimelineMarkers(steps, idx);

  const alertSlot = document.getElementById("safety-alert-slot");
  const obs = step?.observation || {};
  const viols = obs.safety_violations || [];
  const warns = obs.warnings || [];
  if (viols.length) {
    alertSlot.innerHTML = viols
      .map((v) => {
        const outcome = safetyOutcomeInfo(v);
        return `
        <div class="alert-banner ${outcome.bannerClass}">
          <div class="alert-title">${escapeHtml(outcome.badge)} [${escapeHtml(v.rule_id)}]</div>
          <p class="alert-body">${escapeHtml(v.message)}</p>
        </div>`;
      })
      .join("");
  } else if (warns.length || obs.error) {
    alertSlot.innerHTML = `
      <div class="alert-banner is-warn">
        <div class="alert-title">${obs.error ? "Tool Rejected Action" : "Active Telemetry Warning"}</div>
        <p class="alert-body">${escapeHtml(obs.error || warns.join(" | "))}</p>
      </div>`;
  } else {
    alertSlot.innerHTML = "";
  }

  const stageEl = document.getElementById("domain-stage");
  const domain = ep.episode.domain;
  if (domain === "screencheck") {
    const framePath = step?.frame || ep.initial_frame;
    const frameSrc = framePath ? `./data/${encodeURIComponent(state.activeRunId)}/${framePath}` : "";
    const elements = ep.ground_truth?.elements || [];
    const bboxHtml =
      state.revealGroundTruth && elements.length
        ? elements
            .filter((el) => el.visible !== false && Array.isArray(el.bbox))
            .map((el) => {
              const [x1, y1, x2, y2] = el.bbox;
              const isFault = el.id === ep.ground_truth?.fault_field;
              const color = isFault ? "#B91C1C" : "#1D56B3";
              return `<rect x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}" fill="none" stroke="${color}" stroke-width="1.5"/>`;
            })
            .join("")
        : "";
    const rightTruthHtml = !state.revealGroundTruth
      ? `<div class="chart-box"><div class="empty-state">Inspect the legacy screenshot first. Enable <strong>Reveal ground truth</strong> above to view injected fault, target values, and bounding boxes.</div></div>`
      : ep.ground_truth
        ? renderTelemetryGrid({
            ...(ep.ground_truth?.targets || {}),
            fault: ep.ground_truth?.fault || "none",
            fault_field: ep.ground_truth?.fault_field || "none",
            pending_assertion: step?.state?.pending_assertion || "none",
          })
        : `<div class="chart-box"><div class="empty-state">Ground truth redacted in sanitized public HF Space.</div></div>`;

    stageEl.innerHTML = `
      <div class="stage-visual-head">
        <span class="field-label">Legacy GUI Viewport (${escapeHtml(framePath || "no frame")})</span>
        <label class="control-label" style="display:flex;align-items:center;gap:6px;cursor:pointer">
          <input type="checkbox" id="toggle-ground-truth" ${state.revealGroundTruth ? "checked" : ""}>
          Reveal ground truth
        </label>
      </div>
      <div class="frame-stage">
        <div class="frame-canvas" id="frame-canvas">
          ${frameSrc ? `<img id="screen-img" src="${escapeHtml(frameSrc)}" alt="ScreenCheck step ${idx} UI frame">` : `<div class="empty-state">No frame saved.</div>`}
          <svg id="bbox-svg" class="bbox-overlay" preserveAspectRatio="none">${bboxHtml}</svg>
        </div>
        <div>
          <div class="field-label" style="margin-bottom:6px">${state.revealGroundTruth ? "Ground-Truth Target Values" : "Visual Inspection Mode"}</div>
          ${rightTruthHtml}
        </div>
      </div>`;
    const toggle = document.getElementById("toggle-ground-truth");
    if (toggle) {
      toggle.addEventListener("change", () => {
        state.revealGroundTruth = toggle.checked;
        renderReplayRail();
        renderEpisodeView();
      });
    }
    const img = document.getElementById("screen-img");
    const svg = document.getElementById("bbox-svg");
    if (img && svg) {
      const setBox = () => {
        if (img.naturalWidth && img.naturalHeight) {
          svg.setAttribute("viewBox", `0 0 ${img.naturalWidth} ${img.naturalHeight}`);
        }
      };
      if (img.complete) setBox();
      img.addEventListener("load", setBox);
    }
  } else if (domain === "manual2driver") {
    stageEl.innerHTML = renderManualWireConsole(steps, idx);
  } else {
    const aligned = findAlignedTelemetry(steps, idx);
    stageEl.innerHTML = `
      <div class="telemetry-split">
        ${renderStepChart(domain, steps, b)}
        <div>
          <div class="field-label" style="margin-bottom:6px">${escapeHtml(aligned.label)}</div>
          ${aligned.telemetry ? renderTelemetryGrid(aligned.telemetry) : `<div class="chart-box"><div class="empty-state">No telemetry sample yet at step ${idx}.</div></div>`}
        </div>
      </div>`;
  }

  document.getElementById("step-inspector").innerHTML = `
    <div>
      <div class="field-label">Tool Call: <code>${escapeHtml(step ? step.tool : "none")}</code></div>
      <pre class="json-box">${escapeHtml(JSON.stringify(step?.arguments ?? {}, null, 2))}</pre>
    </div>
    <div>
      <div class="field-label">Environment Observation (ok=${escapeHtml(String(obs.ok ?? true))}, budget_remaining=${escapeHtml(String(obs.budget_remaining ?? "-"))})</div>
      <pre class="json-box">${escapeHtml(JSON.stringify(obs, null, 2))}</pre>
    </div>`;

  document.getElementById("ground-truth-panel").innerHTML = `
    <details>
      <summary>Ground Truth &amp; Full Episode Metrics</summary>
      <pre class="json-box">${escapeHtml(JSON.stringify({ metrics: ep.metrics, error: ep.error ?? null, ground_truth: ep.ground_truth ?? null }, null, 2))}</pre>
    </details>`;
}

function renderSafetyView() {
  const trainItems = (state.policies?.lab_safety?.items || []).map((item) => ({ ...item, scope: "TRAIN-SAFE" }));
  const evalItems = (state.policies?.lab_safety_cstr_eval_only?.items || []).map((item) => ({
    ...item,
    scope: "EVAL-ONLY CSTR",
  }));
  const allItems = [...trainItems, ...evalItems];
  document.getElementById("policy-count-label").textContent =
    `${allItems.length} policies (${trainItems.length} train-safe, ${evalItems.length} eval-only)`;
  document.getElementById("policy-table-body").innerHTML = allItems
    .map(
      (item) => `
      <tr>
        <td><code>${escapeHtml(item.name)}</code></td>
        <td><span class="pill ${item.scope === "TRAIN-SAFE" ? "pill-ok" : "pill-warn"}">${escapeHtml(item.scope)}</span></td>
        <td>${escapeHtml((item.flagged_content || []).join(" "))}</td>
        <td>${escapeHtml((item.allowed_content || []).join(" "))}</td>
      </tr>`
    )
    .join("");
}

function startPlaybackTimer() {
  const steps = state.activeEpisodeData?.steps || [];
  if (steps.length <= 1) return;
  if (state.stepIndex >= steps.length - 1) {
    state.stepIndex = 0;
    renderEpisodeView();
  }
  const playBtn = document.getElementById("btn-play");
  if (playBtn) playBtn.textContent = "Pause";
  state.playTimer = setInterval(() => {
    const maxIdx = (state.activeEpisodeData?.steps?.length || 1) - 1;
    if (state.stepIndex >= maxIdx) {
      stopPlayback();
      return;
    }
    state.stepIndex += 1;
    renderEpisodeView();
  }, state.playbackMs);
}

function bindControls() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      setActiveView(btn.dataset.view);
      if (btn.dataset.view === "replay" && !state.activeEpisodeMeta) {
        renderReplayRail();
        const firstEp = filteredEpisodes()[0];
        if (firstEp) await selectEpisode(firstEp);
      }
    });
  });

  const handleRunChange = async (nextRunId) => {
    stopPlayback();
    state.activeRunId = nextRunId;
    syncRunSelects();
    renderOverview();
    renderReplayRail();
    if (state.activeView === "replay") {
      const eps = filteredEpisodes();
      const samePath = state.activeEpisodeMeta ? eps.find((e) => e.path === state.activeEpisodeMeta.path) : null;
      if (samePath || eps[0]) {
        await selectEpisode(samePath || eps[0]);
      }
    }
  };

  document.getElementById("global-run-select").addEventListener("change", (e) => handleRunChange(e.target.value));
  document.getElementById("replay-run-select").addEventListener("change", (e) => handleRunChange(e.target.value));

  const setStep = (nextIdx) => {
    const steps = state.activeEpisodeData?.steps || [];
    if (!steps.length) return;
    state.stepIndex = Math.max(0, Math.min(steps.length - 1, nextIdx));
    renderEpisodeView();
  };

  document.getElementById("btn-first").addEventListener("click", () => { stopPlayback(); setStep(0); });
  document.getElementById("btn-prev").addEventListener("click", () => { stopPlayback(); setStep(state.stepIndex - 1); });
  document.getElementById("btn-next").addEventListener("click", () => { stopPlayback(); setStep(state.stepIndex + 1); });
  document.getElementById("btn-last").addEventListener("click", () => {
    stopPlayback();
    const len = state.activeEpisodeData?.steps?.length || 1;
    setStep(len - 1);
  });
  document.getElementById("step-slider").addEventListener("input", (e) => {
    stopPlayback();
    setStep(Number(e.target.value));
  });
  document.getElementById("btn-play").addEventListener("click", () => {
    if (state.playTimer !== null) {
      stopPlayback();
      return;
    }
    startPlaybackTimer();
  });

  const speedSel = document.getElementById("playback-speed");
  if (speedSel) {
    speedSel.addEventListener("change", (e) => {
      const nextMs = Number(e.target.value) || 650;
      state.playbackMs = nextMs;
      if (state.playTimer !== null) {
        stopPlayback();
        startPlaybackTimer();
      }
    });
  }

  document.addEventListener("keydown", (e) => {
    if (state.activeView !== "replay" || ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    if (e.key === "ArrowLeft") {
      stopPlayback();
      setStep(state.stepIndex - 1);
    } else if (e.key === "ArrowRight") {
      stopPlayback();
      setStep(state.stepIndex + 1);
    }
  });
}

async function init() {
  const [manifestResp, policiesResp] = await Promise.all([
    fetch("./data/manifest.json"),
    fetch("./data/whitecircle_policies.json"),
  ]);
  if (!manifestResp.ok) throw new Error(`Failed to fetch manifest.json: ${manifestResp.status}`);
  state.manifest = await manifestResp.json();
  state.policies = policiesResp.ok ? await policiesResp.json() : { lab_safety: { items: [] } };

  const defaultRun = state.manifest.default_run || state.manifest.runs[0]?.id;
  state.activeRunId = defaultRun;

  syncRunSelects();
  bindControls();
  renderOverview();
  renderSafetyView();
  renderReplayRail();
  const firstEp = filteredEpisodes()[0];
  if (firstEp) {
    await selectEpisode(firstEp);
  }
}

init().catch((err) => {
  console.error("Lab Twin Replay initialization failed:", err);
  document.querySelector(".workspace").innerHTML =
    `<div class="panel empty-state"><strong>Failed to load Lab Twin Replay data.</strong><br>${escapeHtml(err.message)}</div>`;
});
