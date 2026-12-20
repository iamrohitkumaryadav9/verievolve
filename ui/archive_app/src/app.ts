import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from "@modelcontextprotocol/ext-apps";

interface RunSummary {
  run_id: string;
  track: string;
  problem_instance: string;
  status: string;
  total_candidates: number;
  proven_candidates: number;
  best_fitness: number | null;
}

interface ArchiveSummary {
  active_run_id: string | null;
  runs: RunSummary[];
  total_candidates: number;
  total_proven: number;
  total_skills: number;
  best_fitness: number | null;
}

interface GridCellView {
  island_id: number;
  cell_x: number;
  cell_y: number;
  candidate_id: string;
  fitness: number;
  behavior_x: number;
  behavior_y: number;
  is_formally_proven: boolean;
  operator: string;
  generation: number;
}

interface ConvergencePoint {
  generation: number;
  best_fitness: number;
  proven_count: number;
}

interface LineageNode {
  candidate_id: string;
  parent_ids: string[];
  generation: number;
  island_id: number;
  operator: string;
  fitness: number;
  is_formally_proven: boolean;
}

interface DashboardPayload {
  summary: ArchiveSummary;
  cells: GridCellView[];
  convergence: ConvergencePoint[];
  lineage: LineageNode[];
}

interface ElitesGridPage {
  run_id: string | null;
  page: number;
  page_size: number;
  total_cells: number;
  cells: GridCellView[];
}

interface VerificationResult {
  status: string;
  is_formally_proven: boolean;
  solver_ms: number;
  property_tests_run: number;
  property_tests_passed: number;
}

interface CandidateRecord {
  candidate_id: string;
  run_id: string;
  track: string;
  island_id: number;
  generation: number;
  operator: string;
  fitness: number;
  source_code: string;
  metrics: Record<string, number>;
  verification: VerificationResult | null;
}

interface CandidateDetail {
  found: boolean;
  candidate: CandidateRecord | null;
  counterexample_summary: string;
}

const SVG_NS = "http://www.w3.org/2000/svg";

const state: {
  dashboard: DashboardPayload | null;
  activeRunId: string | null;
  islandFilter: number | null;
  cells: GridCellView[];
  selectedCandidate: CandidateDetail | null;
  selectedId: string | null;
  statusText: string;
} = {
  dashboard: null,
  activeRunId: null,
  islandFilter: null,
  cells: [],
  selectedCandidate: null,
  selectedId: null,
  statusText: "Initializing…",
};

const app = new App({ name: "VeriEvolve Archive", version: "0.1.0" }, {});

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function svgEl(tag: string, attrs: Record<string, string>): SVGElement {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, v);
  }
  return node;
}

function fitnessColor(value: number, minVal: number, maxVal: number): string {
  const span = Math.max(maxVal - minVal, 1e-9);
  const t = Math.max(0, Math.min(1, (value - minVal) / span));
  const r = Math.round(30 + (16 - 30) * t);
  const g = Math.round(58 + (185 - 58) * t);
  const b = Math.round(95 + (129 - 95) * t);
  return `rgb(${r}, ${g}, ${b})`;
}

async function fetchFilteredGrid(): Promise<void> {
  if (!app.getHostCapabilities()?.serverTools) {
    state.statusText = "Host does not advertise serverTools capability.";
    render();
    return;
  }
  state.statusText = "Refreshing MAP-Elites grid…";
  render();
  const args: Record<string, unknown> = { page: 0, page_size: 200 };
  if (state.activeRunId) args.run_id = state.activeRunId;
  if (state.islandFilter !== null) args.island_id = state.islandFilter;
  try {
    const res = await app.callServerTool({
      name: "app_fetch_elites_grid",
      arguments: args,
    });
    const sc = res.structuredContent as unknown as ElitesGridPage | undefined;
    if (sc && Array.isArray(sc.cells)) {
      state.cells = sc.cells;
      state.statusText = `Loaded ${sc.cells.length}/${sc.total_cells} elite cell(s).`;
    }
  } catch (err) {
    state.statusText = `Grid refresh failed: ${err instanceof Error ? err.message : String(err)}`;
  }
  render();
}

async function selectCandidate(candidateId: string): Promise<void> {
  state.selectedId = candidateId;
  state.statusText = `Fetching details for ${candidateId}…`;
  render();
  try {
    const res = await app.callServerTool({
      name: "app_fetch_candidate_detail",
      arguments: { candidate_id: candidateId },
    });
    const sc = res.structuredContent as unknown as CandidateDetail | undefined;
    if (sc) {
      state.selectedCandidate = sc;
      state.statusText = sc.found
        ? `Inspecting ${candidateId}.`
        : `Candidate ${candidateId} not found.`;
    }
  } catch (err) {
    state.statusText = `Detail fetch failed: ${err instanceof Error ? err.message : String(err)}`;
  }
  render();
}

function renderHeatmap(cells: GridCellView[]): HTMLElement {
  const box = el("div", "svg-box");
  if (cells.length === 0) {
    box.appendChild(el("div", "empty", "No MAP-Elites cells recorded yet."));
    return box;
  }
  const xs = Array.from(new Set(cells.map((c) => c.cell_x))).sort((a, b) => a - b);
  const ys = Array.from(new Set(cells.map((c) => c.cell_y))).sort((a, b) => a - b);
  const fits = cells.map((c) => c.fitness);
  const minFit = Math.min(...fits);
  const maxFit = Math.max(...fits);
  const padL = 46;
  const padT = 18;
  const padB = 34;
  const cellW = Math.max(28, Math.min(54, Math.floor(380 / Math.max(xs.length, 1))));
  const cellH = Math.max(24, Math.min(44, Math.floor(200 / Math.max(ys.length, 1))));
  const width = padL + xs.length * cellW + 16;
  const height = padT + ys.length * cellH + padB;

  const svg = svgEl("svg", {
    viewBox: `0 0 ${width} ${height}`,
    width: String(width),
    height: String(height),
    role: "img",
    "aria-label": "MAP-Elites 2D fitness heatmap",
  });

  const bestByCoord = new Map<string, GridCellView>();
  for (const c of cells) {
    const k = `${c.cell_x}:${c.cell_y}`;
    const prev = bestByCoord.get(k);
    if (!prev || c.fitness > prev.fitness) bestByCoord.set(k, c);
  }

  for (let yi = 0; yi < ys.length; yi++) {
    const yLabel = svgEl("text", {
      x: String(padL - 6),
      y: String(padT + (ys.length - 1 - yi) * cellH + cellH / 2 + 4),
      "text-anchor": "end",
      fill: "var(--fg-1)",
      "font-size": "10",
    });
    yLabel.textContent = String(ys[yi]);
    svg.appendChild(yLabel);
  }
  for (let xi = 0; xi < xs.length; xi++) {
    const xLabel = svgEl("text", {
      x: String(padL + xi * cellW + cellW / 2),
      y: String(padT + ys.length * cellH + 16),
      "text-anchor": "middle",
      fill: "var(--fg-1)",
      "font-size": "10",
    });
    xLabel.textContent = String(xs[xi]);
    svg.appendChild(xLabel);
  }

  for (let xi = 0; xi < xs.length; xi++) {
    for (let yi = 0; yi < ys.length; yi++) {
      const cell = bestByCoord.get(`${xs[xi]}:${ys[yi]}`);
      const rx = padL + xi * cellW + 1;
      const ry = padT + (ys.length - 1 - yi) * cellH + 1;
      if (!cell) {
        svg.appendChild(
          svgEl("rect", {
            x: String(rx),
            y: String(ry),
            width: String(cellW - 2),
            height: String(cellH - 2),
            rx: "3",
            fill: "var(--bg-2)",
            opacity: "0.45",
          }),
        );
        continue;
      }
      const selected = cell.candidate_id === state.selectedId;
      const rect = svgEl("rect", {
        x: String(rx),
        y: String(ry),
        width: String(cellW - 2),
        height: String(cellH - 2),
        rx: "3",
        fill: fitnessColor(cell.fitness, minFit, maxFit),
        stroke: selected
          ? "var(--accent)"
          : cell.is_formally_proven
            ? "var(--ok)"
            : "var(--warn)",
        "stroke-width": selected ? "2.5" : "1.2",
        class: "clickable",
      });
      const tip = svgEl("title", {});
      tip.textContent = `${cell.candidate_id} | fit=${cell.fitness.toFixed(4)} | gen=${cell.generation} | island=${cell.island_id} | proven=${cell.is_formally_proven}`;
      rect.appendChild(tip);
      rect.addEventListener("click", () => {
        void selectCandidate(cell.candidate_id);
      });
      svg.appendChild(rect);
    }
  }
  box.appendChild(svg);
  return box;
}

function renderConvergence(points: ConvergencePoint[]): HTMLElement {
  const box = el("div", "svg-box");
  if (points.length === 0) {
    box.appendChild(el("div", "empty", "No generation convergence data yet."));
    return box;
  }
  const width = 440;
  const height = 190;
  const pad = { l: 48, r: 16, t: 16, b: 30 };
  const plotW = width - pad.l - pad.r;
  const plotH = height - pad.t - pad.b;

  const gens = points.map((p) => p.generation);
  const fits = points.map((p) => p.best_fitness);
  const minG = Math.min(...gens);
  const maxG = Math.max(...gens);
  const minF = Math.min(...fits);
  const maxF = Math.max(...fits);
  const gSpan = Math.max(maxG - minG, 1);
  const fSpan = Math.max(maxF - minF, 1e-6);

  const sx = (g: number) => pad.l + ((g - minG) / gSpan) * plotW;
  const sy = (f: number) => pad.t + (1 - (f - minF) / fSpan) * plotH;

  const svg = svgEl("svg", {
    viewBox: `0 0 ${width} ${height}`,
    width: "100%",
    role: "img",
    "aria-label": "Fitness convergence curve",
  });
  svg.appendChild(
    svgEl("line", {
      x1: String(pad.l),
      y1: String(pad.t + plotH),
      x2: String(width - pad.r),
      y2: String(pad.t + plotH),
      stroke: "var(--bd-0)",
    }),
  );
  svg.appendChild(
    svgEl("line", {
      x1: String(pad.l),
      y1: String(pad.t),
      x2: String(pad.l),
      y2: String(pad.t + plotH),
      stroke: "var(--bd-0)",
    }),
  );
  const d = points
    .map((p, idx) => `${idx === 0 ? "M" : "L"} ${sx(p.generation).toFixed(1)} ${sy(p.best_fitness).toFixed(1)}`)
    .join(" ");
  svg.appendChild(
    svgEl("path", {
      d,
      fill: "none",
      stroke: "var(--accent)",
      "stroke-width": "2",
    }),
  );
  for (const p of points) {
    const circle = svgEl("circle", {
      cx: sx(p.generation).toFixed(1),
      cy: sy(p.best_fitness).toFixed(1),
      r: "3.2",
      fill: "var(--ok)",
    });
    const tip = svgEl("title", {});
    tip.textContent = `Gen ${p.generation}: best=${p.best_fitness.toFixed(4)}, cum_proven=${p.proven_count}`;
    circle.appendChild(tip);
    svg.appendChild(circle);
  }
  const maxLbl = svgEl("text", {
    x: String(pad.l - 6),
    y: String(pad.t + 6),
    "text-anchor": "end",
    fill: "var(--fg-1)",
    "font-size": "9.5",
  });
  maxLbl.textContent = maxF.toFixed(3);
  svg.appendChild(maxLbl);
  const minLbl = svgEl("text", {
    x: String(pad.l - 6),
    y: String(pad.t + plotH),
    "text-anchor": "end",
    fill: "var(--fg-1)",
    "font-size": "9.5",
  });
  minLbl.textContent = minF.toFixed(3);
  svg.appendChild(minLbl);
  const genLbl = svgEl("text", {
    x: String(pad.l + plotW / 2),
    y: String(height - 6),
    "text-anchor": "middle",
    fill: "var(--fg-1)",
    "font-size": "10",
  });
  genLbl.textContent = `Generation (${minG}–${maxG})`;
  svg.appendChild(genLbl);
  box.appendChild(svg);
  return box;
}

function renderLineage(nodes: LineageNode[]): HTMLElement {
  const box = el("div", "svg-box");
  if (nodes.length === 0) {
    box.appendChild(el("div", "empty", "No lineage nodes recorded yet."));
    return box;
  }
  const byGen = new Map<number, LineageNode[]>();
  const pos = new Map<string, { x: number; y: number }>();
  for (const n of nodes) {
    const arr = byGen.get(n.generation) ?? [];
    arr.push(n);
    byGen.set(n.generation, arr);
  }
  const gens = Array.from(byGen.keys()).sort((a, b) => a - b);
  const colW = 132;
  const rowH = 38;
  const maxRows = Math.max(...gens.map((g) => (byGen.get(g) ?? []).length), 1);
  const width = Math.max(420, gens.length * colW + 40);
  const height = Math.max(180, maxRows * rowH + 40);

  for (let gi = 0; gi < gens.length; gi++) {
    const list = byGen.get(gens[gi]) ?? [];
    for (let ri = 0; ri < list.length; ri++) {
      pos.set(list[ri].candidate_id, {
        x: 68 + gi * colW,
        y: 30 + ri * rowH,
      });
    }
  }

  const svg = svgEl("svg", {
    viewBox: `0 0 ${width} ${height}`,
    width: String(width),
    height: String(height),
    role: "img",
    "aria-label": "Parent-child candidate lineage DAG",
  });

  for (const n of nodes) {
    const dst = pos.get(n.candidate_id);
    if (!dst) continue;
    for (const pid of n.parent_ids) {
      const src = pos.get(pid);
      if (!src) continue;
      svg.appendChild(
        svgEl("line", {
          x1: String(src.x + 48),
          y1: String(src.y),
          x2: String(dst.x - 48),
          y2: String(dst.y),
          stroke: "var(--bd-0)",
          "stroke-width": "1.2",
        }),
      );
    }
  }

  for (const n of nodes) {
    const p = pos.get(n.candidate_id);
    if (!p) continue;
    const g = svgEl("g", { class: "clickable" });
    const selected = n.candidate_id === state.selectedId;
    g.appendChild(
      svgEl("rect", {
        x: String(p.x - 48),
        y: String(p.y - 13),
        width: "96",
        height: "26",
        rx: "6",
        fill: "var(--bg-2)",
        stroke: selected
          ? "var(--accent)"
          : n.is_formally_proven
            ? "var(--ok)"
            : "var(--warn)",
        "stroke-width": selected ? "2" : "1.1",
      }),
    );
    const label = svgEl("text", {
      x: String(p.x),
      y: String(p.y + 4),
      "text-anchor": "middle",
      fill: "var(--fg-0)",
      "font-size": "9.5",
      "font-family": "var(--font-mono)",
    });
    label.textContent = n.candidate_id.slice(-9);
    g.appendChild(label);
    const tip = svgEl("title", {});
    tip.textContent = `${n.candidate_id} | op=${n.operator} | gen=${n.generation} | fit=${n.fitness.toFixed(4)} | proven=${n.is_formally_proven}`;
    g.appendChild(tip);
    g.addEventListener("click", () => {
      void selectCandidate(n.candidate_id);
    });
    svg.appendChild(g);
  }
  box.appendChild(svg);
  return box;
}

function renderDetailPanel(): HTMLElement {
  const card = el("div", "card");
  card.appendChild(el("div", "card-title", "Candidate Detail & Z3 Counterexample"));
  const detail = state.selectedCandidate;
  if (!detail || !detail.found || !detail.candidate) {
    card.appendChild(
      el("div", "empty", "Click any MAP-Elites cell or lineage node to inspect verification details."),
    );
    return card;
  }
  const c = detail.candidate;
  const meta = el("div", "detail-meta");
  meta.appendChild(el("strong", undefined, c.candidate_id));
  const status = c.verification?.status ?? "UNVERIFIED";
  const badgeCls =
    status === "PROVEN_UNSAT"
      ? "badge proven"
      : status === "DISPROVEN_SAT"
        ? "badge disproven"
        : "badge warn";
  meta.appendChild(el("span", badgeCls, status));
  meta.appendChild(el("span", "subtitle", `gen ${c.generation} · island ${c.island_id} · ${c.operator} · fit=${c.fitness.toFixed(4)}`));
  card.appendChild(meta);

  if (detail.counterexample_summary) {
    card.appendChild(el("div", "ce-box", detail.counterexample_summary));
  }
  const metricsStr = Object.entries(c.metrics)
    .map(([k, v]) => `${k}=${v.toFixed(4)}`)
    .join("  ");
  if (metricsStr) {
    card.appendChild(el("div", "subtitle", metricsStr));
  }
  card.appendChild(el("pre", undefined, c.source_code));
  return card;
}

function render(): void {
  const root = document.getElementById("app");
  if (!root) return;
  root.replaceChildren();

  const header = el("div", "header");
  const titleWrap = el("div");
  titleWrap.appendChild(el("div", "title", "VeriEvolve Archive Dashboard"));
  titleWrap.appendChild(
    el("div", "subtitle", state.dashboard?.summary.active_run_id ? `Run: ${state.dashboard.summary.active_run_id}` : "SQLite WAL + FTS5 MAP-Elites Inspector"),
  );
  header.appendChild(titleWrap);

  const controls = el("div", "controls");
  const runs = state.dashboard?.summary.runs ?? [];
  if (runs.length > 0) {
    const sel = el("select");
    for (const r of runs) {
      const opt = el("option", undefined, `${r.run_id} (${r.track})`);
      opt.value = r.run_id;
      if (r.run_id === state.activeRunId) opt.selected = true;
      sel.appendChild(opt);
    }
    sel.addEventListener("change", () => {
      state.activeRunId = sel.value;
      void fetchFilteredGrid();
    });
    controls.appendChild(sel);
  }
  for (const isl of [null, 0, 1, 2]) {
    const btn = el(
      "button",
      state.islandFilter === isl ? "active" : undefined,
      isl === null ? "All" : `I${isl}`,
    );
    btn.addEventListener("click", () => {
      state.islandFilter = isl;
      void fetchFilteredGrid();
    });
    controls.appendChild(btn);
  }
  const refreshBtn = el("button", undefined, "Refresh");
  refreshBtn.addEventListener("click", () => {
    void fetchFilteredGrid();
  });
  controls.appendChild(refreshBtn);
  header.appendChild(controls);
  root.appendChild(header);

  const sum = state.dashboard?.summary;
  const kpiRow = el("div", "kpi-row");
  const kpis: Array<[string, string]> = [
    ["Candidates", String(sum?.total_candidates ?? 0)],
    ["Z3 Proven", String(sum?.total_proven ?? 0)],
    ["Voyager Skills", String(sum?.total_skills ?? 0)],
    ["Best Fitness", sum?.best_fitness != null ? sum.best_fitness.toFixed(4) : "—"],
  ];
  for (const [label, val] of kpis) {
    const k = el("div", "kpi");
    k.appendChild(el("div", "kpi-label", label));
    k.appendChild(el("div", "kpi-val", val));
    kpiRow.appendChild(k);
  }
  root.appendChild(kpiRow);

  const topGrid = el("div", "grid-2");
  const mapCard = el("div", "card");
  mapCard.appendChild(el("div", "card-title", "2D MAP-Elites Heatmap"));
  mapCard.appendChild(renderHeatmap(state.cells));
  topGrid.appendChild(mapCard);

  const convCard = el("div", "card");
  convCard.appendChild(el("div", "card-title", "Fitness Convergence"));
  convCard.appendChild(renderConvergence(state.dashboard?.convergence ?? []));
  topGrid.appendChild(convCard);
  root.appendChild(topGrid);

  const dagCard = el("div", "card");
  dagCard.appendChild(el("div", "card-title", "Lineage DAG"));
  dagCard.appendChild(renderLineage(state.dashboard?.lineage ?? []));
  root.appendChild(dagCard);

  root.appendChild(renderDetailPanel());
  root.appendChild(el("div", "status-line", state.statusText));
}

function applyPayload(payload: DashboardPayload): void {
  state.dashboard = payload;
  state.activeRunId = payload.summary.active_run_id;
  state.cells = payload.cells;
  state.statusText = `Showing ${payload.cells.length} cell(s) across ${payload.summary.runs.length} run(s).`;
  render();
}

// Register handlers BEFORE connect() so no notification is missed.
app.ontoolinput = () => {
  state.statusText = "Loading archive snapshot…";
  render();
};
app.ontoolresult = (result) => {
  const sc = result.structuredContent as unknown as DashboardPayload | undefined;
  if (sc && sc.summary) {
    applyPayload(sc);
  }
};
app.onhostcontextchanged = (ctx) => {
  if (ctx.theme) applyDocumentTheme(ctx.theme);
  if (ctx.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
};

async function boot(): Promise<void> {
  render();
  await app.connect();
  const ctx = app.getHostContext();
  if (ctx?.theme) applyDocumentTheme(ctx.theme);
  if (ctx?.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
}

void boot();
