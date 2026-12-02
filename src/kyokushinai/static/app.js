const ATTRIBUTE_COLS = [
  "condition",
  "power",
  "endurance",
  "technique",
  "combination",
  "flexibility",
];
const EXTRA_COLS = ["weight_kg", "best_rank", "mean_rank", "n_results"];

const state = {
  bootstrap: null,
  activeData: null,
  sourceMode: "known",
  selectedKnown: new Set(),
  knownSeeds: {},
  knownGroups: {},
  customRows: [],
  isSynthetic: false,
  selectedSwapSlot: null,
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

async function postJson(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

function showError(msg) {
  const banner = document.getElementById("error-banner");
  if (!msg) {
    banner.hidden = true;
    banner.textContent = "";
    return;
  }
  banner.textContent = msg;
  banner.hidden = false;
}

// --------------------------------------------------------------------------- Tabs & theme

function setupTheme() {
  const sel = document.getElementById("theme-select");
  sel.addEventListener("change", () => {
    const val = sel.value;
    if (val === "system") {
      document.documentElement.removeAttribute("data-theme");
    } else {
      document.documentElement.setAttribute("data-theme", val);
    }
  });
}

function setupTabs() {
  const tablist = document.querySelector('[role="tablist"]');
  const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
  const panels = tabs.map((tab) =>
    document.querySelector(`[role="tabpanel"][aria-labelledby="${tab.id}"]`),
  );

  function activateTab(idx, focusTab = false) {
    tabs.forEach((t, i) => {
      const active = i === idx;
      t.setAttribute("aria-selected", active ? "true" : "false");
      t.tabIndex = active ? 0 : -1;
      const panel = panels[i];
      if (active) {
        panel.removeAttribute("hidden");
        panel.tabIndex = 0;
      } else {
        panel.setAttribute("hidden", "until-found");
        panel.removeAttribute("tabindex");
      }
    });
    if (focusTab) {
      tabs[idx].focus();
    }
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activateTab(idx, false));
    tab.addEventListener("keydown", (ev) => {
      let next = null;
      if (ev.key === "ArrowRight") next = (idx + 1) % tabs.length;
      else if (ev.key === "ArrowLeft") next = (idx - 1 + tabs.length) % tabs.length;
      else if (ev.key === "Home") next = 0;
      else if (ev.key === "End") next = tabs.length - 1;
      if (next !== null) {
        ev.preventDefault();
        activateTab(next, true);
      }
    });
  });

  panels.forEach((panel, idx) => {
    panel.addEventListener("beforematch", () => activateTab(idx, false));
  });
}

// --------------------------------------------------------------------------- Controls & payload

function renderKnownControls() {
  const list = document.getElementById("known-list");
  list.replaceChildren();
  for (const row of state.bootstrap.athletes) {
    const aid = row.athlete_id;
    const item = el("div", "known-row");

    const check = document.createElement("input");
    check.type = "checkbox";
    check.checked = state.selectedKnown.has(aid);
    check.ariaLabel = `${aid} seç`;
    check.addEventListener("change", () => {
      if (check.checked) state.selectedKnown.add(aid);
      else state.selectedKnown.delete(aid);
    });

    const label = el("div");
    label.append(el("strong", "", aid), " ");
    label.append(
      el(
        "span",
        "known-meta",
        `ort ${row.overall.toFixed(2)} · ${row.weight_kg}kg · #${row.best_rank}`,
      ),
    );

    const seedSel = document.createElement("select");
    seedSel.ariaLabel = `${aid} seri başı`;
    seedSel.append(new Option("Seri —", ""));
    for (let s = 1; s <= 8; s++) {
      seedSel.append(new Option(`#${s}`, String(s)));
    }
    seedSel.value = state.knownSeeds[aid] || "";
    seedSel.addEventListener("change", () => {
      if (seedSel.value) state.knownSeeds[aid] = seedSel.value;
      else delete state.knownSeeds[aid];
    });

    const grpSel = document.createElement("select");
    grpSel.ariaLabel = `${aid} kulüp`;
    grpSel.append(new Option("Kulüp —", ""));
    for (const g of ["G1", "G2", "G3", "G4"]) {
      grpSel.append(new Option(g, g));
    }
    grpSel.value = state.knownGroups[aid] || "";
    grpSel.addEventListener("change", () => {
      if (grpSel.value) state.knownGroups[aid] = grpSel.value;
      else delete state.knownGroups[aid];
    });

    item.append(check, label, seedSel, grpSel);
    list.append(item);
  }
}

function getSchemaColumns() {
  const mode = document.getElementById("schema-mode").value;
  if (mode === "overall") return ["athlete_id", "overall", "seed", "group"];
  if (mode === "attrs") return ["athlete_id", ...ATTRIBUTE_COLS, "seed", "group"];
  return ["athlete_id", ...ATTRIBUTE_COLS, ...EXTRA_COLS, "seed", "group"];
}

function renderCustomTable() {
  const cols = getSchemaColumns();
  const thead = document.getElementById("custom-thead");
  const tbody = document.getElementById("custom-tbody");
  thead.replaceChildren();
  tbody.replaceChildren();
  document.getElementById("custom-count").textContent = String(state.customRows.length);

  const trHead = el("tr");
  for (const col of cols) trHead.append(el("th", "", col));
  trHead.append(el("th", "", ""));
  thead.append(trHead);

  state.customRows.forEach((row, rIdx) => {
    const tr = el("tr");
    for (const col of cols) {
      const td = el("td");
      const inp = document.createElement("input");
      inp.value = row[col] ?? "";
      inp.ariaLabel = `Satır ${rIdx + 1} ${col}`;
      if (col !== "athlete_id" && col !== "group") {
        inp.type = "number";
        inp.step = col === "best_rank" || col === "n_results" || col === "seed" ? "1" : "any";
      }
      inp.addEventListener("change", () => {
        row[col] = inp.value;
      });
      td.append(inp);
      tr.append(td);
    }
    const delTd = el("td");
    const delBtn = el("button", "btn btn-ghost btn-sm", "×");
    delBtn.type = "button";
    delBtn.ariaLabel = `${row.athlete_id || rIdx + 1} sil`;
    delBtn.addEventListener("click", () => {
      state.customRows.splice(rIdx, 1);
      renderCustomTable();
    });
    delTd.append(delBtn);
    tr.append(delTd);
    tbody.append(tr);
  });
}

function collectCustomParticipants() {
  const mode = document.getElementById("schema-mode").value;
  const numCols =
    mode === "overall"
      ? ["overall"]
      : mode === "attrs"
        ? [...ATTRIBUTE_COLS]
        : [...ATTRIBUTE_COLS, ...EXTRA_COLS];

  return state.customRows.map((raw) => {
    const out = { athlete_id: String(raw.athlete_id ?? "").trim() };
    for (const col of numCols) {
      const val = raw[col];
      out[col] = val === "" || val === undefined || val === null ? Number.NaN : Number(val);
    }
    if (raw.seed !== "" && raw.seed !== undefined && raw.seed !== null) {
      out.seed = Number(raw.seed);
    }
    if (raw.group !== undefined && String(raw.group).trim() !== "") {
      out.group = String(raw.group).trim();
    }
    return out;
  });
}

function buildRequestPayload() {
  const k = Number(document.getElementById("k-select").value);
  const doubling = document.getElementById("weights-select").value === "doubling";
  const budget = Number(document.getElementById("budget-input").value);
  const seed = Number(document.getElementById("seed-input").value);
  const firstOnly = document.getElementById("first-only-check").checked;

  if (state.sourceMode === "known") {
    const athletes = state.bootstrap.athletes
      .map((a) => a.athlete_id)
      .filter((aid) => state.selectedKnown.has(aid));
    const seedEntries = Object.entries(state.knownSeeds)
      .filter(([aid, s]) => state.selectedKnown.has(aid) && s)
      .sort((a, b) => Number(a[1]) - Number(b[1]));
    const seeds = seedEntries.map(([aid]) => aid);
    const groups = {};
    for (const [aid, g] of Object.entries(state.knownGroups)) {
      if (state.selectedKnown.has(aid) && g) groups[aid] = g;
    }
    return {
      mode: "known",
      athletes,
      seeds,
      groups,
      k,
      doubling,
      first_only: firstOnly,
      budget,
      seed,
      synthetic_tag: false,
    };
  }

  return {
    mode: "custom",
    participants: collectCustomParticipants(),
    k,
    doubling,
    budget,
    seed,
    synthetic_tag: state.isSynthetic,
  };
}

// --------------------------------------------------------------------------- Rendering results

function renderActiveData(data) {
  state.activeData = data;
  state.selectedSwapSlot = null;
  document.getElementById("clear-swap-btn").hidden = true;
  document.getElementById("swap-hint").textContent =
    "1. turdaki iki slota sırayla tıklayarak sporcu/bay takası yapın; puan anında yeniden hesaplanır.";

  const rep = data.report;
  document.getElementById("bracket-text").value = rep.formatted_bracket;

  const srcBadge = document.getElementById("active-source-badge");
  srcBadge.textContent = `Kaynak: ${rep.source} (N=${rep.n_athletes}, bay=${rep.n_byes})`;
  document.getElementById("synthetic-badge").hidden = !data.is_synthetic;

  const wBox = document.getElementById("warnings-box");
  wBox.replaceChildren();
  for (const w of rep.warnings) {
    wBox.append(el("div", "warning-pill", w));
  }

  document.getElementById("kpi-score").textContent = rep.score.toFixed(4);
  document.getElementById("kpi-per-match").textContent =
    `Maç başı ${rep.score_per_match.toFixed(4)} / 5.00 (${rep.n_matches} maç)`;

  const sign = rep.gain_vs_random >= 0 ? "+" : "";
  document.getElementById("kpi-gain").textContent = `${sign}${rep.gain_vs_random.toFixed(4)}`;
  document.getElementById("kpi-baseline").textContent =
    `Taban (${rep.baseline_basis}, n=${rep.n_brackets_or_samples}): ${rep.random_mean.toFixed(4)} (±${rep.random_std.toFixed(4)})`;

  document.getElementById("kpi-rank").textContent =
    rep.rank !== undefined && rep.rank !== null
      ? `${rep.rank} / ${rep.n_brackets_or_samples}`
      : `%${rep.percentile_above_or_equal.toFixed(1)}`;
  document.getElementById("kpi-pct").textContent =
    `Üstünlük yüzdesi: %${rep.percentile_above_or_equal.toFixed(2)}`;

  const solverLabel =
    rep.kind === "recommend"
      ? `${rep.solver} (${rep.exact ? "kesin" : `${rep.evaluations} çağrı`})`
      : "elle / skor";
  document.getElementById("kpi-structure").textContent = solverLabel;
  const consText =
    rep.kind === "score"
      ? rep.violations.length === 0
        ? "Kısıtlar: geçerli"
        : `İhlal: ${rep.violations.join("; ")}`
      : rep.constraints_applied
        ? "Kısıtlar uygulandı"
        : "Kısıtsız";
  document.getElementById("kpi-constraints").textContent = consText;

  renderBracketTree(data);
  renderRoundBars(rep.breakdown);
  renderKSensitivity(rep.k_sensitivity);
  renderMatrixTables(data);
}

function handleSlotClick(slotIndex) {
  const bracket = state.activeData.report.bracket;
  if (state.selectedSwapSlot === null) {
    state.selectedSwapSlot = slotIndex;
    document.getElementById("clear-swap-btn").hidden = false;
    document.getElementById("swap-hint").textContent =
      `Seçili slot #${slotIndex + 1} (${bracket[slotIndex]}): takas için başka bir 1. tur slotuna tıklayın.`;
    renderBracketTree(state.activeData);
    return;
  }
  if (state.selectedSwapSlot === slotIndex) {
    state.selectedSwapSlot = null;
    document.getElementById("clear-swap-btn").hidden = true;
    renderBracketTree(state.activeData);
    return;
  }
  const next = [...bracket];
  const a = state.selectedSwapSlot;
  [next[a], next[slotIndex]] = [next[slotIndex], next[a]];
  runScore(next);
}

function renderBracketTree(data) {
  const container = document.getElementById("bracket-tree");
  container.replaceChildren();
  const bracket = data.report.bracket;
  const rounds = data.rounds;

  rounds.forEach((nodes, rIdx) => {
    const col = el("div", "round-col");
    const rName = rIdx === rounds.length - 1 ? "Final" : `${rIdx + 1}. Tur`;
    col.append(el("div", "round-title", rName));

    const wrap = el("div", "round-matches");
    for (const node of nodes) {
      const card = el("article", node.is_bye ? "match-card is-bye" : "match-card");
      const head = el("div", "match-head");
      head.append(
        el("span", "", `Maç ${node.match_index + 1}`),
        el(
          "span",
          "match-score-pill",
          node.is_bye ? "BAY · 0.00" : `${node.expected_enjoyment.toFixed(3)} / 5`,
        ),
      );
      card.append(head);

      if (rIdx === 0) {
        const s0 = 2 * node.match_index;
        const s1 = s0 + 1;
        for (const sIdx of [s0, s1]) {
          const tok = bracket[sIdx];
          const btn = el("button", tok === "BYE" ? "slot-btn slot-bye" : "slot-btn");
          btn.type = "button";
          btn.setAttribute("aria-pressed", state.selectedSwapSlot === sIdx ? "true" : "false");
          btn.append(el("span", "", tok), el("span", "known-meta", `#${sIdx + 1}`));
          btn.addEventListener("click", () => handleSlotClick(sIdx));
          card.append(btn);
        }
      } else {
        const probList = el("div", "prob-lines");
        const topAdv = node.advance_probs.slice(0, 3);
        for (const [aid, p] of topAdv) {
          const line = el("div", "prob-line");
          line.append(el("span", "", aid), el("span", "", `%${(p * 100).toFixed(1)}`));
          probList.append(line);
        }
        card.append(probList);
      }
      wrap.append(card);
    }
    col.append(wrap);
    container.append(col);
  });

  // Champion distribution column (derived from Final node)
  const finalNode = rounds[rounds.length - 1][0];
  const champCol = el("div", "round-col");
  champCol.append(el("div", "round-title", `Şampiyon Olasılığı (k=${data.report.k})`));
  const champWrap = el("div", "round-matches");
  const champCard = el("article", "match-card");
  champCard.append(el("div", "match-head", "Varsayımsal dağılım (K-7)"));
  const list = el("div", "prob-lines");
  for (const [aid, p] of finalNode.advance_probs.slice(0, 5)) {
    const line = el("div", "prob-line");
    line.append(el("strong", "", aid), el("span", "", `%${(p * 100).toFixed(1)}`));
    list.append(line);
  }
  champCard.append(list);
  champWrap.append(champCard);
  champCol.append(champWrap);
  container.append(champCol);
}

function renderRoundBars(breakdown) {
  const box = document.getElementById("round-bars");
  box.replaceChildren();
  const maxVal = Math.max(...breakdown, 1e-6);
  breakdown.forEach((val, idx) => {
    const item = el("div", "bar-item");
    const label = idx === breakdown.length - 1 ? "Final" : `${idx + 1}. Tur`;
    const meta = el("div", "bar-meta");
    meta.append(el("span", "", label), el("span", "", val.toFixed(4)));
    const track = el("div", "bar-track");
    const fill = el("div", "bar-fill");
    fill.style.width = `${Math.max(2, (val / maxVal) * 100)}%`;
    track.append(fill);
    item.append(meta, track);
    box.append(item);
  });
}

function renderKSensitivity(rows) {
  const tbody = document.getElementById("k-sens-tbody");
  tbody.replaceChildren();
  for (const r of rows) {
    const tr = el("tr");
    const extra =
      r.rank !== undefined && r.rank !== null
        ? r.regret !== undefined
          ? `#${r.rank} (${Number(r.regret).toFixed(4)})`
          : `#${r.rank}`
        : "—";
    for (const val of [
      r.k,
      Number(r.score).toFixed(4),
      Number(r.random_mean).toFixed(4),
      Number(r.gain_vs_random).toFixed(4),
      extra,
    ]) {
      tr.append(el("td", "", val));
    }
    tbody.append(tr);
  }
}

function renderHeatmap(tableEl, ids, matrix, lowVal, highVal, fmt) {
  tableEl.replaceChildren();
  const thead = el("thead");
  const headRow = el("tr");
  headRow.append(el("th", "", ""));
  for (const aid of ids) headRow.append(el("th", "", aid));
  thead.append(headRow);

  const tbody = el("tbody");
  ids.forEach((aid, i) => {
    const tr = el("tr");
    tr.append(el("th", "", aid));
    ids.forEach((_, j) => {
      const v = matrix[i][j];
      const td = el("td", "heat-cell", v === null ? "—" : fmt(v));
      if (v !== null) {
        const ratio = Math.max(0, Math.min(1, (v - lowVal) / Math.max(highVal - lowVal, 1e-9)));
        td.style.backgroundColor = `color-mix(in oklab, var(--accent) ${Math.round(ratio * 35)}%, transparent)`;
      }
      tr.append(td);
    });
    tbody.append(tr);
  });
  tableEl.append(thead, tbody);
}

function renderMatrixTables(data) {
  renderHeatmap(
    document.getElementById("enjoyment-matrix-table"),
    data.athletes_order,
    data.enjoyment_matrix,
    1.0,
    5.0,
    (v) => v.toFixed(2),
  );
  renderHeatmap(
    document.getElementById("win-matrix-table"),
    data.athletes_order,
    data.win_matrix,
    0.0,
    1.0,
    (v) => `%${(v * 100).toFixed(0)}`,
  );
}

function renderStaticTables(boot) {
  // Real 8 athletes summary table
  const athTbl = document.getElementById("athletes-summary-table");
  const cols = ["athlete_id", "overall", ...ATTRIBUTE_COLS, ...EXTRA_COLS];
  const thead = el("thead");
  const htr = el("tr");
  for (const c of cols) htr.append(el("th", "", c));
  thead.append(htr);
  const tbody = el("tbody");
  for (const row of boot.athletes) {
    const tr = el("tr");
    for (const c of cols) {
      const v = row[c];
      tr.append(el(c === "athlete_id" ? "th" : "td", "", typeof v === "number" ? v.toFixed(2) : v));
    }
    tbody.append(tr);
  }
  athTbl.replaceChildren(thead, tbody);

  // Experiments tab
  const exp = boot.experiments;
  const cards = document.getElementById("findings-summary-cards");
  cards.replaceChildren();
  const cardItems = [
    ["D-1 Panel Güvenirliği", `ICC(3,k) = ${exp.agreement_d1.icc_3_k}`, `Tek yanıt ICC(2,1) = ${exp.agreement_d1.icc_2_1}`],
    ["D-6 / D-7 N=8 Optimum", `${exp.stability_d6_d7.best_score}`, `Bootstrap #1 payı ${exp.stability_d6_d7.bootstrap_share_main_optimal} · k < ${exp.stability_d6_d7.k_change_threshold} değişir`],
    ["D-7 Seçim Yanlılığı", `+${exp.stability_d6_d7.split_half_out_of_sample}`, `Örnek içi +${exp.stability_d6_d7.split_half_in_sample} (21/21 bölünmüş yarı)`],
    ["D-12 Kazanan Çözücü", "hill_climb", `N=32 eşit sürede 124.3432 vs DQN 118.8810`],
  ];
  for (const [lbl, val, sub] of cardItems) {
    const card = el("article", "kpi-card");
    card.append(el("div", "kpi-label", lbl), el("div", "kpi-value", val), el("div", "kpi-sub", sub));
    cards.append(card);
  }

  fillSimpleTable(
    document.getElementById("exp-models-table"),
    ["Model / Taban", "sporcu-dışarıda", "eşleşme-dışarıda", "katılımcı-gruplu"],
    exp.models_d2_d3.map((r) => [
      r.label,
      r.athlete_out === null ? "n/a" : r.athlete_out.toFixed(6),
      r.pair_out === null ? "n/a" : r.pair_out.toFixed(6),
      r.respondent_grouped.toFixed(6),
    ]),
  );

  fillSimpleTable(
    document.getElementById("exp-rl-n8-table"),
    ["Bütçe", "Çözücü", "Optimum", "Ort. Fark", "Greedy", "Süre (s)"],
    exp.rl_n8_d11.map((r) => [
      r.budget,
      r.solver,
      r.opt,
      r.mean_gap.toFixed(6),
      r.greedy_opt,
      r.wall_s.toFixed(2),
    ]),
  );

  fillSimpleTable(
    document.getElementById("exp-rl-syn-table"),
    ["N", "rho", "Çözücü", "Puan", "Süre (s)", "vs hill_climb"],
    exp.rl_synthetic_d12.map((r) => [
      r.n,
      r.rho.toFixed(1),
      r.solver,
      r.score.toFixed(4),
      r.wall_s.toFixed(2),
      r.wins_vs_hc,
    ]),
  );

  const wallBox = document.getElementById("exp-wall-bars");
  wallBox.replaceChildren();
  const minS = 115.0;
  const maxS = 125.0;
  for (const r of exp.equal_wall_n32_d12) {
    const item = el("div", "bar-item");
    const meta = el("div", "bar-meta");
    meta.append(
      el("span", "", `${r.solver} (${Math.round(r.evals)} çağrı, ${r.wall_s.toFixed(2)}s)`),
      el("span", "", r.score.toFixed(4)),
    );
    const track = el("div", "bar-track");
    const fill = el("div", "bar-fill");
    fill.style.width = `${Math.max(5, ((r.score - minS) / (maxS - minS)) * 100)}%`;
    track.append(fill);
    item.append(meta, track);
    wallBox.append(item);
  }
}

function fillSimpleTable(tableEl, headers, rows) {
  const thead = el("thead");
  const htr = el("tr");
  for (const h of headers) htr.append(el("th", "", h));
  thead.append(htr);
  const tbody = el("tbody");
  for (const row of rows) {
    const tr = el("tr");
    row.forEach((v, idx) => tr.append(el(idx === 0 ? "th" : "td", "", v)));
    tbody.append(tr);
  }
  tableEl.replaceChildren(thead, tbody);
}

// --------------------------------------------------------------------------- Actions

async function runRecommend() {
  showError(null);
  try {
    const data = await postJson("/api/recommend", buildRequestPayload());
    renderActiveData(data);
  } catch (err) {
    showError(err.message);
  }
}

async function runScore(bracket) {
  showError(null);
  try {
    const payload = { ...buildRequestPayload(), bracket };
    const data = await postJson("/api/score", payload);
    renderActiveData(data);
  } catch (err) {
    showError(err.message);
  }
}

async function runRandom() {
  showError(null);
  try {
    const seedEl = document.getElementById("seed-input");
    const data = await postJson("/api/random", buildRequestPayload());
    seedEl.value = String(Number(seedEl.value || 0) + 1);
    renderActiveData(data);
  } catch (err) {
    showError(err.message);
  }
}

async function loadSyntheticPreset(n) {
  showError(null);
  try {
    const rho = Number(document.getElementById("syn-rho").value);
    const seed = Number(document.getElementById("syn-seed").value);
    const res = await postJson("/api/synthetic", { n, seed, rho });
    document.getElementById("schema-mode").value = "overall";
    state.customRows = res.participants.map((p) => ({
      athlete_id: p.athlete_id,
      overall: String(p.overall),
      seed: "",
      group: "",
    }));
    state.isSynthetic = true;
    renderCustomTable();
    await runRecommend();
  } catch (err) {
    showError(err.message);
  }
}

function handleCsvUpload(file) {
  const reader = new FileReader();
  reader.onload = () => {
    const lines = String(reader.result)
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean);
    if (lines.length < 2) {
      showError("CSV dosyası en az başlık + 2 satır içermelidir.");
      return;
    }
    const headers = lines[0].split(",").map((h) => h.trim());
    const rows = lines.slice(1).map((line) => {
      const parts = line.split(",").map((p) => p.trim());
      const obj = {};
      headers.forEach((h, i) => {
        obj[h] = parts[i] ?? "";
      });
      return obj;
    });
    const hSet = new Set(headers);
    if (EXTRA_COLS.every((c) => hSet.has(c))) {
      document.getElementById("schema-mode").value = "all";
    } else if (ATTRIBUTE_COLS.every((c) => hSet.has(c))) {
      document.getElementById("schema-mode").value = "attrs";
    } else {
      document.getElementById("schema-mode").value = "overall";
    }
    state.customRows = rows;
    state.isSynthetic = false;
    renderCustomTable();
  };
  reader.readAsText(file, "utf-8");
}

function bindEvents() {
  document.querySelectorAll('input[name="source-mode"]').forEach((radio) => {
    radio.addEventListener("change", () => {
      state.sourceMode = radio.value;
      document.getElementById("known-controls").hidden = state.sourceMode !== "known";
      document.getElementById("custom-controls").hidden = state.sourceMode !== "custom";
    });
  });

  document.getElementById("select-all-known").addEventListener("click", () => {
    state.selectedKnown = new Set(state.bootstrap.athletes.map((a) => a.athlete_id));
    renderKnownControls();
  });

  document.getElementById("schema-mode").addEventListener("change", renderCustomTable);
  document.getElementById("add-participant-btn").addEventListener("click", () => {
    const idx = state.customRows.length + 1;
    state.customRows.push({
      athlete_id: `P${String(idx).padStart(2, "0")}`,
      overall: "3.5",
      condition: "3.5",
      power: "3.5",
      endurance: "3.5",
      technique: "3.5",
      combination: "3.5",
      flexibility: "3.5",
      weight_kg: "75",
      best_rank: "2",
      mean_rank: "2.5",
      n_results: "2",
      seed: "",
      group: "",
    });
    state.isSynthetic = false;
    renderCustomTable();
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => loadSyntheticPreset(Number(btn.dataset.n)));
  });

  document.getElementById("csv-upload").addEventListener("change", (ev) => {
    const file = ev.target.files?.[0];
    if (file) handleCsvUpload(file);
  });

  document.getElementById("recommend-btn").addEventListener("click", runRecommend);
  document.getElementById("random-btn").addEventListener("click", runRandom);
  document.getElementById("clear-swap-btn").addEventListener("click", () => {
    state.selectedSwapSlot = null;
    document.getElementById("clear-swap-btn").hidden = true;
    renderBracketTree(state.activeData);
  });

  document.getElementById("bracket-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const text = document.getElementById("bracket-text").value.trim();
    if (text) runScore(text);
  });
}

async function init() {
  setupTheme();
  setupTabs();
  bindEvents();
  try {
    const res = await fetch("/api/bootstrap");
    const boot = await res.json();
    if (!res.ok) throw new Error(boot.error || `HTTP ${res.status}`);
    state.bootstrap = boot;
    state.selectedKnown = new Set(boot.athletes.map((a) => a.athlete_id));
    state.customRows = [1, 2, 3, 4, 5, 6].map((i) => ({
      athlete_id: `P0${i}`,
      overall: (2.8 + i * 0.25).toFixed(2),
      seed: i <= 2 ? String(i) : "",
      group: "",
    }));
    renderKnownControls();
    renderCustomTable();
    renderStaticTables(boot);
    renderActiveData(boot.initial);
  } catch (err) {
    showError(`Başlangıç verisi yüklenemedi: ${err.message}`);
  }
}

init();
