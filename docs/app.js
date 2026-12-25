/* Glacial Lake Watch: Nepal. Everything on the page comes from docs/data/*.json (written by src/build_site.py). */
const J = p => fetch("data/" + p).then(r => (r.ok ? r.json() : null)).catch(() => null);
const fmt = (x, d = 2) => (x === null || x === undefined || Number.isNaN(x) ? "–" : Number(x).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }));
const int = x => (x === null || x === undefined ? "–" : Math.round(x).toLocaleString());
const pct = x => (x === null || x === undefined ? "–" : (x * 100).toFixed(0) + "%");
const BASIN = { kanchenjunga: "Kanchenjunga", arun_barun: "Arun / Barun", khumbu: "Khumbu", rolwaling: "Rolwaling",
  langtang: "Langtang", manang: "Manang", humla: "Humla" };
const colorFor = p => (p === "High" ? "#ff3b5c" : p === "Medium" ? "#ffb020" : "#39c6ff");

Promise.all([J("summary.json"), J("validation.json"), J("baselines_test.json"), J("test_metrics.json"),
  J("lakes_hazard.json"), J("lakes_small.json"), J("lakes_2016.json"), J("flood_paths.json"), J("icimod_pdgl.json"), J("basins.json")])
.then(([summ, val, base, test, haz, small, past, paths, pdgl, basins]) => {
  stats(summ, val);
  const map = buildMap(haz, small, past, paths, pdgl, basins);
  table(haz, val, map);
  validation(val, base, test);
  basinBars(summ);
});

function stats(s, v) {
  if (!s) return;
  const set = (k, t) => (document.querySelector(`[data-k="${k}"]`).textContent = t);
  set("n_lakes_recent", int(s.n_lakes_recent));
  set("area_recent_km2", fmt(s.area_recent_km2, 1));
  const g = (s.area_recent_km2 - s.area_past_km2) / s.area_past_km2;
  set("growth", (g >= 0 ? "+" : "") + (g * 100).toFixed(1) + "%");
  if (v && v.pdgl) set("pdgl", `${v.pdgl.detected_2024}/${v.pdgl.n_in_study_area}`);
}

function popup(p) {
  const pdglNote = p._pdgl ? `<br><span class="tag">ICIMOD PDGL · rank ${p._pdgl}</span>` : "";
  const g = p.new_since_2016 ? "new since 2016" : (p.growth_pct === null ? "–" : (p.growth_pct > 0 ? "+" : "") + fmt(p.growth_pct, 0) + "%");
  return `<b>#${p.risk_rank} · ${p.lake_id}</b> (${BASIN[p.basin] || p.basin})${pdglNote}<br>
    Area 2023–24: <b>${fmt(p.area_km2, 3)} km²</b> · 2016–17: ${fmt(p.area_2016_km2, 3)} km² (${g})<br>
    Elevation ${int(p.elev_m)} m · ${p.lake_type}<br>
    Distance to glacier ${int(p.glacier_dist_m)} m · steep ring ${pct(p.steep_frac)}<br>
    On 60 km flood path: <b>${int(p.pop_exposed)}</b> people, <b>${int(p.bldg_exposed)}</b> buildings${p.first_settlement_km !== null ? ` · first settlement at ${fmt(p.first_settlement_km, 0)} km` : ""}<br>
    Hazard ${fmt(p.hazard_score)} · exposure ${fmt(p.exposure_score)} · <b>risk ${fmt(p.risk_score)}</b>`;
}

function buildMap(haz, small, past, paths, pdgl, basins) {
  const map = L.map("leaflet", { zoomControl: true, preferCanvas: true }).setView([28.2, 85.2], 7);
  const img = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    { maxZoom: 17, attribution: "Imagery © Esri, Maxar, Earthstar Geographics" }).addTo(map);
  const topo = L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", { maxZoom: 16, attribution: "© OpenTopoMap, © OpenStreetMap" });
  const layers = {};
  if (basins) {
    layers["Study basins"] = L.layerGroup(Object.entries(basins).map(([k, b]) =>
      L.rectangle([[b[1], b[0]], [b[3], b[2]]], { color: "#8fb0c6", weight: 1, dashArray: "4 4", fill: false })
        .bindTooltip(BASIN[k] || k, { permanent: false }))).addTo(map);
  }
  if (past) layers["Lakes 2016–17 (outline)"] = L.geoJSON(past, { style: { color: "#ffffff", weight: 1, fill: false, opacity: .7 } });
  if (small) layers["Small lakes < 0.02 km²"] = L.geoJSON(small, { style: { color: "#7fe3ff", weight: 0.6, fillOpacity: .4 } }).addTo(map);
  if (paths) layers["Flood paths (top 60)"] = L.geoJSON(paths, {
    style: f => ({ color: f.properties.risk_rank <= 20 ? "#ff3b5c" : "#ffb020", weight: f.properties.risk_rank <= 20 ? 2.2 : 1.4, opacity: .85 })
  }).addTo(map);
  let lakeLayer = null;
  if (haz) {
    lakeLayer = L.geoJSON(haz, {
      style: f => ({ color: colorFor(f.properties.priority), weight: 1.5, fillOpacity: .55 }),
      onEachFeature: (f, l) => l.bindPopup(() => popup(f.properties), { maxWidth: 340 })
    }).addTo(map);
    layers["Detected lakes ≥ 0.02 km² (2023–24)"] = lakeLayer;
    map.fitBounds(lakeLayer.getBounds(), { padding: [20, 20] });
  }
  if (pdgl) layers["ICIMOD PDGL 2020"] = L.geoJSON(pdgl, {
    style: { color: "#c9ff3b", weight: 2, fill: false, dashArray: "3 3" },
    onEachFeature: (f, l) => l.bindTooltip(`ICIMOD PDGL ${f.properties.GL_ID} · rank ${f.properties.Rank} · ${f.properties.Country}`)
  });
  L.control.layers({ "Satellite": img, "Topographic": topo }, layers, { collapsed: false }).addTo(map);
  L.control.scale({ imperial: false }).addTo(map);
  map._lakeLayer = lakeLayer;
  return map;
}

function table(haz, val, map) {
  if (!haz) return;
  const pdglRanks = {};
  if (val && val.pdgl_table) val.pdgl_table.forEach(r => { if (r.our_risk_rank) pdglRanks[r.our_risk_rank] = r.Rank; });
  const feats = haz.features.slice().sort((a, b) => a.properties.risk_rank - b.properties.risk_rank);
  feats.forEach(f => { if (pdglRanks[f.properties.risk_rank]) f.properties._pdgl = pdglRanks[f.properties.risk_rank]; });
  const tb = document.querySelector("#rank-table tbody");
  feats.slice(0, 25).forEach(f => {
    const p = f.properties;
    const g = p.new_since_2016 ? "new" : (p.growth_pct === null ? "–" : (p.growth_pct > 0 ? "+" : "") + fmt(p.growth_pct, 0) + "%");
    const tr = document.createElement("tr");
    tr.className = p.priority === "High" ? "hi" : p.priority === "Medium" ? "mid" : "";
    tr.innerHTML = `<td class="num">${p.risk_rank}</td><td>${p.lake_id}</td><td>${BASIN[p.basin] || p.basin}</td>
      <td class="num">${fmt(p.area_km2, 3)}</td><td class="num">${g}</td><td class="num">${int(p.glacier_dist_m)} m</td>
      <td class="num">${pct(p.steep_frac)}</td><td class="num">${int(p.pop_exposed)}</td><td class="num">${int(p.bldg_exposed)}</td>
      <td class="num">${p.first_settlement_km === null ? "–" : fmt(p.first_settlement_km, 0) + " km"}</td>
      <td>${p._pdgl ? `<span class="tag">rank ${p._pdgl}</span>` : ""}</td>`;
    tr.onclick = () => {
      document.getElementById("map").scrollIntoView();
      const ll = [p.lat, p.lon];
      map.setView(ll, 13);
      if (map._lakeLayer) map._lakeLayer.eachLayer(l => { if (l.feature.properties.lake_id === p.lake_id) l.openPopup(); });
    };
    tb.appendChild(tr);
  });
}

function bars(el, rows, metric) {
  const box = document.getElementById(el);
  const h = document.createElement("div");
  h.className = "metric-label"; h.textContent = metric.toUpperCase();
  box.appendChild(h);
  rows.forEach(r => {
    const d = document.createElement("div");
    d.className = "bar-row" + (r.cnn ? " cnn" : "");
    d.innerHTML = `<span>${r.name}</span><div class="bar"><i style="width:${(r[metric] || 0) * 100}%"></i></div><span class="v">${fmt(r[metric], 2)}</span>`;
    box.appendChild(d);
  });
}

function validation(val, base, test) {
  const mk = clean => {
    const pick = o => (clean && o.clean ? o.clean : o);
    const rows = [];
    if (test) rows.push({ name: "U-Net v2 (ours)", cnn: true, ...pick(test) });
    if (base && base.lightgbm_pixel) rows.push({ name: "LightGBM pixel", ...pick(base.lightgbm_pixel) });
    if (base && base.ndwi_threshold) rows.push({ name: "NDWI threshold", ...pick(base.ndwi_threshold) });
    if (base && base.v1_deeplab) rows.push({ name: "v1 DeepLabV3*", ...pick(base.v1_deeplab) });
    return rows;
  };
  let clean = true;
  const draw = () => {
    document.getElementById("bars-test").innerHTML = "";
    ["iou", "f1", "precision", "recall"].forEach(m => bars("bars-test", mk(clean), m));
    document.getElementById("bars-test").insertAdjacentHTML("beforeend",
      `<p class="small">* v1 saw these blocks during training. Labels: ${clean ? "cleaned (unlabelled visible lakes ignored)" : "raw survey labels; precision is a lower bound"}.</p>`);
  };
  draw();
  const tg = document.getElementById("toggle-raw");
  if (tg) tg.onclick = e => { e.preventDefault(); clean = !clean; tg.textContent = clean ? "show raw labels" : "show cleaned labels"; draw(); };
  if (base && base.v1_deeplab) document.getElementById("v1-f1").textContent = fmt(base.v1_deeplab.f1);
  if (test && test.object_recall) {
    const o = document.getElementById("obj-recall");
    o.insertAdjacentHTML("beforeend", `<span style="grid-column:1/-1;color:var(--mute)">Share of labelled lakes found (by size)</span>`);
    Object.entries(test.object_recall).forEach(([k, v]) => o.insertAdjacentHTML("beforeend", `<span>${k}</span><span>${pct(v.recall)} (${v.detected}/${v.total})</span>`));
  }

  if (!val) return;
  const p = val.pdgl, kv = document.getElementById("pdgl-stats");
  const add = (k, v) => { kv.insertAdjacentHTML("beforeend", `<span>${k}</span><span>${v}</span>`); };
  add("PDGL lakes in study basins", p.n_in_study_area);
  add("Detected (2016–17 map)", `${p.detected_2016} / ${p.n_in_study_area}`);
  add("Detected (2023–24 map)", `${p.detected_2024} / ${p.n_in_study_area}`);
  add("Area R² vs ICIMOD (2016–17)", fmt(p.area_r2_2016));
  add("Median polygon IoU (2016–17)", fmt(p.median_iou_2016));
  if (p.pdgl_in_our_top20 !== undefined) {
    add("PDGL lakes in our top 20", p.pdgl_in_our_top20);
    add("PDGL lakes in our top 50", p.pdgl_in_our_top50);
    add(`Median risk-rank percentile (of ${p.n_screened_lakes})`, "top " + fmt(p.median_percentile_of_pdgl_in_our_ranking, 0) + "%");
  }
  if (p.median_percentile_of_pdgl_in_hazard_ranking !== undefined) {
    add("Hazard only: PDGL lakes in our top 50", p.pdgl_in_our_hazard_top50);
    add("Hazard only: median percentile", "top " + fmt(p.median_percentile_of_pdgl_in_hazard_ranking, 0) + "%");
    const r = p.median_hazard_percentile_by_icimod_rank || {};
    add("…ICIMOD rank I / II / III", ["I", "II", "III"].map(k => (r[k] === undefined ? "–" : fmt(r[k], 0) + "%")).join(" / "));
  }
  if (val.pdgl_table) scatter("pdgl-scatter", val.pdgl_table.filter(r => r.area_2016 > 0).map(r => [r.icimod_area_km2, r.area_2016]));
  const kb = document.querySelector("#known tbody");
  (val.known_lakes || []).forEach(k => kb.insertAdjacentHTML("beforeend",
    `<tr><td>${k.lake}</td><td class="num">${fmt(k.reference_km2)}</td><td class="num">${k.detected ? fmt(k.pred_area_km2) : "missed"}</td><td class="num">${k.risk_rank || "–"}</td></tr>`));
}

function scatter(el, pts) {
  if (!pts.length) return;
  const W = 300, H = 220, P = 34, mx = Math.max(...pts.flat()) * 1.08;
  const sx = x => P + (x / mx) * (W - P - 10), sy = y => H - P - (y / mx) * (H - P - 10);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%"><line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(mx)}" y2="${sy(mx)}" stroke="#1d3b54" stroke-dasharray="4 4"/>`;
  s += `<line x1="${P}" y1="${H - P}" x2="${W - 10}" y2="${H - P}" stroke="#335"/><line x1="${P}" y1="10" x2="${P}" y2="${H - P}" stroke="#335"/>`;
  pts.forEach(([a, b]) => (s += `<circle cx="${sx(a)}" cy="${sy(b)}" r="4" fill="#39c6ff" fill-opacity=".8"/>`));
  s += `<text x="${W / 2}" y="${H - 6}" text-anchor="middle">ICIMOD area km² (2015)</text>`;
  s += `<text x="10" y="${H / 2}" transform="rotate(-90 10 ${H / 2})" text-anchor="middle">ours km² (2016–17)</text>`;
  s += `<text x="${sx(mx) - 4}" y="${sy(mx) + 14}" text-anchor="end">1:1</text></svg>`;
  document.getElementById(el).innerHTML = s;
}

function basinBars(s) {
  if (!s || !s.by_basin) return;
  const el = document.getElementById("basin-bars");
  const pb = s.by_basin_past || {};
  const mx = Math.max(...Object.values(s.by_basin).map(v => v.area_km2), ...Object.values(pb).map(v => v.area_km2 || 0));
  let html = `<div class="metric-label">LAKE AREA BY BASIN, KM² (grey = 2016–17, blue = 2023–24)</div>`;
  Object.entries(s.by_basin).forEach(([b, v]) => {
    const p = pb[b] ? pb[b].area_km2 : null;
    const ch = p ? ((v.area_km2 - p) / p * 100) : null;
    html += `<div class="bar-row" style="grid-template-columns:130px 1fr 150px"><span>${BASIN[b] || b}</span>
      <div><div class="bar" style="margin-bottom:3px"><i style="width:${(p || 0) / mx * 100}%;background:#4a6a80"></i></div>
      <div class="bar"><i style="width:${v.area_km2 / mx * 100}%"></i></div></div>
      <span class="v">${fmt(p, 1)} → ${fmt(v.area_km2, 1)} ${ch === null ? "" : `(${ch >= 0 ? "+" : ""}${ch.toFixed(0)}%)`}</span></div>`;
  });
  el.innerHTML = html;
}
