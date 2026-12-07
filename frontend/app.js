// SpectralCLIP Studio frontend. Talks to the FastAPI backend via the /api prefix
// (nginx reverse-proxies /api -> backend:8000).
const API = "/api";

// ---- tabs ----
document.querySelectorAll(".tab").forEach(t => t.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach(x => x.classList.remove("active"));
  document.querySelectorAll(".panel").forEach(x => x.classList.remove("active"));
  t.classList.add("active");
  document.getElementById(t.dataset.tab).classList.add("active");
  if (t.dataset.tab === "map") { ensureMap(); setTimeout(() => map.invalidateSize(), 100); }
}));

// ---- health + classes ----
let CLASSES = [];
// Vietnam head: the official ESA WorldCover colours of the 8 groups (water blue, trees dark green, built-up red...),
// so the map reads like any land-cover map. Other label sets (19 reBEN classes) get evenly spaced hues.
const COLORS = {
  "Xây dựng": "#fa0000", "Canh tác": "#f096ff", "Đồng cỏ": "#ffff4c", "Cây gỗ (rừng, cây lâu năm)": "#006400",
  "Cây bụi": "#ffbb22", "Đất trống": "#b4b4b4", "Mặt nước": "#0064c8", "Đất ngập nước, rừng ngập mặn": "#0096a0",
};
function colorFor(name) {
  if (COLORS[name]) return COLORS[name];
  const i = Math.max(0, CLASSES.indexOf(name));
  const h = (i * 360 / Math.max(1, CLASSES.length)) | 0;
  return (COLORS[name] = `hsl(${h},65%,55%)`);
}
async function init() {  // the backend needs ~30-60 s to load the models after a (re)start: retry until it answers
  const el = document.getElementById("health");
  try {
    const r = await fetch(`${API}/health`);
    if (!r.ok) throw new Error(r.status);
    const h = await r.json();
    el.textContent = `● ${h.status} — ${h.device} — index ${h.index_size}`;
    el.className = "health ok";
    CLASSES = (await (await fetch(`${API}/classes`)).json()).classes;
    document.getElementById("color-class").innerHTML = CLASSES.map(c => `<option>${c}</option>`).join("");
    loadScenes();
    loadArchives();
  } catch (e) {
    el.textContent = "● máy chủ đang khởi động, tự thử lại sau 5 giây…"; el.className = "health err";
    setTimeout(init, 5000);
  }
}
init();

// ---- search ----
document.getElementById("search-form").addEventListener("submit", e => {
  e.preventDefault(); search(document.getElementById("q").value);
});
document.querySelectorAll(".examples a").forEach(a => a.addEventListener("click", () => {
  document.getElementById("q").value = a.dataset.q; search(a.dataset.q);
}));
// ---- search archives: what the search looks in ----
const archSel = document.getElementById("archive");
let ARCHIVES = [];
async function loadArchives() {
  try {
    ARCHIVES = (await (await fetch(`${API}/archives`)).json()).archives;
    archSel.innerHTML = ARCHIVES.map(a => `<option value="${a.name}">${a.title} · ${a.n.toLocaleString("vi-VN")} ảnh</option>`).join("");
    showArchive();
  } catch (e) { archSel.innerHTML = "<option>— không đọc được danh sách kho —</option>"; }
}
function showArchive() {
  const a = ARCHIVES.find(x => x.name === archSel.value);
  document.getElementById("archive-info").innerHTML = a ?
    `${a.description} <b>${a.n.toLocaleString("vi-VN")}</b> ảnh. ${a.label_source}.` : "";
}
archSel.addEventListener("change", () => { showArchive(); const q = document.getElementById("q").value; if (q.trim()) search(q); });

const vnTime = iso => { const d = new Date(iso); return isNaN(d) ? "" :
  d.toLocaleString("vi-VN", { timeZone: "Asia/Ho_Chi_Minh", hour12: false, dateStyle: "short", timeStyle: "short" }); };
async function search(q) {
  if (!q.trim()) return;
  const out = document.getElementById("results"), sm = document.getElementById("search-summary");
  out.innerHTML = "<div class='lab'>Đang tìm…</div>";
  try {
    const r = await fetch(`${API}/search`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: q, topk: 18, archive: archSel.value }),
    });
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    const d = await r.json();
    sm.innerHTML = `${d.hits.length} ảnh giống nhất trong <b>${d.n_archive.toLocaleString("vi-VN")}</b> ảnh của kho, ` +
      `xếp theo độ tương đồng cosin · câu đưa vào mô hình: “${d.text}”`;
    out.innerHTML = "";
    for (const h of d.hits) {
      const i = h.info || {}, c = document.createElement("div");
      const hit = new Set(h.labels);
      const pred = (h.pred || []).map(p => `<span class="${hit.has(p) ? "ok" : "miss"}">${p}</span>`).join(", ");
      c.className = "card";
      c.innerHTML = `<img src="${API}${h.preview_url}" loading="lazy" title="${i.patch_id || i.scene || ""}">
        <div class="meta">
          <div><span class="rank">#${h.rank}</span> <span class="sim">cosin ${h.score.toFixed(3)}</span></div>
          ${i.date ? `<div class="kv">📅 ${vnTime(i.date)} (giờ VN)${i.platform ? " · " + i.platform : ""}</div>` : ""}
          ${i.place ? `<div class="kv">📍 ${i.place}</div>` : ""}
          ${i.lat != null ? `<div class="kv"><a href="https://www.openstreetmap.org/?mlat=${i.lat}&mlon=${i.lon}#map=13/${i.lat}/${i.lon}" target="_blank">${i.lat.toFixed(4)}, ${i.lon.toFixed(4)}</a>` +
            `${i.cloud_tile != null ? ` · mây ô ${Math.round(i.cloud_tile * 100)} %` : ""}</div>` : ""}
          <div class="lab"><b>Nhãn tham chiếu:</b> ${h.labels.join(", ") || "—"}</div>
          ${pred ? `<div class="lab"><b>Mô hình dự đoán:</b> ${pred}</div>` : ""}
          ${i.patch_id ? `<div class="pid">${i.patch_id}</div>` : ""}
        </div>`;
      out.appendChild(c);
    }
    if (!d.hits.length) out.innerHTML = "<div class='lab'>Không có kết quả.</div>";
  } catch (e) { out.innerHTML = `<div class='lab'>Lỗi: ${e.message}</div>`; }
}

// ---- map: one "Layers & legend" panel (base map, overlays with opacity, interactive legend), GIS-style ----
let map, layer, overlay, FC = null, QUERY = null, BASES;
const HIDDEN = new Set();                 // dominant classes switched off in the legend
const tileOpacity = () => +(document.getElementById("opacity")?.value ?? 0.6);
function ensureMap() {
  if (map) return;
  map = L.map("leaflet", { zoomSnap: 0.5 }).setView([16, 106], 5);
  // Esri World Imagery answers 403 "Access Denied" (Akamai) from this network, so the satellite base is EOX's
  // Sentinel-2 cloudless 2023 mosaic: free for non-commercial use, 10 m, and Sentinel-2 like the model's input.
  BASES = {
    osm: L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", { attribution: "© OpenStreetMap", maxZoom: 19 }),
    sat: L.tileLayer("https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2023_3857/default/g/{z}/{y}/{x}.jpg",
      { attribution: '<a href="https://s2maps.eu">Sentinel-2 cloudless 2023</a> by EOX IT Services GmbH ' +
                     "(chứa dữ liệu Copernicus Sentinel 2023 đã xử lý)", maxNativeZoom: 15, maxZoom: 19 }),
  };
  BASES.osm.addTo(map);
  L.control.scale({ imperial: false, position: "bottomleft" }).addTo(map);

  // full-screen button under the zoom buttons
  const fs = L.control({ position: "topleft" });
  fs.onAdd = () => {
    const b = L.DomUtil.create("a", "leaflet-bar fs-btn");
    b.href = "#"; b.title = "Toàn màn hình (Esc để thoát)"; b.innerHTML = "⛶";
    L.DomEvent.on(b, "click", e => {
      L.DomEvent.preventDefault(e);
      const el = document.getElementById("leaflet");
      document.fullscreenElement ? document.exitFullscreen() : el.requestFullscreen();
    });
    return b;
  };
  fs.addTo(map);
  document.addEventListener("fullscreenchange", () => setTimeout(() => map.invalidateSize(), 100));

  // cursor coordinates
  const xy = L.control({ position: "bottomleft" });
  xy.onAdd = () => L.DomUtil.create("div", "xy-box");
  xy.addTo(map);
  map.on("mousemove", e => { document.querySelector(".xy-box").textContent = `${e.latlng.lat.toFixed(5)}, ${e.latlng.lng.toFixed(5)}`; });

  // the panel
  const panel = L.control({ position: "topright" });
  panel.onAdd = () => {
    const d = L.DomUtil.create("div", "lpanel");
    d.innerHTML = `
      <div class="lp-head"><span>🗂 Lớp & chú giải</span><button class="lp-fold" title="Thu gọn / mở">▾</button></div>
      <div class="lp-body">
        <div class="lp-sec"><div class="lp-t">Bản đồ nền</div>
          <label><input type="radio" name="base" value="osm" checked> OpenStreetMap</label>
          <label><input type="radio" name="base" value="sat"> Ảnh Sentinel-2 không mây 2023</label>
          <label><input type="radio" name="base" value="none"> Không nền</label></div>
        <div class="lp-sec"><div class="lp-t">Lớp phủ</div>
          <label><input type="checkbox" id="lp-img" checked> Ảnh gốc của cảnh <span id="img-kind" class="muted"></span></label>
          <div class="lp-op">độ đậm <input type="range" id="img-opacity" min="0" max="1" step="0.05" value="1"></div>
          <label><input type="checkbox" id="lp-tiles" checked> Bản đồ lớp phủ (ô 1,2 km)</label>
          <div class="lp-op">độ đậm <input type="range" id="opacity" min="0" max="1" step="0.05" value="0.6"></div></div>
        <div class="lp-sec" id="legend"><span class="muted">Chưa có bản đồ: chọn cảnh rồi bấm "Lập bản đồ".</span></div>
      </div>`;
    L.DomEvent.disableClickPropagation(d);
    L.DomEvent.disableScrollPropagation(d);
    d.querySelector(".lp-fold").onclick = () => {
      d.classList.toggle("folded");
      d.querySelector(".lp-fold").textContent = d.classList.contains("folded") ? "▸" : "▾";
    };
    d.querySelectorAll("input[name=base]").forEach(r => r.onchange = () => {
      Object.values(BASES).forEach(b => map.removeLayer(b));
      if (BASES[r.value]) BASES[r.value].addTo(map).bringToBack();
    });
    d.querySelector("#lp-img").onchange = e => overlay && (e.target.checked ? overlay.addTo(map) : map.removeLayer(overlay));
    d.querySelector("#lp-tiles").onchange = e => layer && (e.target.checked ? layer.addTo(map) : map.removeLayer(layer));
    d.querySelector("#img-opacity").oninput = e => overlay && overlay.setOpacity(+e.target.value);
    d.querySelector("#opacity").oninput = restyle;
    d.querySelector("#legend").addEventListener("change", e => {   // legend checkboxes: show / hide one class
      const c = e.target.dataset.cls;
      if (c === undefined) return;
      e.target.checked ? HIDDEN.delete(c) : HIDDEN.add(c);
      restyle();
    });
    return d;
  };
  panel.addTo(map);
}

const tifS1 = document.getElementById("tif-s1");
const tifS2 = document.getElementById("tif-s2");
const runBtn = document.getElementById("run-map");
const sceneSel = document.getElementById("scene");
const HINTS = { "tif-s1": "Sentinel-1 (VV, VH) — bắt buộc…", "tif-s2": "Sentinel-2 12 băng — tuỳ chọn (bỏ trống = chỉ radar)…" };
const source = () => document.querySelector("input[name=src]:checked").value;
const useS1 = document.getElementById("use-s1"), useS2 = document.getElementById("use-s2");
function refreshRun() {  // at least one image: S1 and / or S2
  runBtn.disabled = source() === "server" ? !(sceneSel.value && (useS1.checked || useS2.checked))
                                          : !(tifS1.files[0] || tifS2.files[0]);
}
[useS1, useS2].forEach(c => c.addEventListener("change", refreshRun));

// source switch: scenes already on the server (no upload, any size) or files from this computer
document.querySelectorAll("input[name=src]").forEach(r => r.addEventListener("change", () => {
  document.getElementById("src-server").hidden = source() !== "server";
  document.getElementById("src-upload").hidden = source() !== "upload";
  refreshRun();
}));
sceneSel.addEventListener("change", refreshRun);
async function loadScenes() {
  try {
    const d = await (await fetch(`${API}/scenes`)).json();
    sceneSel.innerHTML = `<option value="">— chọn cảnh (${d.scenes.length}) —</option>` + d.scenes.map(s =>
      `<option value="${s.name}">${s.name}${s.date ? " · " + s.date : ""}${s.cloud != null ? " · mây " + Math.round(s.cloud * 100) + "%" : ""}` +
      ` · ${s.size_mb} MB${s.has_s2 ? "" : " · chỉ S1"}</option>`).join("");
  } catch (e) { sceneSel.innerHTML = "<option value=''>— không đọc được danh sách cảnh —</option>"; }
}  // called by init() once the backend answers

for (const inp of [tifS1, tifS2]) {
  inp.addEventListener("change", () => {
    document.querySelector(`#up-${inp.id.slice(4)} span`).textContent = inp.files[0] ? inp.files[0].name : HINTS[inp.id];
    refreshRun();
  });
}
document.querySelectorAll("button.clear").forEach(b => b.addEventListener("click", () => {  // un-select a file
  const inp = document.getElementById(b.dataset.for);
  inp.value = "";
  inp.dispatchEvent(new Event("change"));
}));

// ---- colouring: dominant class | probability of one class (multi-label) | free-text query (zero-shot) ----
const modeSel = document.getElementById("color-mode"), classSel = document.getElementById("color-class");
const ramp = t => `hsl(${(1 - Math.max(0, Math.min(1, t))) * 240},80%,${45 + 10 * t}%)`;   // blue (low) -> red (high)
function tileValue(f, i) {
  const m = modeSel.value;
  if (m === "class") return f.properties.scores[classSel.value];
  if (m === "query" && QUERY) return (QUERY.sims[i] - QUERY.min) / Math.max(1e-6, QUERY.max - QUERY.min);
  return null;
}
function restyle() {
  if (!layer) return;
  let i = 0;
  layer.eachLayer(l => {
    const v = tileValue(l.feature, i++);
    const off = HIDDEN.has(l.feature.properties.dominant);
    l.setStyle({ fillOpacity: off ? 0 : tileOpacity(), opacity: off ? 0 : 1,
                 fillColor: v == null ? colorFor(l.feature.properties.dominant) : ramp(v) });
  });
  renderLegend();
}
function showModeControls() {
  document.getElementById("mode-class").hidden = modeSel.value !== "class";
  document.getElementById("mode-query").hidden = modeSel.value !== "query";
  restyle();
}
modeSel.addEventListener("change", showModeControls);
classSel.addEventListener("change", restyle);
document.getElementById("query-form").addEventListener("submit", async e => {
  e.preventDefault();
  const q = document.getElementById("query").value.trim();
  if (!q || !FC) return;
  const st = document.getElementById("query-status");
  st.textContent = "Đang tính…";
  const ask = () => fetch(`${API}/query`, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scene_id: FC.meta.scene_id, query: q }) });
  try {
    let r = await ask();
    if (r.status === 404) {
      // The server keeps tile embeddings in memory only (latest 4 scenes, lost on restart): map the scene again, retry.
      st.textContent = "Máy chủ đã xoá dữ liệu của cảnh này khỏi bộ nhớ – đang lập lại bản đồ…";
      if (!(await runMap())) throw new Error("không lập lại được bản đồ");
      modeSel.value = "query"; showModeControls();
      st.textContent = "Đang tính…";
      r = await ask();
    }
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    QUERY = await r.json();
    st.textContent = `cosin ${QUERY.min.toFixed(3)} – ${QUERY.max.toFixed(3)} · câu đưa vào mô hình: “${QUERY.text}”`;
    restyle();
  } catch (err) { st.textContent = "Lỗi: " + err.message; }
});
document.querySelectorAll("#mode-query .examples a").forEach(a => a.addEventListener("click", () => {
  document.getElementById("query").value = a.dataset.q;
  document.getElementById("query-form").requestSubmit();
}));

function popup(p) {  // the multi-label output of one tile: every class with its probability, labels in bold
  const rows = Object.entries(p.scores).sort((a, b) => b[1] - a[1]).map(([k, v]) => {
    const on = p.labels.includes(k);
    return `<div class="pr${on ? " on" : ""}"><span>${k}</span><span class="bar"><i style="width:${(v * 100).toFixed(0)}%"></i></span>${v.toFixed(2)}</div>`;
  }).join("");
  return `<b>Đa nhãn:</b> ${p.labels.join(", ")}<div class="probs">${rows}</div>` +
    `<small>${p.mode} · mây ước lượng ĉ = ${p.c_hat}</small>`;
}

runBtn.addEventListener("click", () => runMap());
async function runMap() {  // maps the scene currently selected; true on success
  ensureMap();
  let ok = false;
  const st = document.getElementById("map-status");
  st.textContent = "Đang nạp + phân loại…"; runBtn.disabled = true;
  try {
    let r;
    if (source() === "server") {
      r = await fetch(`${API}/map-scene`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: sceneSel.value, use_s2: useS2.checked, use_s1: useS1.checked }) });
    } else {
      const fd = new FormData();
      if (tifS1.files[0]) fd.append("s1", tifS1.files[0]);
      if (tifS2.files[0]) fd.append("s2", tifS2.files[0]);
      r = await fetch(`${API}/ingest-geotiff`, { method: "POST", body: fd });
    }
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    FC = await r.json(); QUERY = null; HIDDEN.clear();
    for (const old of [layer, overlay]) if (old) map.removeLayer(old);
    const pv = FC.meta.preview;
    overlay = pv ? L.imageOverlay(`data:image/png;base64,${pv.png}`, pv.bounds,
                                  { opacity: +document.getElementById("img-opacity").value }) : null;
    if (overlay && document.getElementById("lp-img").checked) overlay.addTo(map);
    document.getElementById("img-kind").textContent = pv ? `(${pv.kind})` : "";
    layer = L.geoJSON(FC, {
      style: feat => ({ color: "#222", weight: 1, fillOpacity: tileOpacity(),      // radar only: dashed, optical only: dotted
                        dashArray: { "S1 only": "4 3", "S2 only": "1 4" }[feat.properties.mode] || null }),
      onEachFeature: (feat, lyr) => lyr.bindPopup(() => popup(feat.properties), { maxWidth: 360 }),
    });
    if (document.getElementById("lp-tiles").checked) layer.addTo(map);
    map.fitBounds(layer.getBounds(), { padding: [20, 20] });
    document.getElementById("view").hidden = false;
    const m = FC.meta;
    st.textContent = `${m.tiles}/${m.tiles_total} ô (${m.tiles_s1_only} ô chỉ radar, viền đứt; ${m.tiles_skipped} ô thiếu radar bỏ qua)` +
      (m.tiles_truncated ? ` — CẮT BỚT ${m.tiles_truncated} ô` : "") + ` — CRS ${m.crs}`;
    document.getElementById("query-status").textContent = "";
    renderAcquisition(m);
    showModeControls();
    ok = true;
  } catch (e) { st.textContent = "Lỗi: " + e.message; }
  refreshRun();
  return ok;
}

// ---- export for GIS: GeoJSON (without the base64 preview) and CSV, one row per tile ----
function download(name, text, type, bom = false) {  // BOM only for CSV (Excel); JSON parsers reject it
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([(bom ? "﻿" : "") + text], { type }));
  a.download = name; a.click(); URL.revokeObjectURL(a.href);
}
function fcCsv(fc) {  // same columns as the CLI: spectralclip.serve.geotiff.feature_collection_csv
  const classes = fc.features.length ? Object.keys(fc.features[0].properties.scores) : [];
  const q = v => /[",\r\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v);
  const rows = [["col", "row", "lon", "lat", "mode", "c_hat", "dominant", "dominant_score", "labels", ...classes]];
  for (const f of fc.features) {
    const p = f.properties, ring = f.geometry.coordinates[0].slice(0, -1);
    const mean = i => +(ring.reduce((s, c) => s + c[i], 0) / ring.length).toFixed(6);
    rows.push([p.col, p.row, mean(0), mean(1), p.mode, p.c_hat, p.dominant, p.dominant_score,
               p.labels.join(";"), ...classes.map(c => p.scores[c])]);
  }
  return rows.map(r => r.map(q).join(",")).join("\r\n") + "\r\n";
}
const stem = () => (FC.meta.scene_id || "landcover_map").replace(/[^\w.-]+/g, "_");
document.getElementById("dl-geojson").onclick = () => FC && download(`${stem()}.geojson`,
  JSON.stringify({ ...FC, meta: { ...FC.meta, preview: undefined } }), "application/geo+json");
document.getElementById("dl-csv").onclick = () => FC && download(`${stem()}.csv`, fcCsv(FC), "text/csv", true);

// ---- acquisition metadata: when each image was taken (GeoTIFF tags, or the Sentinel product id in the file name) ----
function fmtTime(iso) {
  const d = new Date(iso);
  if (isNaN(d)) return iso;
  const vn = d.toLocaleString("vi-VN", { timeZone: "Asia/Ho_Chi_Minh", hour12: false });
  return `${vn} (giờ VN) · ${d.toISOString().slice(0, 16).replace("T", " ")} UTC`;
}
function acqRow(title, a, used) {
  if (!used) return `<div class="arow"><b>${title}</b>: không dùng</div>`;
  if (!a) return `<div class="arow warn"><b>${title}</b>: ⚠ ảnh không có thông tin thời điểm chụp</div>`;
  const parts = [];
  if (a.acquisition_datetime) parts.push(`<b>Chụp:</b> ${fmtTime(a.acquisition_datetime)}`);
  else parts.push(`<span class="warn">⚠ không có thời điểm chụp duy nhất</span>`);
  if (a.platform) parts.push(`<b>Vệ tinh:</b> ${a.platform}`);
  if (a.cloud_cover) parts.push(`<b>Mây toàn cảnh:</b> ${(+a.cloud_cover).toFixed(1)} %`);
  if (a.processing_baseline) parts.push(`<b>Mức xử lý:</b> ${a.processing_baseline}`);
  if (a.product_type) parts.push(`<b>Sản phẩm:</b> ${a.product_type}`);
  const ids = (a.products_mosaicked || a.product_id || "").split(";").filter(Boolean);
  if (ids.length) parts.push(`<b>Mã ảnh${ids.length > 1 ? ` (ghép ${ids.length})` : ""}:</b> <span class="mono">${ids.join("<br>")}</span>`);
  if (a.source) parts.push(`<b>Nguồn:</b> ${a.source}`);
  if (a.inferred_from) parts.push(`<i>(suy ra từ tên tệp)</i>`);
  return `<div class="arow"><div class="atitle">${title}</div>${parts.join("<br>")}</div>`;
}
function renderAcquisition(m) {
  const a = m.acquisition || {}, el = document.getElementById("acq");
  const gap = a.s1_s2_gap_hours;
  el.innerHTML = "<b>Thông tin ảnh</b>" + acqRow("Sentinel-2 (quang học)", a.s2, !!m.s2_source) +
    acqRow("Sentinel-1 (radar)", a.s1, !!m.s1_source) +
    (gap != null ? `<div class="arow${gap > 72 ? " warn" : ""}"><b>Lệch thời gian S1 – S2:</b> ${gap < 48 ? gap + " giờ" : (gap / 24).toFixed(1) + " ngày"}` +
                   `${gap > 72 ? " ⚠ bề mặt có thể đã thay đổi giữa hai lần chụp" : ""}</div>` : "");
  el.hidden = false;
  setTimeout(() => map.invalidateSize(), 50);  // the side panel changed height: let Leaflet re-measure the map
}

function renderLegend() {
  const lg = document.getElementById("legend");
  if (!FC || !lg) return;
  const m = modeSel.value, n = FC.features.length;
  const count = {};
  FC.features.forEach(f => { count[f.properties.dominant] = (count[f.properties.dominant] || 0) + 1; });
  const classes = Object.keys(count).sort((a, b) => count[b] - count[a]);
  // one row per class present: visibility checkbox, colour (dominant mode), tile count and share of the scene
  const rows = classes.map(c => `<label class="lrow"><input type="checkbox" data-cls="${c}" ${HIDDEN.has(c) ? "" : "checked"}>` +
    (m === "dominant" ? `<span class="sw" style="background:${colorFor(c)}"></span>` : "") +
    `<span class="lname">${c}</span><span class="lcount">${count[c]} ô · ${Math.round(100 * count[c] / n)} %</span></label>`).join("");
  let head;
  if (m === "dominant") {
    head = `<div class="lp-t">Chú giải – lớp trội của ô</div><div class="muted">Màu = nhóm có xác suất cao nhất; bấm vào một ô để xem
      xác suất của mọi nhóm (đa nhãn). Bỏ tick để ẩn một nhóm.</div>`;
  } else {
    const title = m === "class" ? `Xác suất “${classSel.value}”` : (QUERY ? `Độ giống với “${QUERY.query}”` : "Nhập câu rồi bấm Tô màu");
    const lo = m === "class" ? "0" : (QUERY ? QUERY.min.toFixed(2) : ""), hi = m === "class" ? "1" : (QUERY ? QUERY.max.toFixed(2) : "");
    head = `<div class="lp-t">Chú giải – ${title}</div><div class="rampbar"></div>` +
      `<div class="rampscale"><span>${lo} · thấp</span><span>cao · ${hi}</span></div><div class="muted">` +
      (m === "query" ? "Cosin giữa ảnh và câu (zero-shot) – chỉ so sánh các ô trong cùng cảnh, không phải xác suất."
                     : "Xác suất độc lập của nhóm này – một ô có thể đồng thời cao ở nhiều nhóm (đa nhãn).") +
      " Bỏ tick để ẩn các ô có lớp trội tương ứng.</div>";
  }
  const modes = new Set(FC.features.map(f => f.properties.mode));
  const borders = `<div class="lp-t">Viền ô = nguồn ảnh đã dùng</div><div class="borders">` +
    `${modes.has("S1+S2") ? "<span><i class='b solid'></i>S1 + S2</span>" : ""}` +
    `${modes.has("S1 only") ? "<span><i class='b dash'></i>chỉ radar</span>" : ""}` +
    `${modes.has("S2 only") ? "<span><i class='b dot'></i>chỉ quang học</span>" : ""}</div>`;
  lg.innerHTML = head + `<div class="lrows">${rows}</div>` + borders;
}
