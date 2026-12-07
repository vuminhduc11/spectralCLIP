"""FastAPI service exposing SpectralCLIP as a deployable product.

Endpoints
---------
  GET  /health              service + model status
  GET  /classes             the 19 reBEN class names
  POST /classify            multi-label classify an uploaded .npy patch: 14 bands (12 S2 DN + VV, VH dB) or 2 (S1 only)
  POST /search              open-vocabulary text->image search over the index
  POST /ingest-geotiff      Sentinel-1 GeoTIFF (+ optional Sentinel-2) -> GeoJSON land-cover map
  GET  /preview/{id}        RGB preview PNG of an indexed patch
  GET  /                    a minimal browser UI for search

Configuration (environment variables)
  SPECTRALCLIP_CKPT     checkpoint to load (default: paper/tables/block_c/C1_ft.ckpt.pt)
  SPECTRALCLIP_CELL     block-B/C cell the checkpoint belongs to (default: C1_ft)
  SPECTRALCLIP_INDEX    archive index dir for search/preview (default: archive/s2)

Run:
  uvicorn spectralclip.serve.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import io
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from spectralclip.serve.engine import DEFAULT_CKPT, SpectralCLIPEngine
from spectralclip.serve.index import ArchiveIndex

_DEFAULT_INDEX = "archive/s2"

_STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ckpt = os.environ.get("SPECTRALCLIP_CKPT", str(DEFAULT_CKPT))
    index_dir = os.environ.get("SPECTRALCLIP_INDEX", _DEFAULT_INDEX)
    _STATE["engine"] = SpectralCLIPEngine(ckpt, cell=os.environ.get("SPECTRALCLIP_CELL", "C1_ft"))
    # Optional label head, e.g. paper/tables/block_d/vn_head_C1_ft.pt: the whole service then maps 8 WorldCover groups
    # with Vietnamese names (one head per process: the engine is shared by every request).
    if os.environ.get("SPECTRALCLIP_HEAD"):
        _STATE["engine"].load_head(os.environ["SPECTRALCLIP_HEAD"])
    # one or more search archives, comma-separated (e.g. "archive/s1s2,archive/vn"); the name is the folder name
    _STATE["indexes"] = {Path(p).name: ArchiveIndex(p) for p in index_dir.split(",") if Path(p.strip()).exists()}
    if _STATE["indexes"]:
        _STATE["index"] = next(iter(_STATE["indexes"].values()))
    _STATE["ckpt"] = ckpt
    _STATE["head"] = os.environ.get("SPECTRALCLIP_HEAD")
    yield
    _STATE.clear()


app = FastAPI(title="SpectralCLIP Studio", version="1.0", lifespan=lifespan)


class SearchRequest(BaseModel):
    query: str
    topk: int = 12
    archive: str | None = None   # folder name from /archives; default: the first one


@app.get("/health")
def health():
    eng = _STATE.get("engine")
    return {
        "status": "ok" if eng else "loading",
        "ckpt": _STATE.get("ckpt"),
        "head": getattr(eng, "head", None),
        "device": str(eng.device) if eng else None,
        "index_size": _STATE["index"].meta["n"] if "index" in _STATE else 0,
    }


@app.get("/classes")
def classes():
    return {"classes": _STATE["engine"].class_names}


@app.post("/classify")
async def classify(file: UploadFile = File(...), threshold: float | None = None):
    raw = await file.read()
    try:
        arr = np.load(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(400, f"Could not read .npy patch: {exc}")
    patch = torch.as_tensor(arr).float()
    if patch.dim() == 3:
        patch = patch.unsqueeze(0)
    if patch.shape[1] not in (14, 2):
        raise HTTPException(400, f"Expected (B,14,H,W) = 12 S2 bands + VV, VH dB, or (B,2,H,W) S1 only; got {tuple(patch.shape)}")
    s2 = patch[:, :12] if patch.shape[1] == 14 else None
    preds = _STATE["engine"].classify(s2, patch[:, -2:], threshold=threshold)
    return {"predictions": [
        {"labels": p.labels, "mode": p.mode, "c_hat": round(p.c_hat, 3),
         "scores": {k: round(v, 4) for k, v in sorted(p.scores.items(),
                    key=lambda kv: -kv[1])}}
        for p in preds
    ]}


@app.get("/archives")
def archives():
    """What the search looks in: one entry per loaded archive."""
    return {"archives": [{"name": k, "n": ix.meta["n"], "title": ix.meta.get("title") or k,
                          "description": ix.meta.get("description", ""), "label_source": ix.meta.get("label_source", "")}
                         for k, ix in _STATE.get("indexes", {}).items()]}


def _archive(name: str | None) -> tuple[str, ArchiveIndex]:
    ix = _STATE.get("indexes", {})
    if not ix:
        raise HTTPException(503, "No archive index loaded. Build one with `spectralclip build-index`.")
    name = name or next(iter(ix))
    if name not in ix:
        raise HTTPException(404, f"Unknown archive {name!r}; see /archives")
    return name, ix[name]


@app.post("/search")
def search(req: SearchRequest):
    """Zero-shot text -> image search: cosine between every archive item and the framed query, best first."""
    name, idx = _archive(req.archive)
    hits = idx.search(_STATE["engine"], req.query, topk=req.topk)
    return {"query": req.query, "text": idx.query_text(req.query), "archive": name, "n_archive": idx.meta["n"],
            "hits": [{"rank": h.rank + 1, "patch_id": h.patch_id, "score": round(h.score, 4),
                      "labels": h.gt_labels, "pred": h.pred_labels, "info": h.info,
                      "preview_url": f"/preview/{name}/{h.patch_id}"} for h in hits]}


def _optical_engine() -> SpectralCLIPEngine:
    """Optical-only model (R1_ft) for scenes without Sentinel-1: the fusion model was never trained without radar.

    Loaded on first use, with the matching label head (vn_head_R1_ft.pt next to the fusion head) when one is set.
    """
    if "optical" not in _STATE:
        eng = SpectralCLIPEngine(os.environ.get("SPECTRALCLIP_CKPT_OPTICAL", "paper/tables/block_c/R1_ft.ckpt.pt"), cell="R1_ft")
        head = _STATE.get("head")
        if head:
            eng.load_head(head.replace("C1_ft", "R1_ft"))
        _STATE["optical"] = eng
    return _STATE["optical"]


_RECENT = 4  # mapped scenes whose tile embeddings are kept for zero-shot queries


def _remember(fc: dict, emb: torch.Tensor, engine: SpectralCLIPEngine) -> dict:
    """Keep the tile embeddings of a mapped scene (feature order) and the engine that made them under a scene_id,
    the _RECENT latest only."""
    import uuid

    cache = _STATE.setdefault("scene_emb", {})
    sid = uuid.uuid4().hex[:12]
    cache[sid] = (emb, engine)
    for old in list(cache)[:-_RECENT]:
        del cache[old]
    fc["meta"]["scene_id"] = sid
    return fc


class QueryRequest(BaseModel):
    scene_id: str
    query: str


@app.post("/query")
def query(req: QueryRequest):
    """Zero-shot: cosine similarity of every tile of a mapped scene to a free-text query (thesis H39).

    The query is put in the frame "A Sentinel-2 image of {query}." and encoded by the bare text tower, so it needs
    no training for that concept; values are cosines (not probabilities), aligned with the scene's features.
    """
    from spectralclip.prompts.prompt_templates import SENTINEL2_FRAME

    hit = _STATE.get("scene_emb", {}).get(req.scene_id)
    if hit is None:
        raise HTTPException(404, "Scene not in memory any more: map it again.")
    emb, eng = hit
    text = f"{SENTINEL2_FRAME.format(class_name=req.query.strip())}."
    sims = (emb.float() @ eng.text_embed([text]).T).flatten()
    return {"query": req.query, "text": text, "sims": [round(float(v), 4) for v in sims],
            "min": float(sims.min()), "max": float(sims.max())}


@app.post("/ingest-geotiff")
async def ingest_geotiff(
    s1: UploadFile | None = File(None),
    s2: UploadFile | None = File(None),
    tile: int = 120,
    stride: int | None = None,
    threshold: float | None = None,
):
    """Sentinel-1 GeoTIFF (VV, VH) and / or 12-band Sentinel-2 GeoTIFF -> geo-referenced GeoJSON map.

    S1 + S2: fusion model. S1 only (or S2 no-data areas): fusion model from radar alone. S2 only: optical-only model
    (no cloud robustness; c_hat flags cloudy tiles).
    """
    if s1 is None and s2 is None:
        raise HTTPException(400, "Give at least one image: Sentinel-1 and / or Sentinel-2.")
    import tempfile

    from spectralclip.serve.geotiff import classify_scene

    paths: dict[str, str | None] = {"s1": None, "s2": None}
    try:
        for key, up in (("s1", s1), ("s2", s2)):
            if up is None:
                continue
            with tempfile.NamedTemporaryFile(suffix=Path(up.filename or "x.tif").suffix or ".tif", delete=False) as tmp:
                tmp.write(await up.read())
                paths[key] = tmp.name
        eng = _STATE["engine"] if paths["s1"] else _optical_engine()
        fc = _remember(*classify_scene(eng, paths["s2"], paths["s1"], tile=tile, stride=stride, threshold=threshold,
                                       return_embeddings=True,
                                       names={"s1": s1.filename if s1 else None, "s2": s2.filename if s2 else None}),
                       eng)
    except Exception as exc:
        raise HTTPException(400, f"GeoTIFF ingestion failed: {exc}")
    finally:
        for p in paths.values():
            if p:
                os.unlink(p)
    fc["meta"]["s1_source"] = s1.filename if s1 else None
    fc["meta"]["s2_source"] = s2.filename if s2 else None
    return fc


def _scene_dirs() -> dict[str, Path]:
    """Scenes on the server: every folder under SPECTRALCLIP_SCENES holding an s1.tif (optionally s2.tif)."""
    root = Path(os.environ.get("SPECTRALCLIP_SCENES", "/data"))
    if not root.exists():
        return {}
    return {p.parent.relative_to(root).as_posix(): p.parent for p in sorted(root.rglob("s1.tif"))}


@app.get("/scenes")
def scenes():
    out = []
    for name, d in _scene_dirs().items():
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else {}
        out.append({"name": name, "has_s2": (d / "s2.tif").exists(), "date": (meta.get("s2_datetime") or "")[:10],
                    "cloud": meta.get("aoi_cloud_fraction_scl"),
                    "size_mb": round(sum(f.stat().st_size for f in d.glob("s[12].tif")) / 1e6, 1)})
    return {"scenes": out}


class SceneRequest(BaseModel):
    name: str
    use_s2: bool = True
    use_s1: bool = True
    threshold: float | None = None


@app.post("/map-scene")
def map_scene(req: SceneRequest):
    """Map a scene already on the server (no upload): the way to process large scenes."""
    from spectralclip.serve.geotiff import classify_scene

    d = _scene_dirs().get(req.name)  # only listed names are accepted: no arbitrary paths
    if d is None:
        raise HTTPException(404, f"Unknown scene {req.name!r}; see /scenes")
    s2 = d / "s2.tif" if req.use_s2 and (d / "s2.tif").exists() else None
    s1 = d / "s1.tif" if req.use_s1 else None
    if s1 is None and s2 is None:
        raise HTTPException(400, "Choose at least one image: Sentinel-1 and / or Sentinel-2.")
    eng = _STATE["engine"] if s1 else _optical_engine()
    fc = _remember(*classify_scene(eng, s2, s1, threshold=req.threshold, return_embeddings=True), eng)
    fc["meta"]["s1_source"] = f"{req.name}/s1.tif" if s1 else None
    fc["meta"]["s2_source"] = f"{req.name}/s2.tif" if s2 else None
    return fc


@app.get("/preview/{archive}/{patch_id}")
def preview(archive: str, patch_id: int):
    _, idx = _archive(archive)
    path = Path(idx.preview_path(patch_id))
    if not path.exists():
        raise HTTPException(404, "Preview not found.")
    return FileResponse(path, media_type="image/png")


_HTML = """<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SpectralCLIP Studio</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<style>
:root{--bg:#0f1115;--panel:#161922;--line:#262b36;--muted:#8b95a7;--text:#e6e6e6;--accent:#3b82f6;--accent2:#60a5fa}
*{box-sizing:border-box}body{font-family:system-ui,Segoe UI,Arial;margin:0;background:var(--bg);color:var(--text)}
header{display:flex;justify-content:space-between;align-items:center;padding:16px 24px;background:var(--panel);border-bottom:1px solid var(--line)}
h1{font-size:20px;margin:0}.sub{color:var(--muted);font-size:13px;margin-top:4px}
.health{font-size:13px;color:var(--muted)}.health.ok{color:#4ade80}.health.err{color:#f87171}
.tabs{display:flex;gap:6px;padding:12px 24px 0}
.tab{padding:10px 16px;font-size:14px;border:1px solid var(--line);border-bottom:none;background:var(--panel);color:var(--muted);border-radius:8px 8px 0 0;cursor:pointer}
.tab.active{color:var(--text);background:#1d2230;border-color:var(--accent)}
.panel{display:none;padding:24px;max-width:1200px;margin:0 auto}.panel.active{display:block}
input,button{font-size:15px}
input[type=text]{width:70%;padding:12px 14px;border-radius:8px;border:1px solid var(--line);background:#1b1f29;color:var(--text)}
button{padding:12px 18px;border:0;border-radius:8px;background:var(--accent);color:#fff;cursor:pointer}
button:disabled{opacity:.5;cursor:not-allowed}button.ghost{background:#273043}
.upload{display:block;padding:18px;border:1px dashed var(--line);border-radius:10px;background:var(--panel);text-align:center;cursor:pointer;color:var(--muted)}
.upload input{display:none}
.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-top:12px}
.status{font-size:13px;color:var(--muted);min-height:18px;margin-top:8px}
.maprow{display:grid;grid-template-columns:1fr 300px;gap:16px;height:66vh;margin-top:16px}
#leaflet{border-radius:10px;border:1px solid var(--line);overflow:hidden}
.side{overflow:auto;font-size:13px}
.bar{display:flex;align-items:center;gap:8px;margin:4px 0}
.bar .sw{width:13px;height:13px;border-radius:3px;flex:none}
.bar .nm{flex:1}.bar .ct{color:var(--muted)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:14px;margin-top:22px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.card img{width:100%;display:block;background:#000;aspect-ratio:1}
.meta{padding:8px 10px;font-size:12px}.sim{color:var(--accent2);font-weight:600}
.lab{color:var(--muted);margin-top:4px;line-height:1.35}
.ex{color:var(--muted);font-size:13px;margin-top:10px}.ex a{color:var(--accent2);cursor:pointer;margin-right:12px;text-decoration:underline}
.leaflet-popup-content{font-size:12px}
</style></head><body>
<header><div><h1>SpectralCLIP Studio</h1>
<div class="sub">Phân loại lớp phủ Sentinel-2 (12 băng) &mdash; nạp ảnh GeoTIFF của bạn để ra bản đồ</div></div>
<div id="health" class="health">&bull; đang kết nối…</div></header>
<nav class="tabs">
<button class="tab active" data-tab="classify">🛰️ Phân loại GeoTIFF</button>
<button class="tab" data-tab="search">🔍 Tìm kiếm kho</button></nav>

<section id="classify" class="panel active">
  <label class="upload"><input type="file" id="tif" accept=".tif,.tiff">
    <b>Chọn / kéo-thả GeoTIFF Sentinel-2 12 băng</b><br>
    <span id="fname" class="sub">(thứ tự băng B01..B12; thử với <code>sample_scene.tif</code>)</span></label>
  <div class="row">
    <button id="run" disabled>Phân loại &amp; lập bản đồ</button>
    <button id="dl-geo" class="ghost" disabled>⬇ GeoJSON</button>
    <button id="dl-csv" class="ghost" disabled>⬇ CSV</button>
    <div id="cstatus" class="status"></div>
  </div>
  <div class="maprow">
    <div id="leaflet"></div>
    <div class="side"><div id="summary"></div></div>
  </div>
</section>

<section id="search" class="panel">
  <form onsubmit="go(event)"><input type="text" id="q" placeholder="vd: coastal wetland near the sea / a lake surrounded by forest"><button>Tìm</button></form>
  <div class="ex">Thử nhanh:
    <a onclick="run('coastal wetland near the sea')">coastal wetland</a>
    <a onclick="run('a lake surrounded by forest')">lake + forest</a>
    <a onclick="run('dense urban buildings')">urban</a>
    <a onclick="run('agricultural fields')">farmland</a></div>
  <div id="out" class="grid"></div>
</section>

<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
let CLASSES=[],map,layer,lastFC=null;const COLORS={};
function colorFor(n){if(COLORS[n])return COLORS[n];const i=Math.max(0,CLASSES.indexOf(n));
  return COLORS[n]=`hsl(${(i*360/Math.max(1,CLASSES.length))|0},65%,55%)`;}
async function init(){const el=document.getElementById('health');
  try{const h=await(await fetch('/health')).json();
    el.textContent=`● ${h.status} — ${h.device} — index ${h.index_size}`;el.className='health ok';
    CLASSES=(await(await fetch('/classes')).json()).classes;}
  catch(e){el.textContent='● backend lỗi';el.className='health err';}}
init();
document.querySelectorAll('.tab').forEach(t=>t.onclick=()=>{
  document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));
  document.querySelectorAll('.panel').forEach(x=>x.classList.remove('active'));
  t.classList.add('active');document.getElementById(t.dataset.tab).classList.add('active');
  if(t.dataset.tab==='classify'&&map)setTimeout(()=>map.invalidateSize(),120);});
function ensureMap(){if(map)return;map=L.map('leaflet').setView([46,12],4);
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{attribution:'© OpenStreetMap',maxZoom:19}).addTo(map);}
const tif=document.getElementById('tif'),runB=document.getElementById('run');
tif.onchange=()=>{const f=tif.files[0];document.getElementById('fname').textContent=f?f.name:'(thứ tự băng B01..B12)';runB.disabled=!f;};
runB.onclick=async()=>{ensureMap();const f=tif.files[0];if(!f)return;
  const st=document.getElementById('cstatus');st.textContent='Đang nạp + phân loại…';runB.disabled=true;
  try{const fd=new FormData();fd.append('file',f);
    const r=await fetch('/ingest-geotiff',{method:'POST',body:fd});
    if(!r.ok)throw new Error((await r.json()).detail||r.statusText);
    const fc=await r.json();lastFC=fc;
    if(layer)map.removeLayer(layer);
    layer=L.geoJSON(fc,{style:ft=>({color:'#222',weight:1,fillOpacity:.6,fillColor:colorFor(ft.properties.dominant)}),
      onEachFeature:(ft,ly)=>{const p=ft.properties;ly.bindPopup(`<b>${p.dominant}</b> (${p.dominant_score})<br>${p.labels.join(', ')}`);}}).addTo(map);
    map.fitBounds(layer.getBounds(),{padding:[20,20]});
    st.textContent=`${fc.meta.tiles} ô — CRS ${fc.meta.crs}`;
    summarize(fc);document.getElementById('dl-geo').disabled=false;document.getElementById('dl-csv').disabled=false;
  }catch(e){st.textContent='Lỗi: '+e.message;}runB.disabled=false;};
function summarize(fc){const cnt={};for(const ft of fc.features){const d=ft.properties.dominant;cnt[d]=(cnt[d]||0)+1;}
  const tot=fc.features.length;const rows=Object.entries(cnt).sort((a,b)=>b[1]-a[1]);
  let h='<b>Phân bố lớp trội</b>';
  for(const[n,c]of rows){const pct=(100*c/tot).toFixed(0);
    h+=`<div class="bar"><span class="sw" style="background:${colorFor(n)}"></span><span class="nm">${n}</span><span class="ct">${c} (${pct}%)</span></div>`;}
  document.getElementById('summary').innerHTML=h;}
function dl(name,text,type){const b=new Blob([text],{type});const a=document.createElement('a');
  a.href=URL.createObjectURL(b);a.download=name;a.click();}
document.getElementById('dl-geo').onclick=()=>{if(lastFC)dl('landcover_map.geojson',JSON.stringify(lastFC),'application/geo+json');};
document.getElementById('dl-csv').onclick=()=>{if(!lastFC)return;
  let csv='col,row,dominant,dominant_score,labels\\n';
  for(const ft of lastFC.features){const p=ft.properties;
    csv+=`${p.col},${p.row},${p.dominant},${p.dominant_score},"${p.labels.join(';')}"\\n`;}
  dl('landcover_map.csv',csv,'text/csv');};

async function run(q){document.getElementById('q').value=q;await search(q);}
function go(e){e.preventDefault();search(document.getElementById('q').value);}
async function search(q){const out=document.getElementById('out');out.innerHTML='Đang tìm…';
  try{const r=await fetch('/search',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:q,topk:18})});
    const d=await r.json();out.innerHTML='';
    for(const h of d.hits){const c=document.createElement('div');c.className='card';
      c.innerHTML=`<img src="${h.preview_url}" loading="lazy"><div class="meta"><span class="sim">sim ${h.score}</span><div class="lab">${h.labels.join(', ')||'—'}</div></div>`;
      out.appendChild(c);}
    if(!d.hits.length)out.innerHTML='<div class="lab">Không có kết quả (chưa build index?).</div>';
  }catch(e){out.innerHTML='<div class="lab">Lỗi: '+e.message+'</div>';}}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return _HTML
