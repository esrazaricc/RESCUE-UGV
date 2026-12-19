#!/usr/bin/env python3
"""V9 web paneli ciktilari (Esra V9 madde 6): termal goruntu, kazazede koordinati, sicaklik, guven skoru.

Iki parca:
  capture(victim, source, stamp_ns, rgb, thermal, depth)  algilama dongusunde, kazazedenin bu karedeki kutusundan
                                                          kucuk kirpinti + sicaklik istatistigi (LivePerception cagirir)
  PanelExporter(out_dir).export(...)                      panel klasoru: result.json + <kimlik>/thermal.png, rgb.png,
                                                          depth.png + index.html (cevrimdisi acilir)
Klasor bicimi Esra'nin rescue_adaptive paneliyle ayni duzende: result.json ve kazazede klasorlerinde rgb/thermal/depth
PNG. Termal renk eslemesi de ayni: (c, c^2, 1 - c).

Sicaklik: termal goruntu santikelvin (uint16) -> K = deger / 100 -> C = K - 273.15. Kutunun icinde insan bandindaki
(aerial_cascade_config localization.thermal_mask_band_k, 298.29-312.25 K) piksellerin medyani ve en buyugu;
ayrica kutudaki en sicak piksel. Simulasyonda bu, termal eklentinin model yuzey sicakligidir; vucut ici sicaklik
olcumu DEGILDIR.
Guven: detection_confidence = son RGB tespit guveni (YOLO); confidence_score = V6 takipci skoru
(0.5 rgb + 0.3 termal + 0.2 derinlik, gozlem sayisiyla); association_confidence = hava-kara eslesmesi
exp(-d2/2). Hicbiri kalibre olasilik degildir; panelde bu not gosterilir.
Yalniz standart kutuphane + NumPy (Gemstone).
"""
import html
import json
import struct
import zlib
from pathlib import Path

import numpy as np

SCHEMA = "rescue_panel_v9"
HUMAN_BAND_K = (298.29, 312.25)          # aerial_cascade_config.json localization.thermal_mask_band_k
CROP_PAD = 0.15


def write_png(path, img):
    """uint8 HxW ya da HxWx3 -> PNG (zlib, standart kutuphane)."""
    a = np.ascontiguousarray(img, dtype=np.uint8)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    h, w, _ = a.shape
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def thermal_colormap(kelvin, lo=None, hi=None):
    k = np.asarray(kelvin, float)
    fin = np.isfinite(k)
    if lo is None:
        lo = float(np.percentile(k[fin], 2)) if fin.any() else 290.0
    if hi is None:
        hi = float(np.percentile(k[fin], 99.5)) if fin.any() else 315.0
    c = np.clip((np.nan_to_num(k, nan=lo) - lo) / max(hi - lo, 1e-6), 0, 1)
    return (np.stack([c, c ** 2, 1 - c], axis=-1) * 255).astype(np.uint8)


def depth_gray(depth, dmax=8.0):
    d = np.asarray(depth, float)
    c = np.clip(np.nan_to_num(d, nan=dmax) / dmax, 0, 1)
    return ((1 - c) * 255).astype(np.uint8)


def _crop_box(bbox, H, W, pad=CROP_PAD):
    x0, y0, x1, y1 = [float(v) for v in bbox]
    px, py = (x1 - x0) * pad + 2, (y1 - y0) * pad + 2
    return (max(0, int(x0 - px)), max(0, int(y0 - py)), min(W, int(np.ceil(x1 + px))), min(H, int(np.ceil(y1 + py))))


def temperature_stats(thermal_ck, bbox):
    """Kutu icindeki sicaklik istatistigi (C). thermal_ck: uint16 santikelvin."""
    if thermal_ck is None or bbox is None:
        return None
    H, W = thermal_ck.shape[:2]
    x0, y0, x1, y1 = [int(round(float(v))) for v in bbox]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    k = thermal_ck[y0:y1, x0:x1].astype(float) / 100.0
    band = k[(k >= HUMAN_BAND_K[0]) & (k <= HUMAN_BAND_K[1])]
    out = {"bbox_max_c": round(float(k.max()) - 273.15, 2), "human_band_pixels": int(band.size),
           "human_band_median_c": None, "human_band_max_c": None, "human_band_k": list(HUMAN_BAND_K)}
    if band.size:
        out["human_band_median_c"] = round(float(np.median(band)) - 273.15, 2)
        out["human_band_max_c"] = round(float(band.max()) - 273.15, 2)
    return out


def capture(victim, source, stamp_ns, rgb, thermal, depth):
    """Kazazedenin bu karedeki kutusundan kirpinti al (victim.last_img[source] bu kareye aitse)."""
    li = victim.last_img.get(source)
    if not li or li.get("stamp_ns") != int(stamp_ns) or li.get("bbox_uv") is None:
        return False
    ref = rgb if rgb is not None else thermal
    if ref is None:
        return False
    H, W = ref.shape[:2]
    bb = li["bbox_uv"]
    x0, y0, x1, y1 = _crop_box(bb, H, W)
    rec = {"stamp_ns": int(stamp_ns), "bbox_uv": list(bb), "crop_box_uv": [x0, y0, x1, y1], "image_hw": [H, W],
           "track_id": li.get("track_id"), "sensors": li.get("sensors")}
    rec["rgb"] = None if rgb is None else np.ascontiguousarray(rgb[y0:y1, x0:x1]).copy()
    rec["thermal_ck"] = None if thermal is None else np.ascontiguousarray(thermal[y0:y1, x0:x1]).copy()
    rec["depth_m"] = None if depth is None else np.ascontiguousarray(depth[y0:y1, x0:x1]).copy()
    tb = li.get("thermal_bbox_uv") or bb
    rec["temperature"] = temperature_stats(thermal, tb) if thermal is not None else None
    victim.panel[source] = rec
    return True


def _upscale(img, min_side=160):
    h, w = img.shape[:2]
    f = max(1, int(np.ceil(min_side / max(1, min(h, w)))))
    return np.repeat(np.repeat(img, f, axis=0), f, axis=1)


class PanelExporter:
    def __init__(self, out_dir):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)

    def _images(self, v):
        """Panel icin tercih: kara kirpintisi (yakin, ayrintili), yoksa hava."""
        files = {}
        for src in ("ground", "aerial"):
            p = v.panel.get(src)
            if not p:
                continue
            d = self.out / v.id
            d.mkdir(exist_ok=True)
            if p.get("thermal_ck") is not None and p["thermal_ck"].size:
                write_png(d / f"{src}_thermal.png", _upscale(thermal_colormap(p["thermal_ck"].astype(float) / 100.0)))
                files.setdefault("thermal", f"{v.id}/{src}_thermal.png")
                files[f"{src}_thermal"] = f"{v.id}/{src}_thermal.png"
            if p.get("rgb") is not None and p["rgb"].size:
                write_png(d / f"{src}_rgb.png", _upscale(p["rgb"]))
                files.setdefault("rgb", f"{v.id}/{src}_rgb.png")
                files[f"{src}_rgb"] = f"{v.id}/{src}_rgb.png"
            if p.get("depth_m") is not None and p["depth_m"].size:
                write_png(d / f"{src}_depth.png", _upscale(depth_gray(p["depth_m"], 30.0 if src == "aerial" else 8.0)))
                files.setdefault("depth", f"{v.id}/{src}_depth.png")
                files[f"{src}_depth"] = f"{v.id}/{src}_depth.png"
        return files

    @staticmethod
    def _temp(v):
        for src in ("ground", "aerial"):
            p = v.panel.get(src)
            if p and p.get("temperature"):
                t = dict(p["temperature"])
                t["source"] = src
                t["stamp_ns"] = p["stamp_ns"]
                return t
        return None

    def export(self, mgr, envelope, survey_report=None, verifications=None, tasks=None, title="RESCUE V9"):
        by_t = {t["target_id"]: t for t in (envelope or {}).get("targets", [])}
        ver = {}
        for r in (verifications or []):
            ver[r.get("victim_id") or r.get("target_id")] = r
        tk = {t["target_id"]: t for t in (tasks or [])}
        victims = []
        for v in sorted(mgr.victims, key=lambda x: x.id):
            t = by_t.get(v.id, {})
            s = v.survey or {}
            wxy = None
            mxy = t.get("map_xy") or s.get("map_xy")
            if mxy is not None and mgr.world_map is not None and mgr.world_map.available:
                w = mgr.world_map.map_to_world(mxy)
                wxy = [round(float(w[0]), 3), round(float(w[1]), 3)]
            vr = ver.get(v.id)
            victims.append({
                "victim_id": v.id,
                "tracking_status": t.get("tracking_status"),
                "map_xy": mxy, "world_xy": wxy,
                "position_source": "current" if t.get("map_xy") else ("aerial_survey" if s else None),
                "sigma_h_m": (t.get("position_uncertainty") or {}).get("sigma_h_m") if t.get("map_xy") else s.get("sigma_h_m"),
                "temperature": self._temp(v),
                "detection_confidence": t.get("detection_confidence", None if v.det_conf is None else round(float(v.det_conf), 4)),
                "confidence_score": None if v.conf_score is None else float(v.conf_score),
                "association_confidence": v.assoc_conf,
                "aerial_survey": {k: s.get(k) for k in ("status", "map_xy", "sigma_h_m", "aerial_observations",
                                                        "detection_confidence_max")} if s else None,
                "current_confirmation": (t.get("current_confirmation") or {}).get("confirmed"),
                "historical_confirmation": bool(v.hist_confirmed),
                "arrival_verification": None if vr is None else vr.get("status"),
                "r18_task_id": (tk.get(v.id) or {}).get("task_id"),
                "reported": bool(v.reported),
                "ground_track_ids": list(v.ground_track_ids),
                "images": self._images(v),
            })
        res = {"schema": SCHEMA, "stamp_ns": None if envelope is None else envelope.get("stamp_ns"),
               "frame_id": "map", "world_map": None if mgr.world_map is None else mgr.world_map.info(),
               "victim_count": len(victims), "victims": victims,
               "coverage": None if survey_report is None else survey_report.get("coverage"),
               "notes": {"temperature": "Termal kamera yuzey sicakligi (simulasyonda model sicakligi); govde ici sicaklik degildir.",
                         "confidence": "detection_confidence (YOLO), confidence_score (V6 takipci) ve association_confidence kalibre olasilik degildir.",
                         "verification": "Yalniz arrival_verification = SAME_VICTIM_VERIFIED guncel kara dogrulamasidir; hava taramasi ve tarihsel dogrulama degildir."},
               "motion_authorized": False}
        res = split_confirmed(res)
        _atomic_text(self.out / "result.json", json.dumps(res, indent=1, allow_nan=False))
        _atomic_text(self.out / "index.html", self._html(res, title))
        if not (self.out / "live.html").exists():
            _atomic_text(self.out / "live.html", LIVE_HTML)
        return res

    @staticmethod
    def _html(res, title):
        e = html.escape
        rows = []
        for v in res["victims"]:
            t = v.get("temperature") or {}
            img = v["images"].get("thermal")
            rgb = v["images"].get("rgb")
            pics = "".join(f'<img src="{e(p)}" alt="{e(k)}">' for k, p in (("termal", img), ("rgb", rgb)) if p)
            fmt = lambda x, n=2: "-" if x is None else f"{x:.{n}f}"
            mxy = v.get("map_xy")
            rows.append(
                f'<section class="card"><h2>{e(v["victim_id"])} <span class="st">{e(str(v.get("arrival_verification") or v.get("tracking_status") or "-"))}</span></h2>'
                f'<div class="pics">{pics or "<p>goruntu yok</p>"}</div><table>'
                f'<tr><th>map x, y</th><td>{"-" if not mxy else f"{mxy[0]:.2f}, {mxy[1]:.2f}"} m (σ {fmt(v.get("sigma_h_m"))} m)</td></tr>'
                f'<tr><th>sicaklik</th><td>{fmt(t.get("human_band_median_c"),1)} °C medyan, {fmt(t.get("human_band_max_c"),1)} °C en yuksek ({e(str(t.get("source") or "-"))})</td></tr>'
                f'<tr><th>tespit guveni</th><td>{fmt(v.get("detection_confidence"))}</td></tr>'
                f'<tr><th>guven skoru</th><td>{fmt(v.get("confidence_score"))}</td></tr>'
                f'<tr><th>hava taramasi</th><td>{e(str((v.get("aerial_survey") or {}).get("status") or "-"))}</td></tr>'
                f'<tr><th>R18 gorevi</th><td>{e(str(v.get("r18_task_id") or "-"))}</td></tr></table></section>')
        notes = "".join(f"<li>{e(x)}</li>" for x in res["notes"].values())
        return (f'<!doctype html><html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                f'<title>{e(title)}</title><style>body{{font-family:system-ui,sans-serif;margin:16px;background:#111;color:#eee}}'
                f'.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}}'
                f'.card{{background:#1c1c1c;border-radius:8px;padding:12px}}h2{{font-size:18px;margin:0 0 8px}}.st{{font-size:12px;color:#9cf}}'
                f'.pics img{{max-width:48%;image-rendering:pixelated;margin-right:2%}}table{{width:100%;font-size:13px}}th{{text-align:left;color:#aaa;width:40%}}'
                f'</style></head><body><h1>{e(title)}</h1><p>{res["victim_count"]} kazazede · map cercevesi · motion_authorized = false</p>'
                f'<div class="grid">{"".join(rows)}</div>{_cand_html(res, e)}<ul>{notes}</ul></body></html>')


def _cand_html(res, e):
    c = res.get("unconfirmed_candidates") or []
    if not c:
        return ""
    tr = "".join(f'<tr><td>{e(x["victim_id"])}</td><td>{e(str(x.get("tracking_status") or "-"))}</td>'
                 f'<td>{e(str((x.get("temperature") or {}).get("human_band_median_c", "-")))}</td>'
                 f'<td>{e(", ".join(x.get("ground_track_ids") or []) or "-")}</td></tr>' for x in c)
    return (f'<h2>Dogrulanmamis adaylar ({len(c)})</h2><p>Kazazede sayilmaz: hava taramasi dogrulamasi ve kara dogrulamasi '
            f'yok.</p><table><tr><th>kimlik</th><th>durum</th><th>sicaklik °C</th><th>kara izleri</th></tr>{tr}</table>')


def split_confirmed(res):
    """Panelde kazazede = hava taramasi AERIAL_CONFIRMED ya da kara tarihsel dogrulamasi olan kayit. Digerleri
    (or. sicak radyatorun dogrulanmamis kara adaylari) 'unconfirmed_candidates' listesine tasinir; goruntuleri
    listelenmez. Esikler degismez; yalniz panelde gosterim ayrimi."""
    allv = list(res.get("victims", [])) + list(res.get("unconfirmed_candidates", []))
    ok = lambda v: bool(v.get("historical_confirmation")) or (v.get("aerial_survey") or {}).get("status") == "AERIAL_CONFIRMED"  # noqa: E731
    res = dict(res)
    res["victims"] = [v for v in allv if ok(v)]
    res["unconfirmed_candidates"] = [{k: v.get(k) for k in ("victim_id", "tracking_status", "map_xy", "temperature",
                                                            "detection_confidence", "ground_track_ids")}
                                     | {"reason": "NOT_CONFIRMED_BY_AERIAL_SURVEY_OR_GROUND"} for v in allv if not ok(v)]
    res["victim_count"] = len(res["victims"])
    return res


def refresh(panel_dir, title="RESCUE V9"):
    """Var olan panel klasorunu result.json'dan yeniden yazar (split_confirmed + index.html)."""
    p = Path(panel_dir)
    res = split_confirmed(json.loads((p / "result.json").read_text(encoding="utf-8")))
    (p / "result.json").write_text(json.dumps(res, indent=1, allow_nan=False), encoding="utf-8")
    (p / "index.html").write_text(PanelExporter._html(res, title), encoding="utf-8")
    return res



# ====================================================================== V9.1: canli panel (Esra V9.1 madde 5)
import os
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

_write_png_v9 = write_png


def write_png(path, img):  # noqa: F811  V9.1: atomik yazim (canli panel yarim dosya okumasin)
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    _write_png_v9(tmp, img)
    os.replace(tmp, path)


def _atomic_text(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


LIVE_HTML = """<!doctype html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>RESCUE V9.1 canli panel</title>
<style>body{font:14px system-ui,sans-serif;margin:16px;background:#111;color:#eee}h1{font-size:18px}
#st{color:#9aa}.g{display:flex;flex-wrap:wrap;gap:12px}.c{background:#1c1c1c;border:1px solid #333;border-radius:8px;
padding:10px;width:300px}.c img{width:100%;image-rendering:pixelated;background:#000;border-radius:4px}
.ok{color:#6d6}.no{color:#fb6}td{padding:1px 6px 1px 0;vertical-align:top}</style></head><body>
<h1>RESCUE V9.1 &middot; canli kazazede paneli</h1><div id="st">baglaniyor...</div><div class="g" id="g"></div>
<script>
const f=(x,n=2)=>x==null?"-":Number(x).toFixed(n);
async function up(){try{const r=await fetch("result.json?t="+Date.now(),{cache:"no-store"});const d=await r.json();
document.getElementById("st").textContent="guncelleme: "+new Date().toLocaleTimeString()+" | kazazede: "+d.victim_count+
" | World->Map: "+((d.world_map||{}).validation_status||"-")+" | motion_authorized: "+d.motion_authorized;
const g=document.getElementById("g");g.innerHTML="";for(const v of d.victims||[]){const im=v.images||{};
const th=im.thermal?'<img src="'+im.thermal+'?t='+Date.now()+'">':'<div>termal goruntu yok</div>';
const t=v.temperature||{};const av=v.arrival_verification||"-";
g.insertAdjacentHTML("beforeend",'<div class="c"><b>'+v.victim_id+'</b> <span class="'+(av=="SAME_VICTIM_VERIFIED"?"ok":"no")+
'">'+av+'</span>'+th+'<table><tr><td>harita (x,y)</td><td>'+f((v.map_xy||[])[0])+', '+f((v.map_xy||[])[1])+' m</td></tr>'+
'<tr><td>dunya (x,y)</td><td>'+f((v.world_xy||[])[0])+', '+f((v.world_xy||[])[1])+' m</td></tr>'+
'<tr><td>konum sigma</td><td>'+f(v.sigma_h_m)+' m</td></tr><tr><td>sicaklik</td><td>'+f(t.human_band_median_c,1)+
' &deg;C (maks '+f(t.bbox_max_c,1)+')</td></tr><tr><td>guven skoru</td><td>'+f(v.confidence_score,3)+
'</td></tr><tr><td>tespit guveni</td><td>'+f(v.detection_confidence,3)+'</td></tr><tr><td>durum</td><td>'+
(v.tracking_status||"-")+'</td></tr><tr><td>R18 gorevi</td><td>'+(v.r18_task_id||"-")+'</td></tr></table></div>');}}
catch(e){document.getElementById("st").textContent="veri bekleniyor ("+e+")";}}
up();setInterval(up,1000);
</script></body></html>"""


class _NoCache(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *a):
        pass


def serve(panel_dir, port=8765, host="127.0.0.1"):
    """Canli paneli yerel HTTP ile sunar (arka plan is parcacigi). Adres: http://127.0.0.1:<port>/live.html
    Panel klasoru live_node tarafindan panel_period_s'de bir yenilenir; sayfa result.json'u 1 s'de bir ceker."""
    Path(panel_dir).mkdir(parents=True, exist_ok=True)
    if not (Path(panel_dir) / "live.html").exists():
        _atomic_text(Path(panel_dir) / "live.html", LIVE_HTML)
    handler = lambda *a, **k: _NoCache(*a, directory=str(panel_dir), **k)  # noqa: E731
    srv = ThreadingHTTPServer((host, int(port)), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://{host}:{srv.server_address[1]}/live.html"

if __name__ == "__main__":
    import sys
    for d in sys.argv[1:]:
        r = refresh(d, title=f"RESCUE V9 · {Path(d).parent.name} {Path(d).name.replace('_panel', '')}")
        print(d, "kazazede", r["victim_count"], "aday", len(r["unconfirmed_candidates"]))
