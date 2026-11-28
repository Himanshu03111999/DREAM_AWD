"""DREAM dMRV Engine v7.1 - farmer-reported vs Sentinel-1 verified AWD (Sentinel-1 + Sentinel-2 + CHIRPS + ESA acquisition plan)
Run:  streamlit run dmrv_awd.py   (Streamlit >= 1.52)
v7.1 PADDY: short server-side band names (v0,h0,v1,h1...) instead of the 70-character Sentinel-1 scene ids -> JSON about 5x smaller, much faster transfer and parsing, same values;
      3x larger pixel requests (up to 4000 px) and time-series requests (up to 400 plots); Sentinel-2 NDVI-peak / LSWI bands are only built when they are used in the verdict
      (or when 'Also compute NDVI peak for display' is ticked) - verdicts unchanged; 32 parallel workers, shorter 429 back-off.
v7.0 PADDY ULTRA-FAST (10k+ plots, same thresholds / same tests / same verdict rules):
      Morton (Z-order) tiling of plots so every Earth-Engine request covers a compact area, numpy-vectorised result assembly (no per-plot pandas groupby / dict-of-dicts / per-plot sort),
      verdict from counts, cached per-plot verdict table in the viewer, raw series stored as float32 without the unused time column.
      Landing template: unused "SAR & lock" card removed.
v6.9.1 audit_plot rewritten in numpy (4x faster, identical output, tested on 3000 random plots) - removes the slow tail after the download.
v6.9 BIG-PORTFOLIO SPEED (10k+ plots): plot auditing now runs WHILE Earth-Engine chunks are still downloading (pipelined, no serial audit phase at the end),
      Morton (Z-order) tiling so every EE request covers a compact area, larger chunks + 24 parallel requests, vectorised per-chunk parsing (numpy, no per-row dicts),
      no pandas iterrows, no giant concat of per-plot frames. Results and thresholds are unchanged from v6.8.
v6.8 SPEED: one Earth-Engine request per chunk (no geometry returned), compact ~10 km tiles, per-plot Sentinel-1 cache, retry on 429/quota,
      CHIRPS as one stacked reduce and in parallel with Sentinel-1, numpy dry-day engine, lazy exports (smaller saves),
      paddy: parallel meta+sample request, numpy drain count, faster day-merge, 16 workers; UI: cached charts/maps, paddy results in a fragment."""
import os, io, re, json, base64, tempfile, time, hashlib, hmac, shutil, math, uuid, gzip, pickle, threading, random, datetime as dt
import numpy as np, pandas as pd, geopandas as gpd, shapely
import streamlit as st, folium, ee, altair as alt
import streamlit.components.v1 as components
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from shapely.geometry import mapping
from folium.plugins import Fullscreen, MousePosition
from streamlit_folium import st_folium
from concurrent.futures import ThreadPoolExecutor as _TPE, as_completed
import warnings; warnings.filterwarnings("ignore", category=DeprecationWarning)
class _Pool(_TPE):
    def __exit__(self, et, ev, tb):
        self.shutdown(wait=et is None, cancel_futures=et is not None); return False
class _Row(dict):
    """Light row object: attribute and item access, much cheaper than a pandas Series per plot."""
    __getattr__ = dict.__getitem__

st.set_page_config(page_title="AWD dMRV Platform", page_icon="🌾", layout="wide", initial_sidebar_state="collapsed")
HF_REPO, HF_FOLDER, DISPLAY_TZ = "himanshuguptta/geotiff-hub", "dmrv_analysis", "Asia/Kolkata"
GEE_PROJECT = os.getenv("EE_PROJECT", "aerobic-polygon-442411-c3")
MAIN_ACCOUNT  = ("kosher", "Himanshugis")     # full access
QUICK_ACCOUNT = ("client", "Client@123")       # client: saved analyses only
AHEAD, TOPN = 20, 10
TAIL = ["Area_ha_GIS", "Area_acre_GIS", "Ranges", "Lat", "Long"]
NAV = [("🗺 Spatial Audit", "Spatial Audit"), ("🌿 Graph CH4 & Stackable Export", "Export"), ("🛰 Multispectral Analysis", "Multispectral Analysis"),
       ("🧪 Ground Truth Verification", "Ground truth"), ("📍 Satellite Path", "Satellite Path"), ("🌾 Paddy Identification", "Paddy")]

if "logout" in st.query_params: st.session_state.clear(); st.query_params.clear()
if "n_rows_w" in st.session_state: st.session_state["n_rows_w"] = st.session_state["n_rows_w"]

# ============================================================ SENTINEL-1 ACQUISITION PLAN (ESA KML)
S1_PAGE = "https://sentinels.copernicus.eu/copernicus/sentinel-1/acquisition-plans"
_KML_RX = re.compile(r'/documents/d/sentinel/(s1[abcd])_mp_user_(\d{8}t\d{6})_(\d{8}t\d{6})[^"\'\s<>)]*', re.I)
def _ft(s): return pd.Timestamp(dt.datetime.strptime(s.upper(), "%Y%m%dT%H%M%S"))
def _utc_now(): return pd.Timestamp.now(tz="UTC").tz_localize(None)

def list_plan_links(html):
    out = {}
    for m in _KML_RX.finditer(html):
        path = m.group(0).split("?")[0]
        out[path] = ("https://sentinels.copernicus.eu" + path, m.group(1).upper(), _ft(m.group(2)), _ft(m.group(3)))
    return list(out.values())

def pick_links(allk, now, ahead):
    end, out = now + pd.Timedelta(days=ahead), []
    for sat in sorted({l[1] for l in allk}):
        for l in sorted((l for l in allk if l[1] == sat and l[3] >= now and l[2] <= end), key=lambda l: l[2], reverse=True):
            out.append(l)
            if l[2] <= now and l[3] >= end: break
    return out

@st.cache_data(show_spinner=False, ttl=3 * 3600)
def fetch_plan_kmls(ahead=25):
    import requests
    H, errs = {"User-Agent": "Mozilla/5.0"}, []
    allk = list_plan_links(requests.get(S1_PAGE, headers=H, timeout=30).text)
    if not allk: raise RuntimeError("ESA page loaded but no plan links were found (layout may have changed).")
    links = pick_links(allk, _utc_now(), ahead)
    if not links: raise RuntimeError(f"ESA lists {len(allk)} plans but none cover the next {ahead} days yet.")
    def get(l):
        for u in (l[0], l[0] + "?download=true"):
            try:
                r = requests.get(u, headers=H, timeout=90); c = r.content
                if c[:2] == b"\x1f\x8b": c = gzip.decompress(c)
                if r.ok and b"<kml" in c[:20000].lower(): return (f"{l[1]}_{l[2]:%Y%m%dT%H%M%S}_{l[3]:%Y%m%dT%H%M%S}.kml", c)
                errs.append(f"{l[1]} HTTP {r.status_code}, not KML")
            except Exception as e: errs.append(f"{l[1]} {type(e).__name__}")
    with _TPE(max_workers=6) as ex: got = tuple(x for x in ex.map(get, links) if x)
    if not got: raise RuntimeError(f"Found {len(links)} plan link(s) but none downloaded ({'; '.join(errs[:3])}).")
    return got

@st.cache_data(show_spinner=False)
def read_footprints(kmls, bbox):
    import xml.etree.ElementTree as ET
    from shapely.geometry import Polygon, box
    bb, rows, covered = box(*bbox), [], {}
    def span(n):
        m = re.search(r"_(\d{8}T\d{6})_(\d{8}T\d{6})", n.upper()); return _ft(m.group(1)), _ft(m.group(2))
    for name, raw in sorted(kmls, key=lambda k: span(k[0])[0], reverse=True):
        cov, new = covered.setdefault(name[:3], []), []
        try: root = ET.parse(io.BytesIO(raw)).getroot()
        except Exception: continue
        for pm in root.iter():
            if not pm.tag.endswith("Placemark"): continue
            d = {x.get("name"): (x.findtext("{*}value") or "").strip() for x in pm.iter() if x.tag.endswith("Data")}
            co = next((k.text for k in pm.iter() if k.tag.endswith("coordinates") and k.text), None)
            if not co or not d.get("ObservationTimeStart") or d.get("Mode") != "IW" or d.get("Polarisation") != "DV": continue
            pts = [tuple(map(float, q.split(",")[:2])) for q in co.split() if "," in q]
            if len(pts) < 4: continue
            poly, t = Polygon(pts), pd.to_datetime(d["ObservationTimeStart"], utc=True).tz_localize(None)
            if poly.is_valid and poly.intersects(bb) and not any(a <= t <= b for a, b in cov):
                new.append(dict(sat=d.get("SatelliteId") or name[:3], time=t, geometry=poly))
        rows += new; cov.append(span(name))
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=4326) if rows else gpd.GeoDataFrame(columns=["sat", "time", "geometry"], geometry="geometry", crs=4326)

_TZF = []
def tz_for(lon, lat):
    try:
        from timezonefinder import TimezoneFinder
        if not _TZF: _TZF.append(TimezoneFinder())
        z = _TZF[0].timezone_at(lng=float(lon), lat=float(lat))
        if z: return z
    except Exception: pass
    if 68 <= lon <= 98 and 6 <= lat <= 37: return "Asia/Kolkata"
    h = int(round(lon / 15)); return f"Etc/GMT{-h:+d}" if h else "UTC"

def to_local(t, tz):
    try: return pd.Timestamp(t).tz_localize("UTC").tz_convert(tz).strftime("%Y-%m-%d %H:%M:%S")
    except Exception: return ""

def sat_plan(gdf, ahead=AHEAD):
    try:
        kmls = fetch_plan_kmls(ahead + 5)
        fp = read_footprints(kmls, tuple(gdf.total_bounds + np.array([-1, -1, 1, 1])))
        now = _utc_now()
        L = fp[(fp.time >= now) & (fp.time <= now + pd.Timedelta(days=ahead))].drop_duplicates(["sat", "time"]).reset_index(drop=True)
        P = gpd.GeoDataFrame({"pid": gdf.pid.to_numpy()}, geometry=gdf.geometry.to_numpy(), crs=4326)
        ps = (pd.DataFrame(gpd.sjoin(P, L[["sat", "time", "geometry"]], predicate="intersects")[["pid", "sat", "time"]])
              if not L.empty else pd.DataFrame(columns=["pid", "sat", "time"])).sort_values(["pid", "time"])
        grp = {k: v for k, v in ps.groupby("pid")}
        rows, tips = [], {}
        for p in gdf.itertuples():
            tz, sub = tz_for(p.lon_c, p.lat_c), grp.get(p.pid)
            if sub is None or sub.empty:
                rows.append(dict(Plot=p.pid, Satellite="", Pass_UTC=f"No pass in next {ahead} days", Pass_local="", Time_zone=tz, Days_ahead=None)); tips[p.pid] = "No pass"; continue
            lst = []
            for s in sub.itertuples():
                loc = to_local(s.time, tz)
                rows.append(dict(Plot=p.pid, Satellite=s.sat, Pass_UTC=f"{s.time:%Y-%m-%d %H:%M:%S}", Pass_local=loc, Time_zone=tz, Days_ahead=round((s.time - now).total_seconds() / 86400, 1)))
                lst.append(f"{s.sat} {loc}")
            tips[p.pid] = "<br>".join(lst[:15]) + (f"<br>…+{len(lst) - 15} more" if len(lst) > 15 else "") + f"<br>({tz})"
        if not L.empty:
            c = L.geometry.centroid; L["utc"] = L.time.dt.strftime("%Y-%m-%d %H:%M:%S")
            L["local"] = [to_local(t, tz_for(x, y)) for t, x, y in zip(L.time, c.x, c.y)]
        return dict(tbl=pd.DataFrame(rows), lines=L, tips=tips, kmls=[n for n, _ in kmls], n_passes=len(ps), ahead=ahead,
                    diag=f"{len(kmls)} plan file(s) read · {len(fp)} IW VV/VH footprints near your plots · {len(L)} in the next {ahead} days")
    except Exception as e:
        return dict(err=f"{type(e).__name__}: {e}")

# ============================================================ STYLE
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html{font-size:12.5px;} html,body,[class*="css"],.stApp{font-family:'Inter',sans-serif;}
.stApp{background:linear-gradient(180deg,#E4F0FE 0%,#F3F8FF 45%,#EAF3FC 100%);}
[data-testid=stSidebar]{background:linear-gradient(180deg,#0A2A57 0%,#103A78 100%);border-right:none;position:relative;}
[data-testid=stSidebarContent],[data-testid=stSidebarHeader]{position:static !important;}
[data-testid=stSidebarCollapseButton] *{color:#fff !important;}
[data-testid=stSidebarCollapseButton]{position:absolute !important;top:50%;right:6px;transform:translateY(-50%);z-index:50;background:rgba(255,255,255,.14);border-radius:8px;}
[data-testid=stSidebar] [data-testid=stMarkdownContainer] p,[data-testid=stSidebar] label p{color:#DDE8FA !important;font-size:.78rem;}
[data-testid=stSidebar] [data-testid=stCaptionContainer] *{color:#8FB0E3 !important;}
[data-testid=stSidebar] [data-testid=stExpander]{border:1px solid rgba(255,255,255,.18) !important;border-radius:10px;background:rgba(255,255,255,.06) !important;}
[data-testid=stSidebar] [data-testid=stExpander] details,[data-testid=stSidebar] [data-testid=stExpander] details>div,[data-testid=stSidebar] [data-testid=stExpanderDetails],[data-testid=stSidebar] [data-testid=stExpander] summary{background:transparent !important;}
[data-testid=stSidebar] [data-testid=stExpander] summary,[data-testid=stSidebar] [data-testid=stExpander] summary *{color:#fff !important;font-weight:600;font-size:.8rem;}
[data-testid=stSidebar] [data-testid=stForm]{border:none !important;padding:0 !important;background:transparent !important;}
[data-testid=stSidebar] [data-testid=stSliderThumbValue],[data-testid=stSidebar] [data-testid=stTickBarMin],[data-testid=stSidebar] [data-testid=stTickBarMax]{color:#fff !important;}
[data-stale="true"]{opacity:.45 !important;transition:opacity .12s;}
.st-key-savedws,.st-key-savedws [data-stale="true"],[data-stale="true"]:has(.st-key-savedws){opacity:1 !important;}
[data-testid=stMain]:has(.in-saved):has([data-stale="true"]:not(:has(.vbar))):not(:has(.st-key-savedws [data-stale="true"]))::after{content:"Opening… please wait";position:fixed;inset:0;z-index:99990;display:flex;align-items:center;justify-content:center;padding-top:70px;
 background:linear-gradient(180deg,#E4F0FE,#F3F8FF);color:#0A2342;font-weight:700;font-size:1rem;}
[data-testid=stMain]:has(.in-saved):has([data-stale="true"]:not(:has(.vbar))):not(:has(.st-key-savedws [data-stale="true"]))::before{content:"";position:fixed;left:50%;top:calc(50% - 22px);width:34px;height:34px;margin-left:-17px;z-index:99991;
 border:4px solid #C9D8EE;border-top-color:#1D5FD1;border-radius:50%;animation:dmspin .8s linear infinite;}
@keyframes dmspin{to{transform:rotate(360deg)}}
@keyframes dmshim{0%{background-position:-1200px 0}100%{background-position:1200px 0}}
[class*="st-key-plw"]{position:relative;border-radius:14px;overflow:hidden;border:1px solid #DCE8F7;
 background:linear-gradient(90deg,#EEF4FC 25%,#F9FCFF 45%,#EEF4FC 65%);background-size:1200px 100%;animation:dmshim 1.4s linear infinite;}
[class*="st-key-plw"]::before{content:"📈 Loading chart…";position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);color:#6B84A3;font-size:.85rem;font-weight:600;z-index:0;}
[class*="st-key-plw"]>*{position:relative;z-index:1;}
[class*="st-key-plw"]:has(.js-plotly-plot){animation:none;background:#fff;}
[class*="st-key-plw"]:has(.js-plotly-plot)::before{display:none;}
[class*="st-key-plw720_"]{min-height:722px;} [class*="st-key-plw680_"]{min-height:682px;} [class*="st-key-plw380_"]{min-height:382px;} [class*="st-key-plw300_"]{min-height:302px;}
.sb-brand{color:#fff;font-weight:800;font-size:1.05rem;} .sb-brand span{color:#7DB8F5;}
.sb-h{color:#7DB8F5;font-size:.62rem;font-weight:700;letter-spacing:1.2px;text-transform:uppercase;margin:14px 0 4px 0;}
.block-container{padding-top:.9rem;padding-bottom:1rem;max-width:1600px;}
#MainMenu,footer,[data-testid=stMainMenu],[data-testid=stToolbarActions],[data-testid=stDecoration],[data-testid=stStatusWidget],.stAppDeployButton{display:none !important;}
header[data-testid=stHeader]{background:transparent;height:0;}
[data-testid=stSidebarCollapsedControl],[data-testid=collapsedControl],[data-testid=stExpandSidebarButton]{position:fixed !important;top:50%;left:0;transform:translateY(-50%);z-index:99999;display:flex !important;visibility:visible !important;background:#0A2342;border-radius:0 10px 10px 0;padding:10px 4px;}
[data-testid=stSidebarCollapsedControl] *,[data-testid=collapsedControl] *,[data-testid=stExpandSidebarButton] *{color:#fff !important;fill:#fff !important;}
.hero{background:#fff;border:1px solid #D6E2F3;border-radius:14px;overflow:hidden;box-shadow:0 3px 10px rgba(10,35,66,.10);margin-bottom:10px;}
.hero .strip{background:linear-gradient(90deg,#071B3A,#0F3A7D 55%,#1D5FD1);color:#DCE9FF;font-size:.56rem;letter-spacing:.8px;text-transform:uppercase;font-weight:600;padding:3px 16px;display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;}
.hero .body{display:flex;align-items:center;gap:10px;padding:5px 16px;flex-wrap:wrap;}
.hero img{height:28px;} .hero h2{margin:0;font-weight:800;font-size:1.2rem;line-height:1.05;color:#0A2342;}
.hero small{display:block;color:#5E6E80;font-size:.72rem;} .sp{flex:1;}
.chip{display:inline-flex;align-items:center;border:1px solid #D0DCEE;background:#fff;color:#0A2342;border-radius:7px;padding:3px 9px;font-size:.68rem;font-weight:500;text-decoration:none;}
.chip.ok{background:#0A2342;color:#fff !important;border-color:#0A2342;font-weight:600;} a.chip.ok:hover{background:#B42318;border-color:#B42318;}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px;} .dot.on{background:#22C55E;box-shadow:0 0 0 3px rgba(34,197,94,.28);} .dot.off{background:#9CA3AF;}
.st-key-nav button{border-radius:10px;border:1px solid #C9D8EE;background:#fff;min-height:0;padding:7px 6px;box-shadow:none;}
.st-key-nav button p{color:#0A2342;font-size:.72rem;font-weight:600;line-height:1.2;white-space:normal;}
.st-key-nav button[kind=primary]{background:#0A2342 !important;border-color:#0A2342 !important;} .st-key-nav button[kind=primary] p{color:#fff !important;}
.st-key-nav button:disabled{opacity:.45;}
.st-key-nav .st-key-arrows [data-testid=stHorizontalBlock]{gap:3px !important;}
.st-key-nav .st-key-arrows button{background:#EAF1FC;border-color:#B5CBEA;padding:7px 0;}
.st-key-nav .st-key-savebox button{background:linear-gradient(90deg,#1D5FD1,#0FB5A6) !important;border:none !important;}
.st-key-nav .st-key-savebox button p{color:#fff !important;font-weight:700;}
.kpi,.card,.sv,.ev{background:#fff;border:1px solid #DCE8F7;border-radius:14px;box-shadow:0 4px 14px rgba(47,128,237,.07);}
.kpi{padding:12px 16px;display:flex;gap:14px;align-items:center;} .kpi .ic{width:40px;height:40px;border-radius:14px;display:flex;align-items:center;justify-content:center;font-size:1.4rem;}
.kpi .v{font-size:1.15rem;font-weight:800;color:#12325C;line-height:1.1;} .kpi .l{color:#6B84A3;font-size:.7rem;margin-top:2px;}
.card{padding:14px 18px;} .card h4{margin:0 0 8px 0;color:#12325C;font-size:1rem;}
.row{display:flex;justify-content:space-between;gap:14px;padding:4px 0;border-bottom:1px dashed #E6EEF9;font-size:.78rem;}
.row span:first-child{color:#6B84A3;} .row span:last-child{color:#12325C;font-weight:600;}
.badge{padding:3px 10px;border-radius:999px;font-size:.75rem;font-weight:700;}
.b-ok{background:#DFF7E8;color:#16874A;} .b-warn{background:#FFF1D6;color:#B7791F;} .b-bad{background:#FDE5E5;color:#C53030;} .b-gray{background:#EDF1F7;color:#5A6B82;}
.ev{border-left:6px solid var(--c);padding:12px 16px;box-shadow:none;} .ev b{color:#12325C;} .ev .m{color:#6B84A3;font-size:.82rem;margin-top:4px;line-height:1.5;}
.vbar{position:fixed;right:10px;top:64px;bottom:18px;width:12px;background:#D6E4F7;border-radius:8px;z-index:99998;overflow:hidden;}
.vfill{width:100%;background:linear-gradient(180deg,#1D5FD1,#0FB5A6);border-radius:8px;}
.vlbl{position:fixed;right:30px;top:64px;z-index:99998;background:#0A2342;color:#fff;border-radius:8px;padding:5px 10px;font-size:.72rem;font-weight:600;}
[class*="st-key-jobcancel"]{position:fixed;right:30px;top:98px;z-index:99999;width:auto !important;}
[class*="st-key-jobcancel"] button{background:#B42318 !important;border:none !important;border-radius:8px;min-height:0;padding:4px 12px;}
[class*="st-key-jobcancel"] button p{color:#fff !important;font-size:.72rem;font-weight:700;}
.sv{overflow:hidden;margin-bottom:6px;} .sv img{width:100%;height:150px;object-fit:cover;display:block;background:#0A2342;}
.sv .b{padding:10px 12px;} .sv .b b{color:#12325C;font-size:.88rem;display:block;margin-bottom:4px;}
.sv .m{color:#6B84A3;font-size:.72rem;line-height:1.65;} .sv .m em{font-style:normal;color:#12325C;font-weight:600;}
[data-testid=stMain] [data-testid=stExpander]{background:#fff;border:1px solid #DCE8F7;border-radius:14px;}
[data-testid=stMain] label[data-baseweb=radio]{background:#fff;border:1px solid #C9D8EE;border-radius:10px;padding:5px 13px;margin:0 !important;}
[data-testid=stMain] label[data-baseweb=radio]>div:first-child{display:none;}
[data-testid=stMain] label[data-baseweb=radio]:has(input:checked){background:#0A2342;border-color:#0A2342;}
[data-testid=stMain] label[data-baseweb=radio]:has(input:checked) p{color:#fff !important;}
[data-testid=stMain] div[role=radiogroup]{gap:6px;flex-wrap:wrap;}
.lg-card{display:flex;gap:11px;align-items:center;background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.2);border-radius:12px;padding:10px 12px;margin-bottom:8px;}
.lg-card b{display:block;color:#fff;font-size:.85rem;} .lg-card span{display:block;color:#9DB9E6;font-size:.68rem;}
.lg-ic{width:34px;height:34px;flex:none;border-radius:10px;display:flex;align-items:center;justify-content:center;background:linear-gradient(135deg,#1D5FD1,#0FB5A6);}
.lg-ic.ok{background:#16A34A;color:#fff;font-weight:800;}
[data-testid=stSidebar] [data-testid=stTextInput] input,[data-testid=stSidebar] textarea{background:rgba(255,255,255,.96) !important;color:#0A2342 !important;border-radius:9px;font-size:.8rem;}
[data-testid=stSidebar] button[kind=primary],[data-testid=stSidebar] button[kind=primaryFormSubmit]{background:linear-gradient(90deg,#1D5FD1,#0FB5A6) !important;border:none !important;color:#fff !important;font-weight:700;border-radius:10px;}
[data-testid=stSidebar] button[kind=secondary]{background:rgba(255,255,255,.08) !important;border:1px solid rgba(255,255,255,.28) !important;color:#fff !important;border-radius:10px;}
[data-testid=stSidebar] button p{color:#fff !important;}
[data-testid=stSidebar] [data-testid=stFileUploaderDropzone]{background:rgba(255,255,255,.08);border:1px dashed rgba(255,255,255,.4);border-radius:12px;}
[data-testid=stSidebar] [data-testid=stFileUploader] *{color:#fff !important;} [data-testid=stSidebar] [data-testid=stFileUploader] svg{fill:#fff !important;}
[data-testid=stSidebar] [data-testid=stFileUploader] [data-testid=stFileUploaderFile],
[data-testid=stSidebar] [data-testid=stFileUploader] [data-testid=stFileChip]{background:#fff !important;border-radius:10px;padding:4px 8px;}
[data-testid=stSidebar] [data-testid=stFileUploader] [data-testid=stFileUploaderFile] *,
[data-testid=stSidebar] [data-testid=stFileUploader] [data-testid=stFileChip] *,
[data-testid=stSidebar] [data-testid=stFileUploader] [data-testid=stFileUploaderFileName],
[data-testid=stSidebar] [data-testid=stFileUploader] [data-testid=stFileChipName],
[data-testid=stSidebar] [data-testid=stFileUploader] ul *,
[data-testid=stSidebar] [data-testid=stFileUploader] li *{color:#000 !important;-webkit-text-fill-color:#000 !important;}
[data-testid=stSidebar] [data-testid=stFileUploader] [data-testid=stFileUploaderFile] svg,
[data-testid=stSidebar] [data-testid=stFileUploader] [data-testid=stFileChip] svg,
[data-testid=stSidebar] [data-testid=stFileUploader] li svg{fill:#000 !important;color:#000 !important;}
[data-testid=stMain] [data-testid=stMetric]{background:#fff;border:1px solid #DCE8F7;border-radius:14px;padding:10px 14px;box-shadow:0 4px 14px rgba(47,128,237,.07);}
[data-testid=stMain] [data-testid=stMetricLabel] p{color:#6B84A3;font-size:.72rem;font-weight:600;}
[data-testid=stMain] [data-testid=stMetricValue]{color:#12325C;font-weight:800;}
[class*="st-key-pcard"]{background:#fff;border:1px solid #DCE8F7;border-radius:14px;padding:12px 16px;box-shadow:0 4px 14px rgba(47,128,237,.07);margin-bottom:10px;}
[data-testid=stMain] [data-testid=stDataFrame]{border:1px solid #DCE8F7;border-radius:14px;overflow:hidden;}
[data-testid=stSidebar] .st-key-demo button[kind=primary]{box-shadow:0 0 0 2px #7DB8F5 inset,0 0 14px rgba(125,184,245,.55) !important;}
[data-testid=stSidebar] button:active{transform:scale(.97);filter:brightness(1.18);}
.chip.login{cursor:pointer;}
.pleg{display:flex;gap:8px;flex-wrap:wrap;margin:2px 0 10px;align-items:center;font-size:.75rem;color:#6B84A3;}
</style>""", unsafe_allow_html=True)

LANDING = r"""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap" rel="stylesheet">
<style>
:root{--n:#0A2342;--b:#1D5FD1;--t:#0FB5A6;--l:#DCE8F7}*{box-sizing:border-box}body{margin:0;font-family:Inter,sans-serif;color:var(--n);background:transparent}
html,body{overflow:hidden}.w{max-width:1400px;margin:auto;padding:2px 2px 4px}p{color:#4A5F7A;line-height:1.55;font-size:12px;margin:5px 0}
.hero{padding:26px;border-radius:18px;color:#fff;background:linear-gradient(120deg,#071B3A,#0F3A7D 60%,#1D5FD1)}
.hero h1{font-size:27px;line-height:1.15;margin:10px 0;font-weight:800}.hero h1 span{background:linear-gradient(90deg,#7DB8F5,#5EEAD4);-webkit-background-clip:text;color:transparent}.hero p{color:#CFE0FA;font-size:12.5px;max-width:760px}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}.chip{background:rgba(255,255,255,.09);border:1px solid rgba(255,255,255,.2);border-radius:10px;padding:8px 12px}
.chip b{display:block;font-size:14px}.chip span{font-size:9.5px;color:#A9C4EE}
.g4{display:grid;grid-template-columns:repeat(6,1fr);gap:8px;margin-top:16px}.g4 .pil{padding:10px}.g4 .pil h3{font-size:12px}.g4 .pil p{font-size:10.5px;line-height:1.45}.g4 .pil .ic{width:32px;height:32px;font-size:16px}
.pil{background:#fff;border:1px solid var(--l);border-radius:14px;padding:14px;box-shadow:0 4px 14px rgba(47,128,237,.08)}
.pil .ic{width:38px;height:38px;border-radius:11px;display:flex;align-items:center;justify-content:center;font-size:18px;margin-bottom:8px;color:#fff}
.pil h3{margin:3px 0;font-size:13px}.pil p{font-size:11.5px}
.cta{margin-top:22px;text-align:center;padding:20px;border-radius:14px;background:linear-gradient(90deg,#0A2342,#1D5FD1);color:#fff;cursor:pointer}
.cta h3{margin:0 0 4px;font-size:16px}.cta p{color:#CFE0FA;margin:0}
.cta button{margin-top:10px;background:#fff;color:var(--n);border:none;border-radius:9px;padding:7px 16px;font:700 11.5px Inter;cursor:pointer}
@media(max-width:1100px){.g4{grid-template-columns:repeat(3,1fr)}}@media(max-width:700px){.g4{grid-template-columns:1fr 1fr}}
</style>
<div class="w"><div class="hero"><b style="font-size:10px;letter-spacing:.6px">AUDIT-GRADE RICE dMRV • VM0051 &amp; DREAM READY</b>
<h1>Turn Paddy Water Cycles into <span>Bankable, Audit-Proof</span> Carbon Credits.</h1>
<p>Compare farmer-reported aeration with Sentinel-1 radar and CHIRPS rainfall, plot by plot. Cloud-penetrating SAR, buffer gating and a flowering lock replace paper trails and manual spot checks. A 2–5 year Sentinel-1 + Sentinel-2 paddy baseline shows which plots were really rice before the project.</p>
<div class="chips"><div class="chip"><b>6–12 d</b><span>Sentinel-1 revisit</span></div><div class="chip"><b>−10 m</b><span>Edge-buffer gate</span></div>
<div class="chip"><b>≥ 3 days</b><span>Creditable dry spell</span></div><div class="chip"><b>CHIRPS V3</b><span>Rain gap-fill</span></div><div class="chip"><b>2–5 yr</b><span>Paddy baseline</span></div></div></div>
<div class="g4">
<div class="pil"><div class="ic" style="background:#1D5FD1">🗺</div><h3>Spatial audit</h3><p>Buffer gate and cluster polygons over satellite imagery.</p></div>
<div class="pil"><div class="ic" style="background:#0FB5A6">🌧</div><h3>CH₄ &amp; export</h3><p>Rain-aware 3-day rule turns dry days into tCO₂e, with CSV, KML and GeoJSON export.</p></div>
<div class="pil"><div class="ic" style="background:#16A34A">🌿</div><h3>Multispectral</h3><p>Sentinel-2 NDVI, NDMI, NDWI and more for each plot, cloud-masked, with rain on top.</p></div>
<div class="pil"><div class="ic" style="background:#0A2342">🧪</div><h3>Ground truth</h3><p>Tube vs satellite confusion matrix sets the uncertainty deduction.</p></div>
<div class="pil"><div class="ic" style="background:#7C3AED">📍</div><h3>Satellite path</h3><p>Coming Sentinel-1 passes over every plot from the ESA acquisition plan.</p></div>
<div class="pil"><div class="ic" style="background:#B7791F">🌾</div><h3>Paddy identification</h3><p>Pixel test for flood, growth and harvest over 2–5 Kharif / Rabi years gives an eligibility verdict.</p></div></div>
<div class="cta" onclick="openPanel()"><h3>⬅ Ready when you are</h3><p>Open the side panel, sign in, upload your plots, set the parameters and press ▶ Run analysis, or ▶ Run paddy check for the baseline. Clients: use ⚡ Quick Demo Sign-In with your access code to open saved analyses.</p><button onclick="openPanel();event.stopPropagation()">Open side panel</button></div></div>
<script>
function openPanel(){try{const d=window.parent.document;const b=d.querySelector('[data-testid="stExpandSidebarButton"]')||d.querySelector('[data-testid="stSidebarCollapsedControl"] button')||d.querySelector('[data-testid="collapsedControl"] button');if(b)b.click();}catch(e){}}
function hook(){try{const c=window.parent.document.querySelector('.chip.login');if(c&&!c.dataset.h){c.dataset.h=1;c.onclick=openPanel;}}catch(e){}}
hook();setInterval(hook,800);
setTimeout(()=>{try{const d=window.parent.document,sb=d.querySelector('[data-testid="stSidebar"]');if(sb&&sb.getAttribute('aria-expanded')==='true'){const c=d.querySelector('[data-testid="stSidebarCollapseButton"] button');if(c)c.click();}}catch(e){}},350);
function fit(){try{window.frameElement.style.height=(document.querySelector('.w').getBoundingClientRect().height+6)+'px';}catch(e){}}
window.addEventListener('load',fit);window.addEventListener('resize',fit);fit();setTimeout(fit,300);setTimeout(fit,1200);try{new ResizeObserver(fit).observe(document.querySelector('.w'))}catch(e){}
</script>"""

# ============================================================ DATA SERVICE + LOGO
@st.cache_resource
def init_gee():
    try:
        info = None
        try:
            if "gee" in st.secrets: info = dict(st.secrets["gee"])
        except Exception: pass
        if info is None and os.getenv("EE_KEY_JSON"): info = json.loads(os.environ["EE_KEY_JSON"])
        if info is None: raise RuntimeError("EE_KEY_JSON secret is missing in the Space settings.")
        creds = ee.ServiceAccountCredentials(info["client_email"], key_data=json.dumps(info))
        try: ee.Initialize(creds, project=GEE_PROJECT, opt_url="https://earthengine-highvolume.googleapis.com")
        except Exception: ee.Initialize(creds, project=GEE_PROJECT)
        return True, ""
    except Exception as e: return False, str(e)

def hf_token():
    try: t = st.secrets.get("HF_TOKEN", None)
    except Exception: t = None
    return t or os.getenv("HF_TOKEN")

@st.cache_resource
def get_logo():
    try:
        from PIL import Image, ImageChops
        names = ("logo.png", "logo.jpg", "logo.jpeg")
        dirs = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
        p = next((os.path.join(d, n) for d in dirs for n in names if os.path.exists(os.path.join(d, n))), None)
        if p is None:
            from huggingface_hub import hf_hub_download
            for n in names[:2]:
                try: p = hf_hub_download(HF_REPO, n, repo_type="dataset", token=hf_token()); break
                except Exception: pass
        im = Image.open(p).convert("RGB")
        bb = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).convert("L").point(lambda v: 255 if v > 25 else 0).getbbox()
        im = im.crop(bb) if bb else im
        im.thumbnail((600, 200)); buf = io.BytesIO(); im.save(buf, "PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception: return None

@st.cache_resource
def job_store(): return {"jobs": {}, "cache": {}}
STORE = job_store()
gee_ok, gee_err = init_gee(); logo = get_logo()

def safe(e):
    m = str(e); print(m, flush=True)
    return "The service is temporarily unavailable. Please try again." if re.search(r"hugging|\bhf\b|earth ?engine|\bgee\b|googleapis|\bee\b|token|secret|huggingface", m, re.I) else m

# ---- in-memory caches shared by all sessions (thread-safe, size-capped)
_CL = threading.Lock()
def fig_cache(key, fn, cap=40):
    """Cache a built figure / map HTML so page switches and re-runs do not rebuild it."""
    with _CL:
        D = STORE.setdefault("figs", {})
        if key in D: return D[key]
    v = fn()
    with _CL:
        D = STORE.setdefault("figs", {}); D[key] = v
        while len(D) > cap: D.pop(next(iter(D)))
    return v

# ============================================================ DATA HELPERS
def _table_to_gdf(df):
    gcol = next((c for c in df.columns if c.strip().lower() in ("wkt_geom", "wkt", "geometry", "geom", "the_geom")), None)
    if gcol is None: raise ValueError("No WKT geometry column found (expected wkt_geom / wkt / geometry).")
    df = df.copy()
    return gpd.GeoDataFrame(df, geometry=shapely.force_2d(shapely.from_wkt(df.pop(gcol).astype(str).to_numpy())), crs=4326)

def load_vector(name, raw, pasted=""):
    if not name: return _table_to_gdf(pd.read_csv(io.StringIO(pasted.strip()), sep=None, engine="python", dtype=str))
    low = name.lower()
    if low.endswith((".csv", ".tsv", ".txt")): return _table_to_gdf(pd.read_csv(io.BytesIO(raw), sep=None, engine="python", dtype=str))
    if low.endswith((".xlsx", ".xls")): return _table_to_gdf(pd.read_excel(io.BytesIO(raw), dtype=str))
    try:
        import fiona
        fiona.drvsupport.supported_drivers["KML"] = "rw"; fiona.drvsupport.supported_drivers["LIBKML"] = "rw"
    except ImportError: pass
    path = os.path.join(tempfile.mkdtemp(), name); open(path, "wb").write(raw)
    gdf = (gpd.read_file("zip://" + path) if low.endswith(".zip") else gpd.read_file(path)).to_crs(4326)
    gdf["geometry"] = gpd.GeoSeries(shapely.force_2d(np.asarray(gdf.geometry.values)), index=gdf.index, crs=4326)
    return gdf

def parse_day(x):
    if x is None or (not isinstance(x, (pd.Timestamp, dt.date)) and (pd.isna(x) or not str(x).strip())): return pd.NaT
    if isinstance(x, (pd.Timestamp, dt.date)): return pd.Timestamp(x)
    t = str(x).strip()
    if len(t) >= 10 and t[:4].isdigit() and t[4] == "-": return pd.to_datetime(t[:10], errors="coerce")
    return pd.to_datetime(t, dayfirst=True, errors="coerce")

def pdate(s):
    if pd.api.types.is_datetime64_any_dtype(s): return s
    t = s.astype("string").str.strip(); out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    iso = t.str.match(r"^\d{4}-\d{2}-\d{2}").fillna(False).astype(bool)
    if iso.any(): out[iso] = pd.to_datetime(t[iso].str[:10], errors="coerce")
    rest = (~iso) & t.notna() & (t != "")
    if rest.any():
        try: out[rest] = pd.to_datetime(t[rest], dayfirst=True, errors="coerce", format="mixed")
        except (ValueError, TypeError): out[rest] = t[rest].apply(parse_day)
    return out

def auto_range(g, cols):
    try:
        pc = lambda h: next((c for c in cols if h in c.lower() and "iso" not in c.lower()), None)
        d = pd.concat([pdate(g[c]) for c in map(pc, ("sowing", "transplant", "pipe", "aeration_1", "aeration_2")) if c]).dropna()
        a = pd.concat([pdate(g[c]) for c in map(pc, ("sowing", "transplant")) if c]).dropna()
        d = d[d.dt.year >= 2017]; a = a[a.dt.year >= 2017]
        lo = d.min() - pd.Timedelta(days=10)
        hi = min(max(d.max(), a.max() + pd.Timedelta(days=120)) + pd.Timedelta(days=12), pd.Timestamp.today())
        if lo < hi: return lo.date(), hi.date()
    except Exception: pass
    return dt.date.today() - dt.timedelta(days=150), dt.date.today()

def _cached(key_parts, fn, on_progress=None):
    key = hashlib.md5(repr(key_parts).encode()).hexdigest()
    with _CL: hit = STORE["cache"].get(key)
    if hit and time.time() - hit[0] < 3600:
        if on_progress: on_progress(1.0)
        return hit[1]
    val = fn(); now = time.time()
    with _CL:
        STORE["cache"][key] = (now, val)
        if len(STORE["cache"]) > 400:                                   # drop expired entries so memory does not grow
            for k_ in [k_ for k_, v_ in STORE["cache"].items() if now - v_[0] > 3600]: STORE["cache"].pop(k_, None)
    return val

def _info2(meta_obj, fc_obj):
    """Scene list and per-plot stats fetched in parallel (two plain getInfo calls, no nested objects)."""
    with _TPE(max_workers=1) as ex:
        mf = ex.submit(lambda: with_retry(meta_obj.getInfo))
        try: fcj = with_retry(fc_obj.getInfo)
        except Exception:
            m_ = None
            try: m_ = mf.result()
            except Exception: pass
            if m_ is not None and not m_["idx"]: return m_, {"features": []}
            raise
        return mf.result(), fcj

def _morton(ix, iy):
    """Z-order index: plots close in space get close indices, so every chunk covers a compact area."""
    z = 0
    for b in range(20): z |= (((ix >> b) & 1) << (2 * b)) | (((iy >> b) & 1) << (2 * b + 1))
    return z

def _day_avg(df):
    if df.empty: return df
    df = df.copy(); df["date"] = pd.to_datetime(df["t"], unit="ms").dt.normalize()
    return df.groupby(["pid", "date"], as_index=False)[["VV", "VH"]].mean().sort_values(["pid", "date"])

def fetch_s1(feats_json, start, end, orbit, on_progress=None, on_part=None):
    """Per-plot cache: changing 'plots to audit' or adding plots only fetches the plots that are new.
    on_part([(pid, day-averaged frame), ...]) is called as soon as a group of plots is complete (cache hits first, then each finished chunk),
    so the audit can run while Earth Engine is still delivering the rest. Returns the total number of observations."""
    feats = json.loads(feats_json); now = time.time()
    with _CL: C = STORE.setdefault("s1pp", {})
    kf = lambda f: hashlib.md5(json.dumps([f["geom"], start, end, orbit], sort_keys=True).encode()).hexdigest()
    keys = [kf(f) for f in feats]
    empty = pd.DataFrame(columns=["pid", "date", "VV", "VH"]); total = [0]
    def deliver(pairs):
        total[0] += sum(len(d) for _, d in pairs)
        if on_part and pairs: on_part(pairs)
    with _CL: got = [C.get(k) for k in keys]
    miss = [(f, k) for f, k, g_ in zip(feats, keys, got) if g_ is None or now - g_[0] > 3600]
    hits = []
    for f, g_ in zip(feats, got):
        if g_ is not None and now - g_[0] <= 3600:
            d = g_[1]; hits.append((f["pid"], d if (len(d) == 0 or d["pid"].iat[0] == f["pid"]) else d.assign(pid=f["pid"])))
    if hits: deliver(hits)
    if miss:
        kmap = {f["pid"]: k for f, k in miss}
        def on_chunk(df, chunk):
            grp = {k_: v for k_, v in df.groupby("pid")} if not df.empty else {}
            t_ = time.time(); pairs = []
            with _CL:
                for f in chunk:
                    d = grp.get(f["pid"], empty); C[kmap[f["pid"]]] = (t_, d); pairs.append((f["pid"], d))
                if len(C) > 30000:
                    for k_ in [k_ for k_, v_ in C.items() if t_ - v_[0] > 3600]: C.pop(k_, None)
            deliver(pairs)
        _fetch_s1_raw(json.dumps([f for f, _ in miss]), start, end, orbit, on_progress, on_chunk)
    elif on_progress: on_progress(1.0)
    return total[0]

def fetch_chirps_all(pts_json, start, end, on_progress=None):
    return _cached(("rain", pts_json, start, end), lambda: _fetch_chirps_raw(pts_json, start, end, on_progress), on_progress)

def _fetch_s1_raw(feats_json, start, end, orbit, on_progress=None, on_chunk=None):
    from shapely.geometry import shape
    feats = json.loads(feats_json); tmp = []
    for f in feats:                                                      # bounds computed once per plot; invalid geometries dropped
        try:
            b = shape(f["geom"]).bounds
            if not np.isfinite(b).all(): continue
        except Exception: continue
        tmp.append((f, b, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
    if not tmp: return
    ix = np.floor(np.array([t[2] for t in tmp]) / 0.1).astype(np.int64); iy = np.floor(np.array([t[3] for t in tmp]) / 0.1).astype(np.int64)
    ix -= ix.min(); iy -= iy.min()
    order = sorted(range(len(tmp)), key=lambda i: (_morton(int(ix[i]), int(iy[i])), tmp[i][3], tmp[i][2]))
    items = [(tmp[i][0], tmp[i][1]) for i in order]
    days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    size = int(max(20, min(200, 60000 // (2 * (days // (6 if orbit == "BOTH" else 12) + 1)))))
    cols0 = ["pid", "VV", "VH", "t"]
    def run(chunk, depth=0):
        try:
            bs = [b for _, b in chunk]
            region = ee.Geometry.Rectangle([min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)])
            fc = ee.FeatureCollection([ee.Feature(ee.Geometry(f["geom"]), {"pid": f["pid"]}) for f, _ in chunk])
            lin = s1_col(region, start, end, orbit).map(lambda im: ee.Image(10).pow(im.divide(10)).copyProperties(im, im.propertyNames()))
            tm = lin.mean(); box = tm.focal_mean(3, "square", "pixels")
            flt = lin.map(lambda im: ee.Image(10).multiply(im.multiply(box.divide(tm)).log10()).copyProperties(im, ["system:time_start", "system:index"])).sort("system:time_start")
            stats = flt.toBands().reduceRegions(fc, ee.Reducer.mean(), 10, tileScale=4).select([".*"], None, False)      # no geometry returned
            meta_, fcj_ = _info2(ee.Dictionary({"idx": flt.aggregate_array("system:index"), "t": flt.aggregate_array("system:time_start")}), stats)
            if not meta_["idx"]: return pd.DataFrame(columns=cols0)
            vk, hk, tt = [f"{i}_VV" for i in meta_["idx"]], [f"{i}_VH" for i in meta_["idx"]], np.asarray(meta_["t"], float)
            P_, V_, H_, T_ = [], [], [], []
            for ft in fcj_["features"]:                                  # vectorised per plot: arrays, not one dict per observation
                pr = ft["properties"]
                vv, vh = np.array([pr.get(k) for k in vk], float), np.array([pr.get(k) for k in hk], float)
                m = ~(np.isnan(vv) | np.isnan(vh)); n_ = int(m.sum())
                if n_: P_.append(np.full(n_, pr["pid"], dtype=object)); V_.append(vv[m]); H_.append(vh[m]); T_.append(tt[m])
            if not P_: return pd.DataFrame(columns=cols0)
            return pd.DataFrame({"pid": np.concatenate(P_), "VV": np.concatenate(V_), "VH": np.concatenate(H_), "t": np.concatenate(T_)})
        except Exception as e:
            print(f"S1 chunk of {len(chunk)} failed at depth {depth}: {e}", flush=True)
            if len(chunk) > 5 and depth < 2:
                h = len(chunk) // 2; return pd.concat([run(chunk[:h], depth + 1), run(chunk[h:], depth + 1)], ignore_index=True)
            raise
    chunks = [items[i:i + size] for i in range(0, len(items), size)]
    with _Pool(max_workers=min(24, len(chunks))) as ex:
        futs = {ex.submit(run, c): c for c in chunks}
        for k_, fut in enumerate(as_completed(futs), 1):
            d = _day_avg(fut.result())
            if on_chunk: on_chunk(d, [f for f, _ in futs[fut]])
            if on_progress: on_progress(k_ / len(chunks))

def _fetch_chirps_raw(pts_json, start, end, on_progress=None):
    pts = json.loads(pts_json); step = 0.05
    cell_of = {p: f"{int(np.floor(x / step))}_{int(np.floor(y / step))}" for p, x, y in pts}
    cells = sorted(set(cell_of.values()))
    ndays = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    per = int(max(20, min(300, 60000 // ndays)))
    col = ee.ImageCollection("UCSB-CHC/CHIRPS/V3/DAILY_SAT").filterDate(start, end).select("precipitation").sort("system:time_start")
    def run(chunk):
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([(int(c.split("_")[0]) + .5) * step, (int(c.split("_")[1]) + .5) * step]), {"cell": c}) for c in chunk])
        st_ = col.toBands().reduceRegions(fc, ee.Reducer.mean(), 5566).select([".*"], None, False)                     # one stacked reduce instead of one per day
        meta_, fcj_ = _info2(ee.Dictionary({"idx": col.aggregate_array("system:index"), "t": col.aggregate_array("system:time_start")}), st_); r = {"idx": meta_["idx"], "t": meta_["t"], "fc": fcj_}
        return [{"cell": ft["properties"]["cell"], "rain": ft["properties"][f"{i}_precipitation"], "t": t}
                for ft in r["fc"]["features"] for i, t in zip(r["idx"], r["t"]) if ft["properties"].get(f"{i}_precipitation") is not None]
    out, chunks = [], [cells[i:i + per] for i in range(0, len(cells), per)]
    with _Pool(max_workers=min(8, len(chunks))) as ex:
        for k_, fut in enumerate(as_completed([ex.submit(run, c) for c in chunks]), 1):
            out += fut.result()
            if on_progress: on_progress(k_ / len(chunks))
    df = pd.DataFrame(out)
    if df.empty: return {}, cell_of
    df["date"] = pd.to_datetime(df["t"], unit="ms").dt.normalize()
    return {c: d[["date", "rain"]].sort_values("date") for c, d in df.groupby("cell")}, cell_of

@st.cache_data(show_spinner=False, ttl=3600)
def fetch_s2(geom_json, start, end, cloud):
    geom = ee.Geometry(json.loads(geom_json))
    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(geom).filterDate(start, end).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud)))
    def proc(im):
        scl = im.select("SCL"); ok = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
        r = im.select(["B2", "B3", "B4", "B8", "B11"]).divide(10000).updateMask(ok)
        nir, red, blue = r.select("B8"), r.select("B4"), r.select("B2")
        idx = ee.Image.cat([r.normalizedDifference(["B8", "B4"]).rename("NDVI"), r.normalizedDifference(["B8", "B11"]).rename("NDMI"),
            r.normalizedDifference(["B3", "B8"]).rename("NDWI"), r.normalizedDifference(["B3", "B11"]).rename("MNDWI"),
            nir.subtract(red).multiply(2.5).divide(nir.add(red.multiply(6)).subtract(blue.multiply(7.5)).add(1)).rename("EVI"),
            nir.subtract(red).multiply(1.5).divide(nir.add(red).add(0.5)).rename("SAVI")])
        stt = idx.reduceRegion(ee.Reducer.mean(), geom, 10, maxPixels=1e9, bestEffort=True)
        clear = ok.rename("clear").reduceRegion(ee.Reducer.mean(), geom, 10, maxPixels=1e9, bestEffort=True).get("clear")
        return ee.Feature(None, stt.set("t", im.get("system:time_start")).set("clear", clear).set("cloud", im.get("CLOUDY_PIXEL_PERCENTAGE")))
    df = pd.DataFrame([f["properties"] for f in col.map(proc).filter(ee.Filter.notNull(["NDVI"])).getInfo()["features"]])
    if df.empty: return df
    df["date"] = pd.to_datetime(df["t"], unit="ms").dt.normalize()
    return df.drop(columns="t").groupby("date", as_index=False).mean().sort_values("date")

def build_units(g, utm, mode, id_col, incl_micro, buf, fm_col):
    from shapely.ops import unary_union
    g = g.copy().reset_index(drop=True); pj = g.to_crs(utm)
    g["core_m2"] = pj.geometry.buffer(-buf).area; g["area_ha"] = pj.area / 1e4
    g["members"] = g.pid; g["n_members"] = 1; g["date_spread"] = np.nan
    if mode == "Off": return g, pd.DataFrame()
    n = len(g); parent = list(range(n))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    if mode == "By column" and id_col:
        key = g[id_col].astype(str).str.strip(); ok = g[id_col].notna() & (key != "") & (key.str.lower() != "nan")
        for _, idxs in g[ok].groupby(key[ok]).groups.items():
            idxs = list(idxs)
            for j in idxs[1:]: parent[find(j)] = find(idxs[0])
    else:
        cm, ah = g.core_m2.to_numpy(), g.area_ha.to_numpy()
        cand = set(np.flatnonzero((cm <= 0) | ((ah < 0.5) if incl_micro else False)).tolist())
        ci = np.array(sorted(cand), dtype=int)
        if len(ci):
            bg = pj.geometry.buffer(1)
            a_, b_ = bg.sindex.query(bg.iloc[ci], predicate="intersects")             # one bulk spatial query instead of one per plot
            for x, y in zip(ci[a_], b_):
                if int(y) in cand and int(x) != int(y): parent[find(int(x))] = find(int(y))
    groups = {}
    for i in range(n): groups.setdefault(find(i), []).append(i)
    out, info, cnt, single, core_arr = [], [], 0, [], g.core_m2.to_numpy()
    for idxs in groups.values():
        if len(idxs) < 2 or (mode != "By column" and not (core_arr[idxs] <= 0).any()): single.extend(idxs); continue
        sub_ = g.loc[idxs]; cnt += 1
        geom = unary_union(list(pj.geometry.loc[idxs].buffer(1))).buffer(-1); rec = sub_.iloc[0].to_dict()
        rec.update(pid=f"CL{cnt:02d}", geometry=gpd.GeoSeries([geom], crs=utm).to_crs(4326).iloc[0], members=", ".join(sub_.pid),
                   n_members=len(sub_), core_m2=geom.buffer(-buf).area, area_ha=geom.area / 1e4)
        spread = []
        for k_ in ["trans", "sow", "pipe_dt", "ae1", "ae2"]:
            v = sub_[k_].dropna(); rec[k_] = v.median() if len(v) else pd.NaT
            if len(v) > 1: spread.append((v.max() - v.min()).days)
        rec["date_spread"] = max(spread) if spread else 0
        if fm_col: rec[fm_col] = f"{len(sub_)} plots (cluster)"
        out.append(rec)
        info.append(dict(Cluster=rec["pid"], Members=rec["members"], Plots=len(sub_), Core_ha=round(rec["core_m2"] / 1e4, 4), Max_date_spread_days=rec["date_spread"]))
    keep = g.loc[sorted(single)]
    if out: keep = pd.concat([keep, gpd.GeoDataFrame(out, geometry="geometry", crs=4326)], ignore_index=True)
    return gpd.GeoDataFrame(keep, geometry="geometry", crs=4326).reset_index(drop=True), pd.DataFrame(info)

# ============================================================ AUDIT ENGINE
def audit_plot(ts, p, P, rain=None):
    """Same rules as before, computed on numpy arrays (about 10-20x less pandas overhead per plot; this is what made the tail after the download slow)."""
    R = dict(status="NO_DATA", ts=ts.iloc[0:0], wet={}, aer={}, wet_date={}, ls=pd.NaT, le=pd.NaT, ev=[], extra=[], lock_hits=0, n_obs=0, aer_hits=0,
             daily=pd.DataFrame(columns=["date", "dry", "credited"]), runs=[], dry_days=0, dry_events=0)
    if pd.isna(p.anchor) or ts.empty: return R
    T = pd.Timestamp; NAT = np.datetime64("NaT", "ns")
    n64 = lambda t: NAT if pd.isna(t) else np.datetime64(T(t).value, "ns")
    dday = lambda k: np.timedelta64(int(k), "D")
    dates0 = ts["date"].to_numpy("datetime64[ns]")
    if len(dates0) > 1 and (dates0[1:] < dates0[:-1]).any(): ts = ts.sort_values("date", kind="stable"); dates0 = ts["date"].to_numpy("datetime64[ns]")
    anc = n64(p.anchor)
    last_ev = max([d for d in [p.ae1, p.ae2] if pd.notna(d)] + [p.anchor + pd.Timedelta(days=P["cycle"])])
    keep = (dates0 >= anc - dday(5)) & (dates0 <= n64(last_ev) + dday(P["tol"]))
    if not keep.any(): return R
    dates = dates0[keep]; vv = ts["VV"].to_numpy(float)[keep]; vh = ts["VH"].to_numpy(float)[keep]
    bands = {"VV": vv, "VH": vh, "VV+VH": 10 * np.log10(10 ** (vv / 10) + 10 ** (vh / 10))}
    wm = (dates >= anc + dday(P["w0"])) & (dates <= anc + dday(P["w1"]))
    if not wm.any(): wm = np.ones(len(dates), bool)
    dw = dates[wm]
    for b, arr in bands.items():
        a = arr[wm]; i = int(a.argmin()); R["wet"][b] = a[i]; R["wet_date"][b] = T(dw[i]); R["aer"][b] = a[i] + P["delta"]
    det = P["det"]
    if P["lock"]:
        hd = p.anchor + pd.Timedelta(days=P["heading"]); R["ls"], R["le"] = hd - pd.Timedelta(days=10), hd + pd.Timedelta(days=10)
    ls64, le64 = n64(R["ls"]), n64(R["le"])
    inlock = (dates >= ls64) & (dates <= le64); dv = bands[det]; aerated = dv >= R["aer"][det]; audited = np.where(inlock, R["wet"][det] - 1, dv)
    cols = {"date": dates, "VV": vv, "VH": vh, "VV+VH": bands["VV+VH"], "inlock": inlock, "aerated": aerated, "audited": audited}
    if "pid" in ts.columns: cols = dict(pid=ts["pid"].to_numpy()[keep], **cols)
    dry_obs = aerated & ~inlock
    R.update(ts=pd.DataFrame(cols), n_obs=len(dates), lock_hits=int((aerated & inlock).sum()), aer_hits=int(dry_obs.sum()))
    # ---- daily dry-day engine (same rules: wet->dry from midpoint, dry->dry unless rain >= threshold, credit only runs >= 3 days)
    dobs = dates.astype("datetime64[D]"); d0 = dobs[0]; nd = int((dobs[-1] - d0).astype("int64")) + 1
    off = (dobs - d0).astype("int64"); days = dates[0] + np.arange(nd).astype("timedelta64[D]")
    dry = np.zeros(nd, bool); dry[off] = dry_obs
    rr = np.full(nd, np.nan)
    if rain is not None and len(rain):
        rd = rain.date.values.astype("datetime64[D]"); kk = (rd >= d0) & (rd <= dobs[-1])
        rr[(rd[kk] - d0).astype("int64")] = rain.rain.to_numpy(float)[kk]
    for i in range(len(dates) - 1):
        a_, b_ = int(off[i]), int(off[i + 1])
        if b_ - a_ < 2: continue
        if dry_obs[i] and dry_obs[i + 1]:
            seg = rr[a_ + 1:b_]; dry[a_ + 1:b_] = not (np.isfinite(seg).any() and np.nanmax(seg) >= P["rain"])
        elif dry_obs[i + 1]:
            ix = np.arange(a_ + 1, b_); dry[ix[ix >= a_ + (b_ - a_) / 2]] = True
    if P["lock"]: dry[(days >= ls64) & (days <= le64)] = False
    e_ = np.diff(np.r_[0, dry.astype(np.int8), 0]); s_, f_ = np.flatnonzero(e_ == 1), np.flatnonzero(e_ == -1) - 1
    kp = (f_ - s_ + 1) >= 3; s_, f_ = s_[kp], f_[kp]; cred = np.zeros(nd, bool)
    runs = [(T(days[a]), T(days[b]), int(b - a + 1)) for a, b in zip(s_, f_)]
    for a, b in zip(s_, f_): cred[a:b + 1] = True
    R.update(daily=pd.DataFrame({"date": days, "dry": dry, "credited": cred}), runs=runs, dry_days=int(cred.sum()), dry_events=len(runs))
    tol = dday(P["tol"]); matched = set()
    for name, d in [("Aeration 1", p.ae1), ("Aeration 2", p.ae2)]:
        if pd.isna(d): continue
        d64 = n64(d); win = (dates >= d64 - tol) & (dates <= d64 + tol)
        if not win.any(): R["ev"].append(dict(name=name, date=d, verdict="NO_PASS", obs=None, val=None, hit=False)); continue
        hm = win & dry_obs; has_hit = bool(hm.any())
        credited = bool(((days >= d64 - tol) & (days <= d64 + tol) & cred).any())
        pool = np.flatnonzero(hm if has_hit else win); j = int(pool[int(np.abs(dates[pool] - d64).argmin())])
        verdict = "CONFIRMED" if credited else ("DRY_NOT_CREDITED" if has_hit else "NOT_CONFIRMED")
        R["ev"].append(dict(name=name, date=d, verdict=verdict, obs=T(dates[j]), val=dv[j], hit=has_hit))
        if verdict == "CONFIRMED" and has_hit: matched.add(T(dates[j]))
    R["extra"] = [t for t in map(T, dates[dry_obs]) if t not in matched and all(abs((t - e["date"]).days) > P["tol"] for e in R["ev"])]
    verd = [e["verdict"] for e in R["ev"]]
    if R["lock_hits"] > 0: R["status"] = "LOCK_VIOLATION"
    elif verd and all(v == "CONFIRMED" for v in verd): R["status"] = "VALID"
    elif "CONFIRMED" in verd: R["status"] = "PARTIAL"
    elif verd: R["status"] = "NOT_CONFIRMED"
    else: R["status"] = "VALID" if R["dry_events"] > 0 else "NO_AERATION"
    return R

def make_exports(gdf, rep):
    g = gpd.GeoDataFrame(gdf[["pid", "geometry"]].merge(rep, left_on="pid", right_on="Plot_ID").drop(columns="pid"), geometry="geometry", crs=4326)
    for c in g.columns:
        if c != "geometry" and pd.api.types.is_datetime64_any_dtype(g[c]): g[c] = g[c].dt.strftime("%Y-%m-%d")
    out = {"csv": rep.to_csv(index=False).encode(), "geojson": g.to_json().encode(), "kml": None, "shp": None}; d = tempfile.mkdtemp()
    try: g.to_file(os.path.join(d, "awd.kml"), driver="KML"); out["kml"] = open(os.path.join(d, "awd.kml"), "rb").read()
    except Exception: pass
    try:
        os.makedirs(os.path.join(d, "shp")); g.to_file(os.path.join(d, "shp", "awd_audit.shp"))
        out["shp"] = open(shutil.make_archive(os.path.join(d, "awd_shp"), "zip", os.path.join(d, "shp")), "rb").read()
    except Exception: pass
    return out

def gj_bytes(g):
    g = g.copy()
    for c in g.columns:
        if c != "geometry" and not (pd.api.types.is_numeric_dtype(g[c]) or pd.api.types.is_bool_dtype(g[c])): g[c] = g[c].astype(str)
    return g.to_json().encode()

def ring_json(geom):
    try:
        if geom is None or geom.is_empty: return "[]"
        if hasattr(geom, "geoms"): geom = max(geom.geoms, key=lambda x: x.area)
        return json.dumps([{"lat": round(y, 7), "lng": round(x, 7)} for x, y, *_ in geom.exterior.coords])
    except Exception: return "[]"

def ranges_table(g):
    d = pd.DataFrame(g.drop(columns="geometry")).copy()
    utm = g.estimate_utm_crs(); pj = g.to_crs(utm)
    d["Area_ha_GIS"] = (pj.area / 1e4).round(4).to_numpy()
    d["Area_acre_GIS"] = (pj.area / 4046.8564224).round(4).to_numpy()
    d["Ranges"] = [ring_json(x) for x in g.geometry]
    cen = gpd.GeoSeries(pj.centroid, crs=utm).to_crs(4326)
    d["Lat"], d["Long"] = cen.y.round(7).to_numpy(), cen.x.round(7).to_numpy()
    return d

def run_pipeline(gdf, Q, prog):
    from shapely import set_precision
    prog(0.02, "Reading dates")
    gdf = gdf.copy(); gdf["pid"] = gdf[Q["c_id"]].astype(str); gdf["trans"] = pdate(gdf[Q["c_tr"]])
    for k, c in [("sow", Q["c_sw"]), ("pipe_dt", Q["c_pp"]), ("ae1", Q["c_a1"]), ("ae2", Q["c_a2"])]: gdf[k] = pdate(gdf[c]) if c else pd.NaT
    utm = gdf.estimate_utm_crs(); gdf_plots = gdf.copy()
    prog(0.05, "Grouping small plots")
    gdf, cl_info = build_units(gdf, utm, Q["cl_mode"], Q["cl_col"], Q["cl_micro"], Q["buffer_m"], Q["c_fm"])
    gdf["gate"] = np.where(gdf.core_m2 > 0, "PASSED", "REJECTED")
    a1, a2 = ("sow", "trans") if Q["anchor_mode"] == "Sowing" else ("trans", "sow")
    gdf["anchor"] = gdf[a1].fillna(gdf[a2]); bnd = gdf.geometry.bounds
    gdf["lon_c"], gdf["lat_c"] = (bnd.minx + bnd.maxx) / 2, (bnd.miny + bnd.maxy) / 2
    out = dict(gdf=gdf, gdf_plots=gdf_plots, cl_info=cl_info, utm=utm, rain_cells={}, cell_of={})
    alld = pd.concat([gdf[k] for k in ["sow", "trans", "pipe_dt", "ae1", "ae2"]]).dropna()
    if alld.empty: out["err"] = "No valid dates found in the mapped date columns."; return out
    tol, cycle = Q["tol"], Q["cycle"]
    w_start = (alld.min() - pd.Timedelta(days=10)).date()
    w_end = (max(gdf.anchor.max() + pd.Timedelta(days=cycle), alld.max()) + pd.Timedelta(days=tol + 6)).date()
    if Q["dr"]: w_start, w_end = Q["dr"]
    w_end = min(w_end, dt.date.today())
    if w_start >= w_end: out["err"] = f"Date range {w_start} → {w_end} is empty (end is capped at today)."; return out
    vg = gdf[gdf.gate == "PASSED"]; core = vg.geometry.to_crs(utm).buffer(-Q["buffer_m"]).simplify(0.3).to_crs(4326)     # 0.3 m simplify: far below the 10 m pixel
    def _prep(g_):
        if g_ is None or g_.is_empty: return None
        r = set_precision(g_, 1e-6); r = r if (not r.is_empty and r.area > 0) else g_
        return None if (r.is_empty or r.area <= 0) else r
    prepped = [(p, _prep(g_)) for p, g_ in zip(vg.pid, core)]
    out["skipped_empty"] = [p for p, g_ in prepped if g_ is None]
    feats = [{"pid": p, "geom": mapping(g_)} for p, g_ in prepped if g_ is not None]
    out.update(w_start=w_start, w_end=w_end, n_gate=len(vg), custom_dr=bool(Q["dr"]))
    # ---- audit set-up: light row objects, shared by the audit workers
    P = dict(w0=Q["w0"], w1=Q["w1"], delta=Q["delta"], heading=Q["heading"], cycle=cycle, det=Q["det"], tol=tol, lock=Q["lock_on"], rain=Q["rain_thr"])
    det, c_fm = Q["det"], Q["c_fm"]
    recs = [_Row(r_) for r_ in gdf.drop(columns="geometry").to_dict("records")]
    idx_of = {}
    for i_, r_ in enumerate(recs): idx_of.setdefault(r_["pid"], []).append(i_)
    empty = pd.DataFrame(columns=["pid", "date", "VV", "VH"])
    # CHIRPS runs in parallel with Sentinel-1
    rain_ex = _TPE(max_workers=1)
    rain_f = rain_ex.submit(fetch_chirps_all, json.dumps(list(zip(gdf["pid"], gdf["lon_c"], gdf["lat_c"]))), str(w_start), str(w_end + dt.timedelta(days=1)))
    rl, rstate = threading.Lock(), {}
    def get_rain():
        with rl:
            if "v" not in rstate:
                try: rstate["v"] = rain_f.result()
                except Exception as e: rstate["v"] = ({}, {}); rstate["err"] = str(e)
            return rstate["v"]
    def audit_batch(items):
        rc, co = get_rain(); outl = []
        for pid, ts_ in items:
            for i_ in idx_of.get(pid, ()):
                p = recs[i_]
                R = audit_plot(ts_, p, P, rc.get(co.get(p.pid)))
                if p.gate == "REJECTED": R["status"] = "REJECTED_SMALL"
                ha = p.core_m2 / 1e4; base = Q["ef"] * cycle * ha; av = base * (1 - Q["sf"]) if R["status"] == "VALID" else 0.0
                ev = {e["name"]: e["verdict"] for e in R["ev"]}
                outl.append((i_, R, {"Plot_ID": p.pid, "Farmer": p[c_fm] if c_fm else "", "Transplant": p.trans, "Core_ha": round(ha, 4), "Gate": p.gate,
                     f"dB_wet_{det}": R["wet"].get(det), f"dB_aer_{det}": R["aer"].get(det), "AE1_farmer": p.ae1, "AE1_check": ev.get("Aeration 1", "—"),
                     "AE2_farmer": p.ae2, "AE2_check": ev.get("Aeration 2", "—"), "Lock_Violations": R["lock_hits"], "S1_obs": R["n_obs"],
                     "Dry_days_credited": R["dry_days"], "Dry_events": R["dry_events"], "Members": int(p.n_members), "Status": R["status"],
                     "Baseline_kgCH4": base, "Avoided_kgCH4": av, "Avoided_tCO2e": av * Q["gwp"] / 1000, "Net_tCO2e": av * Q["gwp"] / 1000 * (1 - Q["unc"] / 100)}))
        return outl
    aex, afuts, pend, delivered, BATCH = _TPE(max_workers=4), [], [], set(), 64
    def on_part(pairs):                                                  # called while Earth Engine is still fetching: audit starts immediately
        delivered.update(p_ for p_, _ in pairs); pend.extend(pairs)
        while len(pend) >= BATCH: afuts.append(aex.submit(audit_batch, pend[:BATCH])); del pend[:BATCH]
    prog(0.10, "Sentinel-1 + rain + auditing")
    results = {}
    try:
        n_s1 = fetch_s1(json.dumps(feats), str(w_start), str(w_end + dt.timedelta(days=1)), Q["orbit"], on_progress=lambda f: prog(0.10 + 0.80 * f, "Sentinel-1 + rain + auditing"), on_part=on_part)
        if not n_s1: out["s1_empty"] = True; return out
        if pend: afuts.append(aex.submit(audit_batch, list(pend))); pend.clear()
        rest = [(p_, empty) for p_ in idx_of if p_ not in delivered]     # rejected / empty-geometry plots: audited with no data
        for i in range(0, len(rest), BATCH): afuts.append(aex.submit(audit_batch, rest[i:i + BATCH]))
        prog(0.91, "Auditing plots")
        for k_, fut in enumerate(as_completed(afuts), 1):
            for i_, R, row in fut.result(): results[i_] = (R, row)
            prog(0.91 + 0.08 * k_ / max(len(afuts), 1), "Auditing plots")
        out["rain_cells"], out["cell_of"] = get_rain()
        if "err" in rstate: out["rain_err"] = rstate["err"]
    finally:
        aex.shutdown(wait=False, cancel_futures=True); rain_ex.shutdown(wait=False)
    res, rows = {}, []
    for i_ in range(len(recs)):
        R, row = results[i_]; res[recs[i_]["pid"]] = R; rows.append(row)
    rep = pd.DataFrame(rows); out.update(res=res, rep=rep)
    prog(1.0, "Done")                                                    # exports are built on demand (Export tab), not here
    return out

# ============================================================ BACKGROUND JOB
def start_job(gdf_head, Q):
    jid = uuid.uuid4().hex[:8]; job = dict(id=jid, status="running", frac=0.0, text="Starting", t0=time.time(), err=None, result=None); now = time.time()
    for k in list(STORE["jobs"]):
        j = STORE["jobs"][k]
        if j["status"] != "running" and now - j["t0"] > 1800: STORE["jobs"].pop(k, None)
    STORE["jobs"][jid] = job
    def prog(f, text=""):
        if job.get("cancel"): raise RuntimeError("cancelled")
        job["frac"] = max(0.0, min(1.0, f)); job["text"] = text
    def work():
        try:
            res = run_pipeline(gdf_head, Q, prog)
            res["Q"] = Q; res["uid"] = jid; res["created"] = pd.Timestamp.now(tz="UTC").isoformat()
            if not job.get("cancel"): job["result"] = res; job["status"] = "done"
        except Exception as e:
            if not job.get("cancel"): job["err"] = f"{type(e).__name__}: {e}"; job["status"] = "error"
    threading.Thread(target=work, daemon=True, name=f"dmrv-{jid}").start()
    return jid

@st.fragment(run_every=2)
def job_bar(jid):
    j = STORE["jobs"].get(jid)
    if not j: return
    if j["status"] != "running": st.rerun(); return
    pct = int(j["frac"] * 100)
    st.markdown(f'<div class="vbar"><div class="vfill" style="height:{pct}%"></div></div><div class="vlbl">{j["text"]} · {pct}%</div>', unsafe_allow_html=True)
    with st.container(key=f"jobcancel_{jid}"):
        if st.button("✕ Cancel", key=f"jc_{jid}", help="Stop this run"):
            j["cancel"] = True; j["status"] = "cancelled"; st.rerun()

# ============================================================ SAVED ANALYSES
def _hf_api():
    from huggingface_hub import HfApi
    return HfApi(token=hf_token())

def _sign(blob): return hmac.new((MAIN_ACCOUNT[1] + "|dmrv-analysis").encode(), blob, hashlib.sha256).hexdigest()

def make_thumb(items, colour_of):
    from PIL import Image, ImageDraw
    W, H, pad = 360, 220, 14
    im = Image.new("RGB", (W, H), (10, 35, 66)); dr = ImageDraw.Draw(im)
    rgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
    geoms = [(pid, g) for pid, g in items if g is not None and not g.is_empty][:3000]
    if geoms:
        bs = np.array([g.bounds for _, g in geoms]); minx, miny, maxx, maxy = bs[:, 0].min(), bs[:, 1].min(), bs[:, 2].max(), bs[:, 3].max()
        k = math.cos(math.radians((miny + maxy) / 2)); wx, wy = max((maxx - minx) * k, 1e-9), max(maxy - miny, 1e-9)
        s = min((W - 2 * pad) / wx, (H - 2 * pad) / wy); ox, oy = (W - wx * s) / 2, (H - wy * s) / 2
        pt = lambda x, y: (ox + (x - minx) * k * s, H - (oy + (y - miny) * s))
        for pid, geom in geoms:
            for pg in (geom.geoms if hasattr(geom, "geoms") else [geom]):
                if pg.geom_type != "Polygon" or pg.is_empty: continue
                dr.polygon([pt(x, y) for x, y, *_ in pg.exterior.coords], fill=rgb(colour_of(pid)), outline=(255, 255, 255))
    buf = io.BytesIO(); im.save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()

def save_analysis(pipe, B, name, project):
    from huggingface_hub import CommitOperationAdd
    if not hf_token(): raise RuntimeError("Saving is not set up on this server.")
    has = bool(pipe) and "rep" in pipe; has_p = bool(B)
    if not (has or has_p): raise RuntimeError("Nothing to save yet.")
    aid = dt.datetime.utcnow().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    bundle = {k: v for k, v in (pipe if has else {}).items() if k not in ("sp", "exp")}      # exports are rebuilt on demand: smaller, faster saves
    if has_p: bundle["paddy"] = B
    blob = gzip.compress(pickle.dumps(bundle, protocol=4), compresslevel=3)
    meta = dict(id=aid, name=name, project=project, created=pd.Timestamp.now(tz="UTC").isoformat(), size_kb=round(len(blob) / 1024), sig=_sign(blob), has_awd=has, has_paddy=has_p)
    if has:
        rep, Qs = pipe["rep"], pipe["Q"]; stat = dict(zip(rep.Plot_ID, rep.Status))
        cm = {"VALID": "#22C55E", "LOCK_VIOLATION": "#EF4444", "REJECTED_SMALL": "#EF4444", "PARTIAL": "#F59E0B", "NOT_CONFIRMED": "#F59E0B", "NO_AERATION": "#F59E0B"}
        items, colour_of = list(zip(pipe["gdf"].pid, pipe["gdf"].geometry)), (lambda pid: cm.get(stat.get(pid), "#94A3B8"))
        meta.update(range_from=str(pipe["w_start"]), range_to=str(pipe["w_end"]), n_plots=int(len(pipe["gdf_plots"])), n_units=int(len(rep)), n_valid=int((rep.Status == "VALID").sum()),
                    net_tco2e=round(float(rep.Net_tCO2e.sum()), 3), core_ha=round(float(rep.Core_ha.sum()), 2), orbit=Qs["orbit"])
    else:
        B0 = next(iter(B.values())); vm = dict(zip(B0["ver"].plot, B0["ver"].verdict)); cm = {"Eligible": "#22C55E", "Needs review": "#F59E0B", "Not eligible": "#EF4444"}
        items, colour_of = list(B0["shapes"].items()), (lambda pid: cm.get(vm.get(pid), "#94A3B8"))
        meta.update(range_from=str(min(b["SL"][0]["start"] for b in B.values()).date()), range_to=str(max(b["SL"][-1]["end"] for b in B.values()).date()),
                    n_plots=int(len(B0["ver"])), n_units=int(len(B0["ver"])), orbit=B0.get("orbit", "?"))
    if has_p:
        v = pd.concat([b["ver"].verdict for b in B.values()])
        meta.update(pdy_eligible=int((v == "Eligible").sum()), pdy_review=int((v == "Needs review").sum()), pdy_not=int((v == "Not eligible").sum()), pdy_seasons=list(B))
    meta["thumb"] = make_thumb(items, colour_of)
    ops = [CommitOperationAdd(f"{HF_FOLDER}/{aid}/meta.json", json.dumps(meta).encode()), CommitOperationAdd(f"{HF_FOLDER}/{aid}/analysis.pkl.gz", blob)]
    _hf_api().create_commit(repo_id=HF_REPO, repo_type="dataset", operations=ops, commit_message=f"Save dMRV analysis {aid}")
    list_saved.clear(); return aid

@st.cache_data(show_spinner=False, ttl=600)
def list_saved(_v=0):
    from huggingface_hub import hf_hub_download
    try: folders = [e.path for e in _hf_api().list_repo_tree(HF_REPO, path_in_repo=HF_FOLDER, repo_type="dataset") if e.__class__.__name__ == "RepoFolder"]
    except Exception as e:
        if "404" in str(e) or "not found" in str(e).lower(): return dict(items=[], err="")
        return dict(items=[], err=str(e))
    tok = hf_token()
    def one(p):
        try: return json.load(open(hf_hub_download(HF_REPO, f"{p}/meta.json", repo_type="dataset", token=tok), encoding="utf-8"))
        except Exception: return None
    with _TPE(max_workers=12) as ex: items = [m for m in ex.map(one, folders) if m]
    items.sort(key=lambda m: m.get("created", ""), reverse=True)
    return dict(items=items, err="")

def load_saved(aid, sig):
    from huggingface_hub import hf_hub_download
    blob = open(hf_hub_download(HF_REPO, f"{HF_FOLDER}/{aid}/analysis.pkl.gz", repo_type="dataset", token=hf_token()), "rb").read()
    if not hmac.compare_digest(_sign(blob), sig): raise ValueError("Signature mismatch: this file was not saved by this app, so it was not opened.")
    return pickle.loads(gzip.decompress(blob))

def delete_saved(aid):
    _hf_api().delete_folder(path_in_repo=f"{HF_FOLDER}/{aid}", repo_id=HF_REPO, repo_type="dataset", commit_message=f"Delete dMRV analysis {aid}")
    list_saved.clear()

def fmt_created(s):
    try: return pd.Timestamp(s).tz_convert(DISPLAY_TZ).strftime("%d %b %Y, %H:%M")
    except Exception: return str(s)

def saved_workspace():
    st.markdown('<div class="in-saved"></div>', unsafe_allow_html=True)
    is_client = st.session_state.get("role") == "client"
    if not hf_token(): st.warning("Saved analyses are not available on this server."); return
    data = list_saved(); items = data["items"]
    if data["err"]: print(data["err"], flush=True); st.error("Could not load the saved analyses right now. Please try again.")
    if not items: st.info("No saved analyses yet." if is_client else "No saved analyses yet. Run an analysis, then press 💾 Save analysis."); return
    status = st.empty(); open_it, del_id = None, None
    for i in range(0, len(items), 3):
        for col, it in zip(st.columns(3), items[i:i + 3]):
            with col:
                poly = f'{it.get("n_plots", "?")}' + (f' → {it["n_units"]} units' if it.get("n_units") not in (None, it.get("n_plots")) else "")
                body = f'📅 <em>{it.get("range_from", "?")} → {it.get("range_to", "?")}</em><br>🔷 Polygons: <em>{poly}</em>'
                if it.get("n_valid") is not None: body += f' · {it.get("core_ha", "?")} ha<br>✅ Valid: <em>{it.get("n_valid")}</em> · ☁️ Net <em>{it.get("net_tco2e", "?")}</em> tCO₂e'
                if it.get("pdy_eligible") is not None: body += f'<br>🌾 Paddy: <em>{it.get("pdy_eligible")}</em> eligible · {it.get("pdy_review", 0)} review · {it.get("pdy_not", 0)} not eligible'
                body += f'<br>🛰 Orbit {it.get("orbit", "?")} · 🕒 <em>{fmt_created(it.get("created"))}</em>'
                st.markdown(f'<div class="sv"><img src="data:image/png;base64,{it.get("thumb", "")}"><div class="b"><b>{it.get("name", "Analysis")}</b><div class="m">{body}<br>'
                            f'<span style="color:#9AAEC7">{it.get("project", "")} · {it.get("size_kb", "?")} KB</span></div></div></div>', unsafe_allow_html=True)
                if is_client:
                    if st.button("Open analysis", key=f"op_{it['id']}", type="primary", use_container_width=True): open_it = it
                else:
                    a, b = st.columns([3, 1])
                    if a.button("Open analysis", key=f"op_{it['id']}", type="primary", use_container_width=True): open_it = it
                    with b.popover("🗑", use_container_width=True):
                        st.caption("Delete this saved analysis permanently?")
                        if st.button("Yes, delete", key=f"sdel_{it['id']}", type="primary"): del_id = it["id"]
    if open_it is not None:
        try:
            with status.container(), st.spinner(f"Opening “{open_it.get('name', 'analysis')}”…"): P_ = load_saved(open_it["id"], open_it.get("sig", ""))
        except Exception as e: status.error(f"Could not open: {safe(e)}")
        else:
            pad = P_.pop("paddy", None); P_["uid"] = "saved-" + open_it["id"]
            st.session_state.update(pipe=P_, pipe_name=open_it.get("name", ""), ws="run", page="Spatial Audit" if "rep" in P_ else "Paddy"); st.session_state.pop("sel", None)
            if pad:
                if "res" in pad: pad = {(pad.get("P") or {}).get("season") or "Kharif": pad}
                for b_ in pad.values(): b_["sig"] = None
                st.session_state["BS"] = pad
            else: st.session_state.pop("BS", None)
            st.rerun()
    elif del_id is not None:
        try:
            with status.container(), st.spinner("Deleting…"): delete_saved(del_id)
        except Exception as e: status.error(f"Delete failed: {safe(e)}")
        else: st.rerun()

# ============================================================ SHARED UI HELPERS
def kpi_row(items):
    for col, (ic, bg, v, l) in zip(st.columns(len(items)), items):
        col.markdown(f'<div class="kpi"><div class="ic" style="background:{bg}">{ic}</div><div><div class="v">{v}</div><div class="l">{l}</div></div></div>', unsafe_allow_html=True)

def show_plot(fig_or_fn, height, name, ck=None):
    """ck = cache key: the built figure is reused on page switches and re-runs instead of being rebuilt."""
    with st.container(key=f"plw{int(height)}_{name}"):
        fig = (fig_cache(("fig", ck), fig_or_fn) if ck is not None else fig_or_fn()) if callable(fig_or_fn) else fig_or_fn
        st.plotly_chart(fig, use_container_width=True)

def esri(m):
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", attr="Esri", name="Esri Satellite").add_to(m); Fullscreen().add_to(m)

def preview_gdf(g_all, c_id, n_rows):
    pv = g_all.head(int(n_rows)).copy().reset_index(drop=True)
    pv = pv[pv.geometry.notna() & ~pv.geometry.is_empty].reset_index(drop=True)
    pv["pid"] = pv[c_id].astype(str); b = pv.geometry.bounds
    pv["lon_c"], pv["lat_c"] = (b.minx + b.maxx) / 2, (b.miny + b.maxy) / 2
    return pv

def preview_map(pv):
    sig = hashlib.md5(("|".join(pv.pid) + str(len(pv))).encode()).hexdigest()
    def build():
        m = folium.Map([pv.lat_c.mean(), pv.lon_c.mean()], zoom_start=14, tiles=None); esri(m); MousePosition().add_to(m)
        folium.GeoJson(pv.iloc[:300][["pid", "geometry"]], name="Plots", style_function=lambda f: {"color": "#22C55E", "weight": 2, "fillOpacity": .12}, tooltip=folium.GeoJsonTooltip(["pid"])).add_to(m)
        x0, y0, x1, y1 = pv.total_bounds; m.fit_bounds([[y0, x0], [y1, x1]]); folium.LayerControl().add_to(m)
        return m._repr_html_()
    components.html(fig_cache(("pvmap", sig), build, 20), height=470)
    if len(pv) > 300: st.caption(f"Map shows the first 300 of {len(pv):,} plots.")

def satellite_page(spg, lat0, lon0):
    st.markdown("#### 📍 Sentinel-1 passes over your plots (ESA acquisition plan)")
    c1, c2, c3, c4 = st.columns([1.3, 1, 1, 3.4], vertical_alignment="bottom")
    days = int(c1.number_input("Show passes for the next … days", 1, 45, AHEAD, key="sp_days", help="Limited by how far ahead ESA has published its plans."))
    go_run = c2.button("▶ Run passes", type="primary", use_container_width=True, key="sp_run")
    go_ref = c3.button("🔄 Refresh plans", use_container_width=True, key="sp_ref", help="Re-download the ESA KML files and recompute")
    c4.caption(f"Window: now → **{(pd.Timestamp.now(tz='UTC') + pd.Timedelta(days=days)):%d %b %Y}** (UTC)")
    sig = hashlib.md5("|".join(spg.pid.astype(str)).encode()).hexdigest()
    if go_run or go_ref:
        if go_ref: fetch_plan_kmls.clear(); read_footprints.clear()
        with st.spinner("Downloading / reading ESA acquisition plans…"): st.session_state["sp"] = dict(sat_plan(spg, days), sig=sig, _k=uuid.uuid4().hex)
    SP = st.session_state.get("sp")
    if SP and SP.get("sig") != sig: SP = None
    if not SP: st.info("Choose the number of days and press ▶ Run passes to download the ESA plan and match it with your plots."); return
    if SP.get("err"): st.error(f"Could not get the ESA acquisition plans: {SP['err']}"); return
    ahead, tbl, L = SP["ahead"], SP["tbl"], SP["lines"]
    if ahead != days: st.caption(f"Showing the next {ahead} days. Press ▶ Run passes to update to {days}.")
    has = tbl[tbl.Satellite != ""]
    kpi_row([("📍", "#E3F0FF", f"{has.Plot.nunique()} / {len(spg)}", "Plots with a pass"), ("🛰", "#E8F7E3", f"{len(has)}", f"Pass rows in next {ahead} days"),
             ("⏱", "#FFF1D6", f"{has.Days_ahead.min():.1f} d" if len(has) else "—", "Soonest pass")])
    st.caption("🔎 " + SP.get("diag", "")); st.write("")
    def build():
        sc = spg.assign(passes=spg.pid.map(SP["tips"]).fillna("No pass")); sc["geometry"] = sc.geometry.simplify(2e-5)
        m = folium.Map([lat0, lon0], zoom_start=11, tiles=None); esri(m)
        if not L.empty:
            folium.GeoJson(L[["sat", "utc", "local", "geometry"]], name="All coming pass footprints", style_function=lambda f: {"color": "#FFD60A", "weight": 1.5, "fillOpacity": .05},
                           highlight_function=lambda f: {"weight": 3, "fillOpacity": .2}, tooltip=folium.GeoJsonTooltip(["sat", "utc", "local"], aliases=["Satellite", "UTC", "Local"], sticky=True)).add_to(m)
        folium.GeoJson(sc[["pid", "passes", "geometry"]], name="Plots", style_function=lambda f: {"color": "#22C55E", "weight": 2, "fillOpacity": .15},
                       tooltip=folium.GeoJsonTooltip(["pid", "passes"], aliases=["Plot", "Passes"], sticky=True)).add_to(m)
        x0, y0, x1, y1 = sc.total_bounds; m.fit_bounds([[y0, x0], [y1, x1]])
        folium.LayerControl().add_to(m); return m._repr_html_()
    components.html(fig_cache(("satmap", SP.get("_k", sig), sig), build, 10), height=480)
    st.caption("Hover a footprint for its pass details, or a plot for all its coming passes (plot's local time). Plans: " + ", ".join(n.rsplit(".", 1)[0] for n in SP["kmls"]))
    st.download_button(f"⬇ All passes next {ahead} days (CSV)", tbl.to_csv(index=False), f"S1_passes_next_{ahead}_days.csv", "text/csv")

# ============================================================ EXTRACT RANGES

def ranges_exports():
    sig_o = (st.session_state["rg_sig"], tuple(st.session_state["rg_order"])); cols = st.columns(4)
    cols[0].download_button("⬇ CSV", _rg_csv(), "DREAM_extract_ranges.csv", "text/csv", use_container_width=True, key="rg_dl_csv")
    for col, (lab, fmt, fn, mime) in zip(cols[1:], [("GeoJSON", "geojson", "DREAM_extract_ranges.geojson", "application/geo+json"), ("Shapefile (zip)", "shp", "DREAM_extract_ranges_shp.zip", "application/zip"),
                                                    ("KML", "kml", "DREAM_extract_ranges.kml", "application/vnd.google-earth.kml+xml")]):
        k = f"rg_prep_{fmt}"
        if st.session_state.get(k + "_sig") == sig_o: col.download_button(f"⬇ {lab}", st.session_state[k], fn, mime, use_container_width=True, key=f"rg_dl_{fmt}")
        elif col.button(f"⚙ Prepare {lab}", use_container_width=True, key=f"rg_pb_{fmt}"):
            try:
                with st.spinner(f"Building {lab}…"): st.session_state[k] = _rg_geo(fmt); st.session_state[k + "_sig"] = sig_o
                st.rerun(scope="fragment")
            except Exception as e: st.error(f"{lab} failed: {safe(e)}")
@st.fragment
def ranges_editor():
    RG = st.session_state["rg_full"]
    def _sel():
        try: c = list(st.session_state["rg_tbl"]["selection"]["columns"])
        except Exception: c = []
        o = st.session_state["rg_order"]; c = [x for x in c if x in o]
        if c: st.session_state["rg_cur"] = c
        return [x for x in st.session_state.get("rg_cur", []) if x in o]
    def _move(d):
        o, c = st.session_state["rg_order"], _sel()
        if len(c) == 1:
            i = o.index(c[0]); j = i + d
            if 0 <= j < len(o): o[i], o[j] = o[j], o[i]
    def _delete():
        o = st.session_state["rg_order"]
        for x in _sel(): o.remove(x)
        st.session_state["rg_cur"] = []
    def _reset(): st.session_state["rg_order"] = [c for c in RG.columns if c not in TAIL]; st.session_state["rg_cur"] = []
    order, cur = st.session_state["rg_order"], _sel()
    c2, c3, c4, c5, c6 = st.columns([1, 1, 1, 1, 3], vertical_alignment="center")
    c2.button("◀ Left", on_click=_move, args=(-1,), use_container_width=True, disabled=len(cur) != 1, key="rg_l")
    c3.button("Right ▶", on_click=_move, args=(1,), use_container_width=True, disabled=len(cur) != 1, key="rg_r")
    c4.button(f"🗑 Delete ({len(cur)})" if cur else "🗑 Delete", on_click=_delete, use_container_width=True, disabled=not cur, key="rg_d")
    c5.button("↺ Reset", on_click=_reset, use_container_width=True, key="rg_x")
    c6.caption("Selected: **" + ", ".join(cur) + "**" if cur else "Click a column header. Ctrl/Cmd-click or Shift-click to select several.")
    view = RG[order + TAIL].head(10).copy()
    view["Ranges"] = view["Ranges"].str.slice(0, 40) + "…"
    st.dataframe(view, use_container_width=True, on_select="rerun", selection_mode="multi-column", key="rg_tbl")
    st.caption(f"Preview: first 10 of {len(RG):,} rows · {len(order)} movable columns · {', '.join(TAIL)} stay last · exports use every row and your column edits.")
    ranges_exports()
def _rg_view(): return st.session_state["rg_full"][st.session_state["rg_order"] + TAIL]
def _rg_csv(): return _rg_view().to_csv(index=False).encode()
def _rg_geo(fmt):
    gg = gpd.GeoDataFrame(_rg_view().drop(columns=["Ranges"]).reset_index(drop=True), geometry=st.session_state["rg_geom"], crs=4326)
    for c in gg.columns:
        if c != "geometry" and not (pd.api.types.is_numeric_dtype(gg[c]) or pd.api.types.is_bool_dtype(gg[c])): gg[c] = gg[c].astype(str)
    if fmt == "geojson": return gg.to_json().encode()
    d = tempfile.mkdtemp()
    if fmt == "kml":
        try:
            import fiona; fiona.drvsupport.supported_drivers["KML"] = "rw"
        except Exception: pass
        gg.to_file(os.path.join(d, "r.kml"), driver="KML"); return open(os.path.join(d, "r.kml"), "rb").read()
    os.makedirs(os.path.join(d, "shp")); gg.to_file(os.path.join(d, "shp", "ranges.shp"))
    return open(shutil.make_archive(os.path.join(d, "rg_shp"), "zip", os.path.join(d, "shp")), "rb").read()


def ranges_section(g_src):
    st.markdown("##### 📏 Extract Ranges")
    g = g_src[g_src.geometry.notna() & ~g_src.geometry.is_empty].reset_index(drop=True)
    if g.empty: st.warning("No valid plot geometries found."); return
    sig = hashlib.md5(repr(("v2", len(g), list(g.columns), [round(v, 6) for v in g.total_bounds])).encode()).hexdigest()
    if st.session_state.get("rg_sig") != sig:
        with st.spinner("Calculating areas and ranges…"): RG = ranges_table(g)
        st.session_state.update(rg_sig=sig, rg_full=RG, rg_geom=g.geometry.reset_index(drop=True), rg_order=[c for c in RG.columns if c not in TAIL], rg_cur=[])
    RG = st.session_state["rg_full"]; tot_ha, tot_ac = float(RG.Area_ha_GIS.sum()), float(RG.Area_acre_GIS.sum())
    tip = f"Total area (UTM zone of your plots): {tot_ha:,.4f} ha = {tot_ac:,.4f} acres across {len(RG):,} plots"
    m1, m2, m3 = st.columns(3)
    m1.metric("Plots", f"{len(RG):,}", help=tip); m2.metric("Total area (ha)", f"{tot_ha:,.2f}", help=tip); m3.metric("Total area (acre)", f"{tot_ac:,.2f}", help=tip)
    ranges_editor()

# ============================================================ PADDY IDENTIFICATION
def s1_col(region, start, end, orbit):
    col = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(region).filterDate(start, end).filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")).filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))
    if orbit != "BOTH": col = col.filter(ee.Filter.eq("orbitProperties_pass", orbit))
    return col.select(["VV", "VH"])

def s1_rng(region, rngs, orbit):
    fl = [ee.Filter.date(a, b) for a, b in rngs]
    col = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(region).filter(fl[0] if len(fl) == 1 else ee.Filter.Or(*fl)).filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")).filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))
    if orbit != "BOTH": col = col.filter(ee.Filter.eq("orbitProperties_pass", orbit))
    return col.select(["VV", "VH"])

def with_retry(fn, tries=6):
    for k in range(tries):
        try: return fn()
        except Exception as e:
            if k == tries - 1 or not any(s in str(e) for s in ("Too Many Requests", "concurrency", "429", "Quota")): raise
            time.sleep(min(4 * 2 ** k, 40) + random.uniform(0, 3))

def _pdy_fc(feats): return ee.FeatureCollection([ee.Feature(ee.Geometry(f["geom"]), {"pid": f["pid"]}) for f in feats])

def _pdy_short_names(col):
    """Server-side short band names v0,h0,v1,h1,... (one pair per scene, in collection order) instead of the 70-character scene ids:
    the JSON that comes back is several times smaller, so transfer and parsing are much faster. Values are identical."""
    n_ = col.size()
    return ee.List.sequence(0, n_.subtract(1)).map(lambda i: ee.List([ee.String("v").cat(ee.Number(i).int().format()), ee.String("h").cat(ee.Number(i).int().format())])).flatten()

def _pdy_empty_ts():
    return pd.DataFrame({"pid": np.array([], dtype=object), "VV": np.array([], dtype=float), "VH": np.array([], dtype=float), "date": np.array([], dtype="datetime64[ns]")})

def pdy_series(feats, rngs, orbit):
    """Plot-average VV/VH per scene. Parsed with numpy (no per-observation dicts); the unused time column is dropped."""
    fc = _pdy_fc(feats); col = s1_rng(fc.geometry(), rngs, orbit).sort("system:time_start")
    stats = col.toBands().rename(_pdy_short_names(col)).reduceRegions(fc, ee.Reducer.mean(), 10, tileScale=4).select([".*"], None, False)
    meta_, fcj_ = _info2(ee.Dictionary({"idx": col.aggregate_array("system:index"), "t": col.aggregate_array("system:time_start")}), stats)
    P_, V_, H_, T_ = [], [], [], []
    if meta_["idx"]:
        nsc_ = len(meta_["idx"]); vk, hk, tt = [f"v{k}" for k in range(nsc_)], [f"h{k}" for k in range(nsc_)], np.asarray(meta_["t"], float)
        for ft in fcj_["features"]:
            pr = ft["properties"]
            vv, vh = np.array([pr.get(k) for k in vk], float), np.array([pr.get(k) for k in hk], float)
            m = ~(np.isnan(vv) | np.isnan(vh)); n_ = int(m.sum())
            if n_: P_.append(np.full(n_, pr["pid"], dtype=object)); V_.append(vv[m]); H_.append(vh[m]); T_.append(tt[m])
    if not P_: return _pdy_empty_ts()
    return pd.DataFrame({"pid": np.concatenate(P_), "VV": np.concatenate(V_), "VH": np.concatenate(H_),
                         "date": pd.to_datetime(np.concatenate(T_), unit="ms").normalize().to_numpy()})

def pdy_ndvi_col(geom, start, end, cs_min):
    csp = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    return (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(geom).filterDate(start, end).linkCollection(csp, ["cs_cdf"])
            .map(lambda im: im.normalizedDifference(["B8", "B4"]).rename("NDVI").toFloat().updateMask(im.select("cs_cdf").gte(cs_min)).copyProperties(im, ["system:time_start"])))

# ---- Sentinel-2 per-pixel test bands (built only when used in the verdict or when 'compute NDVI peak for display' is ticked)
def _days(im): return ee.Image.constant(ee.Number(im.get("system:time_start")).divide(86400000)).toFloat().rename("t")

def s2_full(region, start, end, cs_min):
    csp = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    def prep(im):
        return (im.normalizedDifference(["B8", "B4"]).rename("NDVI").addBands(im.normalizedDifference(["B8", "B11"]).rename("LSWI")).addBands(_days(im)).toFloat()
                .updateMask(im.select("cs_cdf").gte(cs_min)).copyProperties(im, ["system:time_start"]))
    col = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region).filterDate(start, end).linkCollection(csp, ["cs_cdf"]).map(prep)
    return col.merge(ee.ImageCollection([ee.Image.constant([0, 0, 0]).rename(["NDVI", "LSWI", "t"]).toFloat().selfMask()]))

def pdy_s2_bands(region, s, P):
    a, b, o = str(s["start"].date()), str(s["end"].date()), s["order"]
    s2 = s2_full(region, a, b, P["cs_min"]); nk = s2.qualityMosaic("NDVI")
    out = [nk.select("NDVI").multiply(1000).rename(f"NP{o}").toInt32(), nk.select("t").rename(f"NT{o}").toInt32(), s2.select("NDVI").count().rename(f"NC{o}").toInt32()]
    if P.get("use_lswi"):
        early = s2_full(region, a, ee.Date(a).advance(P["flood_days"], "day"), P["cs_min"])
        out.append(early.map(lambda im: im.select("LSWI").add(0.05).gte(im.select("NDVI")).rename("w")).max().unmask(1).rename(f"LW{o}").toInt32())
    return out

def pdy_need_s2(P): return bool(P.get("use_ndvi") or P.get("use_lswi") or P.get("s2_info"))

@st.cache_data(show_spinner=False, ttl=3600)
def pdy_ndvi(geom_json, start, end, cs_min):
    geom = ee.Geometry(json.loads(geom_json))
    rows = pdy_ndvi_col(geom, start, end, cs_min).map(lambda im: ee.Feature(None, {"NDVI": im.select("NDVI").reduceRegion(ee.Reducer.mean(), geom, 10, maxPixels=1e9, bestEffort=True).get("NDVI"),
                                                "t": im.get("system:time_start")})).filter(ee.Filter.notNull(["NDVI"])).getInfo()["features"]
    nd = pd.DataFrame([r["properties"] for r in rows], columns=["NDVI", "t"]); nd["date"] = pd.to_datetime(nd["t"], unit="ms").dt.normalize()
    return nd

def _med3(a):
    """Centered rolling median, window 3, min_periods=1 (identical to pandas rolling(3, center=True, min_periods=1).median())."""
    n = len(a)
    if n < 3: return np.full(n, a.mean()) if n else a
    o = np.empty(n); o[1:-1] = np.median(np.stack([a[:-2], a[1:-1], a[2:]]), axis=0); o[0] = (a[0] + a[1]) / 2; o[-1] = (a[-2] + a[-1]) / 2
    return o

def _drain_arr(vv, vh, P):
    """Drain count on date-sorted VV / VH arrays (same rule as before, no DataFrame needed)."""
    vv, vh = _med3(np.asarray(vv, float)), _med3(np.asarray(vh, float))
    fl = vv[:int(vh.argmax()) + 1] <= P["flood_db"]
    if not fl.any(): return 0
    seg = fl[int(fl.argmax()):]
    return int(((~seg[:-1]) & seg[1:]).sum())

def pdy_drain(d, P):
    d = d.sort_values("date"); return _drain_arr(d["VV"].to_numpy(float), d["VH"].to_numpy(float), P)

def pdy_status(pct, n, P):
    if n < P["min_obs"] or pct is None or pd.isna(pct): return "No data"
    return "Paddy" if pct >= P["paddy_pct"] else "Weak" if pct >= P["weak_pct"] else "Not paddy"

def pdy_verdict_c(nm, n, p, w, usable, pct=0.6):
    """Verdict from season counts: n seasons, p paddy, w weak, usable (not 'No data')."""
    if n == 0: return "Needs review", "No seasons in range", 0
    need = max(1, math.ceil(round(pct * n, 6)))
    if p >= need: return "Eligible", f"Paddy in most {nm} seasons ({p} of {n})", p
    if w >= need: return "Eligible", f"Partial paddy in most {nm} seasons ({w} weak of {n})", p
    if p >= 1: return "Needs review", f"Some {nm} paddy, not enough seasons ({p} of {n})", p
    if usable < need: return "Needs review", f"Too little {nm} data ({usable} of {n} seasons usable)", p
    return "Not eligible", f"No {nm} paddy seen", p

def pdy_verdict(g, pct=0.6):
    n = len(g)
    if n == 0: return pdy_verdict_c("", 0, 0, 0, 0, pct)
    return pdy_verdict_c(g["season"].iloc[0], n, int((g["status"] == "Paddy").sum()), int((g["status"] == "Weak").sum()), int((g["status"] != "No data").sum()), pct)

def pdy_slots(P):
    out = []
    for y in range(int(P["end_year"]) - int(P["years"]) + 1, int(P["end_year"]) + 1):
        if y < 2017: continue
        for nm, sm, em in (("Kharif", P["ks"], P["ke"]), ("Rabi", P["rs"], P["re"])):
            if P.get("season") and nm != P["season"]: continue
            if dt.date(y, sm, 1) > dt.date.today(): continue
            ey = y + (1 if em < sm else 0)
            out.append(dict(year=y, season=nm, label=f"{y} {nm}", start=pd.Timestamp(dt.date(y, sm, 1)), end=pd.Timestamp(dt.date(ey + (em == 12), 1 if em == 12 else em + 1, 1)), order=len(out)))
    return out

def pdy_sample(feats, SL, rngs, orbit, scale, P):
    """Smoothed VV/VH of every pixel for ALL seasons (short band names v0,h0,v1,h1...) + Sentinel-2 bands only when they are used. The scene list is fetched in parallel with the pixel sample."""
    fc = _pdy_fc(feats); region = fc.geometry(); col = s1_rng(region, rngs, orbit).sort("system:time_start")
    meta_d = ee.Dictionary({"idx": col.aggregate_array("system:index"), "t": col.aggregate_array("system:time_start")})
    sm = col.map(lambda im: im.focal_mean(1, "square", "pixels").multiply(100).toInt16().copyProperties(im, ["system:time_start", "system:index"]))
    parts = [sm.toBands().rename(_pdy_short_names(col))]
    if pdy_need_s2(P): parts += [b for s in SL for b in pdy_s2_bands(region, s, P)]
    img = ee.Image.cat(parts)
    samp = img.unmask(-32768, False).sampleRegions(collection=fc, properties=["pid"], scale=scale, tileScale=4, geometries=False)
    with _TPE(max_workers=1) as ex:
        mf = ex.submit(meta_d.getInfo)
        try: rows = samp.getInfo()["features"]
        except Exception:
            m_ = None
            try: m_ = mf.result()
            except Exception: pass
            if m_ is not None and not m_["idx"]: return None
            raise
        meta = mf.result()
    if not meta["idx"]: return None
    return pd.DataFrame([f["properties"] for f in rows]), meta["idx"], meta["t"]

def pdy_pixel_test(vv, vh, t, t0, P, s2=None):
    """Pixel tests, vectorised. vv, vh: (pixels, scenes) in dB; t: day numbers. s2: Sentinel-2 arrays lw / np / nt / nc (np = NDVI peak)."""
    import warnings
    N, T = vv.shape; nan = np.full(N, np.nan); s2 = s2 or {}
    if T == 0 or N == 0: return {k: nan for k in ("flood", "growth", "timing", "harvest", "ndvi", "paddy", "rise", "ndvi_pk")}
    ar, ok = np.arange(N), ~np.isnan(vh)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        early = (t < t0 + P["flood_days"])[None, :]
        flood = np.nanmin(np.where(early, vv, np.nan), axis=1) <= P["flood_db"]
        if P.get("use_lswi") and s2.get("lw") is not None: flood = flood & (s2["lw"] >= 1)          # LSWI flood test
        ve = np.where(early & ok, vh, np.inf); i_tr = ve.argmin(1)
        has_tr = np.isfinite(ve[ar, i_tr]); trough = np.where(has_tr, vh[ar, i_tr], np.nan); t_tr = t[i_tr]
        va = np.where((t[None, :] > t_tr[:, None]) & ok & has_tr[:, None], vh, -np.inf); i_pk = va.argmax(1)
        has_pk = np.isfinite(va[ar, i_pk]); peak = np.where(has_pk, vh[ar, i_pk], np.nan); t_pk = t[i_pk]
        rise, gap = peak - trough, t_pk - t_tr
        growth = rise >= P["rise"]; timing = has_pk & (gap >= P["min_days"]) & (gap <= P["max_days"])
        harvest = (peak - np.nanmean(vh[:, -2:], axis=1)) >= P["drop"]
        have_np = s2.get("np") is not None; ndv = np.ones(N, bool)
        if have_np:                                                                                  # NDVI peak test (always measured, counted only if switched on)
            gp = s2["nt"] - t_tr
            ndv = ((s2["np"] >= P["ndvi_min"]) & (gp >= P["min_days"]) & (gp <= P["max_days"] + 10)) | (s2["nc"] < 3)
        paddy = flood & growth & timing & harvest & (ndv if P.get("use_ndvi") else True)
        valid = ((~np.isnan(vv)).sum(1) >= P["min_obs"]) & (early & ~np.isnan(vv)).any(1)
    f = lambda a: np.where(valid, np.asarray(a, float), np.nan)
    return dict(flood=f(flood), growth=f(growth), timing=f(timing), harvest=f(harvest), ndvi=f(ndv) if have_np else nan, paddy=f(paddy), rise=f(rise),
                ndvi_pk=f(s2["np"]) if have_np else nan)

def pdy_score(df, idx, tms, SL, P):
    import warnings
    pid = df["pid"].to_numpy()
    uniq, inv = np.unique(pd.to_datetime(tms, unit="ms").normalize().to_numpy(), return_inverse=True)
    vv = df.reindex(columns=[f"v{k}" for k in range(len(idx))]).to_numpy(float) / 100
    vh = df.reindex(columns=[f"h{k}" for k in range(len(idx))]).to_numpy(float) / 100
    vv[vv < -300] = np.nan; vh[vh < -300] = np.nan
    if len(uniq) < len(idx):                                          # merge same-day scenes; only the duplicated days need a mean
        cnt = np.bincount(inv, minlength=len(uniq)); one = cnt[inv] == 1; multi = np.flatnonzero(cnt > 1)
        def merge(a):
            o = np.full((a.shape[0], len(uniq)), np.nan); o[:, inv[one]] = a[:, one]
            for k in multi: o[:, k] = np.nanmean(a[:, inv == k], axis=1)
            return o
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            vv, vh = merge(vv), merge(vh)
    t = uniq.astype("datetime64[D]").astype("int64").astype(float)
    day = lambda x: float(np.datetime64(x.date(), "D").astype("int64"))
    out = {}
    for s in SL:
        a, b = day(s["start"]), day(s["end"]); m = (t >= a) & (t < b); o = s["order"]
        g_ = lambda n: df[f"{n}{o}"].to_numpy(float) if f"{n}{o}" in df.columns else None
        lw, npk, nt, nc = g_("LW"), g_("NP"), g_("NT"), g_("NC"); s2 = {}
        if lw is not None: s2["lw"] = np.nan_to_num(np.where(lw < -30000, 1.0, lw), nan=1.0)            # no clear early scene = neutral
        if npk is not None: s2.update(np=np.where(npk < -30000, np.nan, npk / 1000), nt=np.where(nt < -30000, np.nan, nt), nc=np.nan_to_num(np.where(nc < -30000, 0.0, nc), nan=0.0))
        out[s["label"]] = pd.DataFrame(pdy_pixel_test(vv[:, m], vh[:, m], t[m], a, P, s2)).assign(pid=pid).groupby("pid", as_index=False).mean()
    return out

def pdy_sample_scores(feats, SL, rngs, orbit, P, scale, depth=0):
    try:
        got = with_retry(lambda: pdy_sample(feats, SL, rngs, orbit, scale, P))
    except Exception as e:
        if len(feats) > 1 and depth < 4 and any(k in str(e).lower() for k in ("timed out", "timeout", "memory", "too large", "5000", "aborted", "computation")):
            h = len(feats) // 2
            a, b = pdy_sample_scores(feats[:h], SL, rngs, orbit, P, scale, depth + 1), pdy_sample_scores(feats[h:], SL, rngs, orbit, P, scale, depth + 1)
            return {k: pd.concat([a[k], b[k]], ignore_index=True) for k in a}
        raise
    if got is None or got[0].empty: return {s["label"]: pd.DataFrame(columns=["pid", "flood", "growth", "timing", "harvest", "ndvi", "paddy", "rise", "ndvi_pk"]) for s in SL}
    return pdy_score(got[0], got[1], got[2], SL, P)

def pdy_chunks(fsort, shapes, scale, budget, solo=None):
    """Pack plots into requests of about `budget` pixels. A plot bigger than `solo` (the original per-request budget) is sampled alone at a coarser scale, exactly as before."""
    solo = solo or budget
    out, cur, n = [], [], 0.0
    for f in fsort:
        g = shapes[f["pid"]]; px = max(g.area * 111320.0 ** 2 * math.cos(math.radians(g.centroid.y)) / scale ** 2, 1.0)
        if px > solo:
            if cur: out.append((cur, scale)); cur, n = [], 0.0
            out.append(([f], scale * math.ceil(math.sqrt(px / solo)))); continue
        if n + px > budget and cur: out.append((cur, scale)); cur, n = [], 0.0
        cur.append(f); n += px
    if cur: out.append((cur, scale))
    return out

def pdy_run(pv, orbit, P, SL, prog):
    def clean(g):
        if g is None or g.is_empty: return None
        g = shapely.force_2d(g); g = g if g.is_valid else g.buffer(0); g = shapely.set_precision(g, 1e-7)
        return g if (not g.is_empty and g.geom_type in ("Polygon", "MultiPolygon")) else None
    feats, bad, shapes = [], [], {}
    for p, g in zip(pv.pid, pv.geometry):
        g = clean(g)
        if g is None: bad.append(p)
        else: feats.append({"pid": p, "geom": json.loads(json.dumps(mapping(g)))}); shapes[p] = g
    if not feats: return dict(err="No valid polygon geometries found.")
    order_ids = list(dict.fromkeys(f["pid"] for f in feats))
    # ---- Morton (Z-order) tiling: every request covers a compact area -> fewer scenes per request, faster Earth Engine
    bb = np.array([shapes[f["pid"]].bounds for f in feats], float); cx, cy = (bb[:, 0] + bb[:, 2]) / 2, (bb[:, 1] + bb[:, 3]) / 2
    ix = np.floor(cx / 0.01).astype(np.int64); iy = np.floor(cy / 0.01).astype(np.int64); ix -= ix.min(); iy -= iy.min()
    mo = [_morton(int(a), int(b)) for a, b in zip(ix, iy)]
    fsort = [feats[i] for i in sorted(range(len(feats)), key=lambda i: (mo[i], cy[i], cx[i]))]
    Pk = tuple(sorted((k, v) for k, v in P.items() if k not in ("years", "end_year", "ks", "ke", "rs", "re", "workers", "paddy_pct", "weak_pct", "season")))
    rngs = tuple((str(s["start"].date()), str(s["end"].date())) for s in SL)
    SLk = tuple((s["label"], s["order"]) + r for s, r in zip(SL, rngs))
    # ---- request size. Short band names make each pixel row ~5x smaller, so requests carry about 3x more pixels (cap 4000, under the 5000-element limit)
    base = 1200 if orbit == "BOTH" else 2500
    tot_days = sum(max((s["end"] - s["start"]).days, 1) for s in SL)
    nsc = max(tot_days // (6 if orbit == "BOTH" else 12), 1)
    nbands = 2 * nsc + (len(SL) * (3 + (1 if P.get("use_lswi") else 0)) if pdy_need_s2(P) else 0)
    budget = int(min(4000, max(base, 1000000 // max(nbands, 1))))
    tsz = int(max(100, min(400, 200000 // (2 * nsc))))
    chunks = pdy_chunks(fsort, shapes, int(P.get("scale", 10)), budget, base)
    tasks = [("px", c, sc) for c, sc in chunks] + [("ts", fsort[i:i + tsz], 0) for i in range(0, len(fsort), tsz)]
    def work(t):
        kind, c, sc = t; ck = hashlib.md5(json.dumps(c).encode()).hexdigest()
        if kind == "ts": return kind, _cached(("pdy_ts2", ck, rngs, orbit), lambda: with_retry(lambda: pdy_series(c, rngs, orbit)))
        return kind, _cached(("pdy_samp2", ck, SLk, orbit, Pk, sc), lambda: pdy_sample_scores(c, SL, rngs, orbit, P, sc))
    pxs, tss = {s["label"]: [] for s in SL}, []; prog(0.03, "Paddy check · starting")
    with _Pool(max_workers=int(P["workers"])) as ex:
        for i, fut in enumerate(as_completed([ex.submit(work, t) for t in tasks]), 1):
            kind, df = fut.result()
            if kind == "ts": tss.append(df)
            else:
                for lb, d_ in df.items(): pxs[lb].append(d_)
            prog(0.03 + 0.90 * i / len(tasks), f"Paddy check · satellite data {i}/{len(tasks)}")
    prog(0.94, "Paddy check · scoring plots")
    # ---- vectorised assembly (no per-plot pandas groupby, no dict of dicts)
    ts_all = pd.concat(tss, ignore_index=True) if tss else _pdy_empty_ts()
    ts_all = ts_all[["pid", "VV", "VH", "date"]]
    if len(ts_all) > 1:                                                  # rows are built plot by plot and in date order; verify, sort only if that ever fails
        pp_ = ts_all["pid"].to_numpy(); chg = pp_[1:] != pp_[:-1]
        dd_ = ts_all["date"].to_numpy("datetime64[ns]")
        if int(chg.sum()) + 1 != pd.unique(pp_).size or bool(((dd_[1:] < dd_[:-1]) & ~chg).any()):
            ts_all = ts_all.sort_values(["pid", "date"], kind="stable").reset_index(drop=True)
    dates_all = ts_all["date"].to_numpy("datetime64[ns]")
    nP, nS = len(order_ids), len(SL); labels = [s["label"] for s in SL]; min_obs = P["min_obs"]
    raw, A = {}, {}
    for s in SL:
        lb = s["label"]
        m = (dates_all >= s["start"].to_datetime64()) & (dates_all < s["end"].to_datetime64())
        sub = ts_all.loc[m].reset_index(drop=True)
        pp, vv, vh = sub["pid"].to_numpy(), sub["VV"].to_numpy(float), sub["VH"].to_numpy(float)
        if len(pp):
            st_ = np.flatnonzero(np.r_[True, pp[1:] != pp[:-1]]); en_ = np.r_[st_[1:], len(pp)]; gmap = dict(zip(pp[st_], zip(st_, en_)))
        else: gmap = {}
        n_arr = np.zeros(nP, dtype=np.int64); dr = np.full(nP, np.nan)
        for j, p in enumerate(order_ids):
            se = gmap.get(p)
            if se is None: continue
            a_, b_ = int(se[0]), int(se[1]); n_arr[j] = b_ - a_
            if b_ - a_ >= min_obs: dr[j] = _drain_arr(vv[a_:b_], vh[a_:b_], P)
        fr = [x for x in pxs[lb] if len(x)]
        sdf = pd.concat(fr, ignore_index=True).drop_duplicates("pid").set_index("pid").reindex(order_ids) if fr else None
        f = lambda k, mul=100: (sdf[k].to_numpy(float) * mul) if (sdf is not None and k in sdf.columns) else np.full(nP, np.nan)
        share = f("paddy")
        status = np.where((n_arr < min_obs) | np.isnan(share), "No data", np.where(share >= P["paddy_pct"], "Paddy", np.where(share >= P["weak_pct"], "Weak", "Not paddy")))
        A[lb] = dict(status=status, share=share, flood_pct=f("flood"), growth_pct=f("growth"), timing_pct=f("timing"), harvest_pct=f("harvest"), ndvi_pct=f("ndvi"),
                     rise_db=f("rise", 1), ndvi_peak=f("ndvi_pk", 1), drain=dr, n=n_arr)
        sub[["VV", "VH"]] = sub[["VV", "VH"]].astype("float32")          # compact copy for the viewer (verdict / drain already computed in float64)
        raw[lb] = sub
    del ts_all, dates_all
    flat = lambda k: np.column_stack([A[l][k] for l in labels]).ravel()       # (plots, seasons) in C order = plot-major, like the original loop
    res = pd.DataFrame(dict(plot=np.repeat(np.array(order_ids, dtype=object), nS), slot=np.tile(np.array(labels, dtype=object), nP), year=np.tile([s["year"] for s in SL], nP),
                            season=np.tile(np.array([s["season"] for s in SL], dtype=object), nP), order=np.tile([s["order"] for s in SL], nP), status=flat("status").astype(object),
                            share=flat("share"), flood_pct=flat("flood_pct"), growth_pct=flat("growth_pct"), timing_pct=flat("timing_pct"), harvest_pct=flat("harvest_pct"),
                            ndvi_pct=flat("ndvi_pct"), rise_db=flat("rise_db"), ndvi_peak=flat("ndvi_peak"), drain=flat("drain"), n=flat("n")))
    St = np.column_stack([A[l]["status"] for l in labels])
    pc_, wc_, uc_ = (St == "Paddy").sum(1), (St == "Weak").sum(1), (St != "No data").sum(1); nm = SL[0]["season"]; epct = P["elig_pct"] / 100
    ver = pd.DataFrame([dict(plot=p, **dict(zip(("verdict", "reason", "years_with_paddy"), pdy_verdict_c(nm, nS, int(a), int(b), int(u), epct)))) for p, a, b, u in zip(order_ids, pc_, wc_, uc_)])
    prog(1.0, "Done")
    return dict(res=res, ver=ver, raw=raw, SL=SL, P=dict(P), bad=bad, shapes=shapes, orbit=orbit)

def start_pjob(pv, orbit, P, SL, sig):
    jid = uuid.uuid4().hex[:8]; job = dict(id=jid, status="running", frac=0.0, text="Paddy check · starting", t0=time.time(), err=None, result=None); STORE["jobs"][jid] = job
    def prog(f, text=""):
        if job.get("cancel"): raise RuntimeError("cancelled")
        job["frac"] = max(0.0, min(1.0, f)); job["text"] = text
    def work():
        try:
            r = pdy_run(pv, orbit, P, SL, prog); r["sig"] = sig; r["season"] = P.get("season", "Kharif")
            if not job.get("cancel"): job["result"] = r; job["status"] = "done"
        except Exception as e:
            if not job.get("cancel"): job["err"] = f"{type(e).__name__}: {e}"; job["status"] = "error"
    threading.Thread(target=work, daemon=True, name=f"pdy-{jid}").start()
    return jid

@st.fragment
def pdy_show(B):
    """A fragment: clicking the heatmap, plot or season re-runs only this block, not the whole app."""
    res, ver, raw, SL, P = (B[k] for k in ("res", "ver", "raw", "SL", "P"))
    sf_ = P.get("season", "")
    if B["bad"]: st.warning(f"Skipped {len(B['bad'])} plot(s) with empty/invalid geometry: {', '.join(B['bad'][:10])}")
    order, slot_by = [s["label"] for s in SL], {s["label"]: s for s in SL}
    cscale = alt.Scale(domain=["Paddy", "Weak", "Not paddy", "No data"], range=["#16A34A", "#F59E0B", "#E5484D", "#CBD5E1"])
    cnt = ver.verdict.value_counts().reindex(["Eligible", "Needs review", "Not eligible"]).fillna(0).astype(int)
    kpi_row([("✅", "#E8F7E3", cnt["Eligible"], "Eligible"), ("🔎", "#FFF1D6", cnt["Needs review"], "Needs review"), ("⛔", "#FDE5E5", cnt["Not eligible"], "Not eligible"),
             ("🌾", "#E3F0FF", f"{int((res.status == 'Paddy').sum())} / {len(res)}", "Paddy plot-seasons")]); st.write("")
    on = [n for n, k in (("LSWI flood", "use_lswi"), ("NDVI peak", "use_ndvi")) if P.get(k)]
    st.caption("Sentinel-2 tests used in the verdict: " + (", ".join(on) if on else ("none (NDVI peak is shown for information only)" if P.get("s2_info", True) else "none (fast mode: NDVI peak not computed)")))
    plots = ver["plot"].tolist(); PG = 50; npg = max(1, -(-len(plots) // PG))
    kpg = f"pdy_pg_{sf_}"; st.session_state[kpg] = min(max(int(st.session_state.get(kpg, 1)), 1), npg)
    with st.container(key="pcard_hm"):
        h1, h2 = st.columns([4, 1.3], vertical_alignment="center")
        h1.markdown("##### 🗺 Portfolio heatmap · % of paddy pixels per season")
        pg = int(h2.number_input(f"Page (of {npg}) · {PG} plots each", 1, npg, key=kpg)) if npg > 1 else 1
        chunk = plots[(pg - 1) * PG: pg * PG]; rc = res[res["plot"].isin(chunk)]
        st.markdown(f'<div class="pleg"><span class="badge b-ok">Paddy ≥ {P["paddy_pct"]}%</span><span class="badge b-warn">Weak {P["weak_pct"]}–{P["paddy_pct"]}%</span>'
                    f'<span class="badge b-bad">Below</span><span class="badge b-gray">Too few passes</span><span>Plots {(pg - 1) * PG + 1}–{(pg - 1) * PG + len(chunk)} of {len(plots)} · click a cell to open its graphs.</span></div>', unsafe_allow_html=True)
        pick = alt.selection_point(name="pick", fields=["plot", "slot"])
        rect = alt.Chart(rc).mark_rect(stroke="white").encode(x=alt.X("slot:N", sort=order, title=None, axis=alt.Axis(labelAngle=-45)), y=alt.Y("plot:N", sort=chunk, title=None),
            color=alt.Color("status:N", scale=cscale, legend=None), tooltip=["plot", "slot", "status", alt.Tooltip("share:Q", format=".0f", title="paddy %"), alt.Tooltip("flood_pct:Q", format=".0f"),
            alt.Tooltip("growth_pct:Q", format=".0f"), alt.Tooltip("timing_pct:Q", format=".0f"), alt.Tooltip("harvest_pct:Q", format=".0f"), alt.Tooltip("ndvi_pct:Q", format=".0f", title="NDVI peak ok %"),
            alt.Tooltip("rise_db:Q", format=".1f", title="VH rise dB"), "drain", "n"]).add_params(pick)
        txt = alt.Chart(rc).mark_text(fontSize=11).encode(x=alt.X("slot:N", sort=order), y=alt.Y("plot:N", sort=chunk), text=alt.Text("share:Q", format=".0f"))
        ev = st.altair_chart(alt.layer(rect, txt).properties(height=max(200, 20 * len(chunk))), use_container_width=True, on_select="rerun", key=f"pdy_hm_{sf_}")
    try:
        c = ev.selection.get("pick") or []
        if c and c[0] != st.session_state.get("pdy_last_" + sf_): st.session_state.update({"pdy_last_" + sf_: c[0], "pdy_plot_" + sf_: c[0]["plot"], "pdy_slot_" + sf_: c[0]["slot"]})
    except Exception: pass
    vt = B.get("_vt")                                                    # per-plot table built once (vectorised), not on every click
    if vt is None:
        rr = pd.DataFrame({"plot": res["plot"].to_numpy(), "_p": (res["status"] == "Paddy").to_numpy(), "_w": (res["status"] == "Weak").to_numpy(),
                           "_u": (res["status"] != "No data").to_numpy(), "share": res["share"].to_numpy()})
        ag = rr.groupby("plot", sort=False).agg(paddy_seasons=("_p", "sum"), weak_seasons=("_w", "sum"), usable_seasons=("_u", "sum"), best_share_pct=("share", "max")).round(0).reset_index()
        vt = ver.merge(ag, on="plot"); B["_vt"] = vt
    st.markdown("##### 📋 Verdict per plot"); st.dataframe(vt, use_container_width=True)
    st.download_button("⬇ Verdict CSV", vt.to_csv(index=False), "DREAM_paddy_verdict.csv", "text/csv")
    st.markdown("##### 📈 Season graphs"); a, b = st.columns(2)
    sel_ = a.selectbox("Plot", ver["plot"].tolist(), key="pdy_plot_" + sf_); slot = b.selectbox("Season", order, key="pdy_slot_" + sf_)
    row = res[(res["plot"] == sel_) & (res["slot"] == slot)].iloc[0]; S = slot_by[slot]; fmt = lambda v, u="%": "—" if pd.isna(v) else f"{v:.0f}{u}"; m = st.columns(6)
    m[0].metric("Paddy pixels", fmt(row["share"]), row["status"]); m[1].metric("Flood", fmt(row["flood_pct"]))
    m[2].metric("Growth", fmt(row["growth_pct"]), None if pd.isna(row["rise_db"]) else f"avg rise {row['rise_db']:.1f} dB", delta_color="off")
    m[3].metric("Timing", fmt(row["timing_pct"])); m[4].metric("Harvest drop", fmt(row["harvest_pct"]))
    m[5].metric("NDVI peak", fmt(row["ndvi_pct"]), None if pd.isna(row["ndvi_peak"]) else f"avg peak {row['ndvi_peak']:.2f}", delta_color="off"); st.write("")
    with st.container(key="pcard_s1"):
        d = raw[slot]; d = d[d["pid"] == sel_].sort_values("date").copy()
        if d.empty: st.warning("No Sentinel-1 passes for this plot and season.")
        else:
            d[["VV", "VH"]] = d[["VV", "VH"]].rolling(3, center=True, min_periods=1).median()
            ln = alt.Chart(d.melt(["date"], ["VV", "VH"], "band", "dB")).mark_line(point=True).encode(x=alt.X("date:T", title=None), y=alt.Y("dB:Q", scale=alt.Scale(zero=False)),
                    color=alt.Color("band:N", scale=alt.Scale(domain=["VV", "VH"], range=["#2F80ED", "#0FB5A6"])))
            win = alt.Chart(pd.DataFrame([dict(a=S["start"], b=S["start"] + pd.Timedelta(days=P["flood_days"]))])).mark_rect(opacity=.15, color="#2F80ED").encode(x="a:T", x2="b:T")
            thr = alt.Chart(pd.DataFrame({"y": [P["flood_db"]]})).mark_rule(strokeDash=[5, 4], color="#E5484D").encode(y=alt.Y("y:Q", title="dB"))
            early = d[d["date"] < S["start"] + pd.Timedelta(days=P["flood_days"])]; pts = [d.loc[[int(d["VH"].idxmax())]].assign(kind="VH peak")]
            if len(early): pts.append(d.loc[[int(early["VH"].idxmin())]].assign(kind="VH trough"))
            pkc = alt.Chart(pd.concat(pts)).mark_point(shape="diamond", size=220, filled=True).encode(x="date:T", y="VH:Q", color=alt.Color("kind:N", scale=alt.Scale(range=["#F59E0B", "#7C3AED"]), legend=None), tooltip=["kind", "date:T", "VH:Q"])
            st.altair_chart((win + ln + thr + pkc).properties(height=300, title=f"{sel_} · {slot} · plot-average backscatter"), use_container_width=True)
            st.caption(f"Blue band = flood/trough search window (first {P['flood_days']} d) · red line = flood threshold ({P['flood_db']} dB VV) · purple ◆ trough · orange ◆ peak. Paddy: VV dips, VH bottoms out, climbs {P['rise']}+ dB to a peak {P['min_days']}-{P['max_days']} d later, then falls.")
    with st.container(key="pcard_nd"):
        try:
            with st.spinner("Loading Sentinel-2 NDVI…"): nd = pdy_ndvi(json.dumps(mapping(B["shapes"][sel_])), str(S["start"].date()), str(S["end"].date()), P["cs_min"]).sort_values("date")
        except Exception as e: print(e, flush=True); nd = pd.DataFrame()
        if nd.empty: st.caption("No clear Sentinel-2 scenes for this plot and season.")
        else:
            nl = alt.Chart(nd).mark_line(point=True, color="#16A34A").encode(x=alt.X("date:T", title=None), y=alt.Y("NDVI:Q", scale=alt.Scale(domain=[0, 1])))
            nr = alt.Chart(pd.DataFrame({"y": [P["ndvi_min"]]})).mark_rule(strokeDash=[5, 4], color="#E5484D").encode(y="y:Q")
            st.altair_chart((nl + nr).properties(height=240, title="Sentinel-2 NDVI (clear scenes only; red line = NDVI peak threshold)"), use_container_width=True)
    with st.container(key="pcard_tl"):
        st.markdown("##### 🕒 Plot timeline · all seasons")
        allts = pd.concat([raw[l] for l in order if len(raw[l])], ignore_index=True) if any(len(raw[l]) for l in order) else pd.DataFrame(); allts = allts[allts["pid"] == sel_] if len(allts) else allts
        if allts.empty: st.warning("No Sentinel-1 data for this plot.")
        else:
            stt = res[res["plot"] == sel_].set_index("slot")
            bands = pd.DataFrame([dict(label=s["label"], a=s["start"], b=s["end"], status=stt.loc[s["label"], "status"], share=stt.loc[s["label"], "share"]) for s in SL])
            bg = alt.Chart(bands).mark_rect(opacity=.25).encode(x="a:T", x2="b:T", color=alt.Color("status:N", scale=cscale, legend=None), tooltip=["label", "status", alt.Tooltip("share:Q", format=".0f", title="paddy %")])
            ln = alt.Chart(allts.melt(["date"], ["VV", "VH"], "band", "dB")).mark_line(point=True).encode(x="date:T", y=alt.Y("dB:Q", scale=alt.Scale(zero=False)), color=alt.Color("band:N", scale=alt.Scale(domain=["VV", "VH"], range=["#2F80ED", "#0FB5A6"])))
            st.altair_chart((bg + ln).properties(height=340), use_container_width=True)

def paddy_page(g_all, Qv, P):
    st.markdown("#### 🌾 Paddy Identification")
    BS = st.session_state.get("BS") or {}
    pj = STORE["jobs"].get(st.session_state.get("pjob")); running = bool(pj and pj["status"] == "running")
    if g_all is None or P is None:
        have = [s for s in ("Kharif", "Rabi") if BS.get(s) and BS[s].get("res") is not None]
        if not have: st.info("Open a saved analysis that includes a paddy check."); return
        season = st.radio("Season", have, horizontal=True, key="pdy_season_c") if len(have) > 1 else have[0]
        pdy_show(BS[season]); return
    c1, c2, c3, c4 = st.columns([1.5, 1.4, 1.2, 2.9], vertical_alignment="bottom")
    n = int(c1.number_input(f"Plots to check (file has {len(g_all)})", 1, max(len(g_all), 1), key="n_rows_w"))
    season = c2.radio("Season", ["Kharif", "Rabi"], horizontal=True, key="pdy_season")
    Pm = dict(P, season=season); SL = pdy_slots(Pm)
    if not SL: st.warning("No season falls inside the chosen years. Change 'Up to year' / 'Years of history' in the side panel."); return
    go_ = c3.button("▶ Run paddy check", type="primary", use_container_width=True, key="pdy_go", disabled=running)
    c4.caption(f"Orbit **{Qv['orbit']}** · {len(SL)} {season} seasons, {SL[0]['label']} → {SL[-1]['label']} · last {P['years']} year(s) up to {P['end_year']}")
    pv = preview_gdf(g_all, Qv["c_id"], n); sig = hashlib.md5(repr((list(pv.pid), Qv["orbit"], Pm)).encode()).hexdigest()
    if go_ and not running:
        st.session_state["pjob"] = start_pjob(pv, Qv["orbit"], Pm, SL, sig); job_bar(st.session_state["pjob"]); running = True
    if running: st.info("Paddy check is running. Progress is shown on the right edge; you can switch tabs and it keeps going."); return
    B = BS.get(season)
    if not B: st.info(f"No {season} result yet. Press ▶ Run paddy check to run {season}, then switch the Season button to see the other one."); return
    if B.get("err"): st.error(B["err"]); return
    if B.get("sig") and B["sig"] != sig: st.caption("⚠ Plots or parameters changed since this result. Press ▶ Run paddy check to refresh.")
    pdy_show(B)

# ============================================================ SIDEBAR 1 (login + upload)
ids_prev = st.session_state.get("ids", [])
if "pending" in st.session_state: st.session_state["sel"] = st.session_state.pop("pending")
if st.session_state.get("sel") not in ids_prev: st.session_state.pop("sel", None)
if "sel" in st.session_state: st.session_state["sel"] = st.session_state["sel"]

def _ok(u, p, acc): return hmac.compare_digest(u.strip().lower().encode(), acc[0].lower().encode()) and hmac.compare_digest(p.encode(), acc[1].encode())
authed = st.session_state.get("auth", False); role = st.session_state.get("role", "main"); client = bool(authed) and role == "client"
upl, paste, project = None, "", "AWD West Bengal"
if client: st.markdown('<style>[data-testid=stSidebar],[data-testid=stSidebarCollapsedControl],[data-testid=collapsedControl],[data-testid=stExpandSidebarButton]{display:none !important;}</style>', unsafe_allow_html=True)
with st.sidebar:
  if not client:
    st.markdown('<div class="sb-brand">🌾 DREAM <span>dMRV</span></div><div class="sb-h">Access</div>', unsafe_allow_html=True)
    if authed: st.markdown('<div class="lg-card"><div class="lg-ic ok">✓</div><div><b>Signed in</b><span>Upload your plots below</span></div></div>', unsafe_allow_html=True)
    else:
        qk = st.session_state.get("qmode", False)
        st.markdown(f'<div class="lg-card"><div class="lg-ic">🔐</div><div><b>{"Client access" if qk else "Unlock Studio"}</b><span>{"Sign in to open the saved analyses" if qk else "Verify your contributor credentials first"}</span></div></div>', unsafe_allow_html=True)
        with st.form("login", border=False):
            em = st.text_input("Client Email" if qk else "Contributor Email", placeholder="client login" if qk else "name@organisation", key=f"em_{qk}")
            pw = st.text_input("Passcode", type="password", placeholder="••••••••", key=f"pw_{qk}")
            sub = st.form_submit_button("Open saved analyses" if qk else "Authenticate", type="primary", use_container_width=True)
        if st.button("👤 Contributor Sign-In" if qk else "⚡ Quick Demo Sign-In", use_container_width=True, key="demo", type="primary" if qk else "secondary"):
           st.session_state["qmode"] = not qk; st.rerun()
        if sub and qk and _ok(em, pw, QUICK_ACCOUNT): st.session_state.update(auth=True, role="client", ws="saved", qmode=False); st.rerun()
        elif sub and not qk and _ok(em, pw, MAIN_ACCOUNT): st.session_state.update(auth=True, role="main", ws="run", qmode=False); st.rerun()
        elif sub: st.error("Invalid client email or passcode" if qk else "Invalid email or passcode")
    upl = st.file_uploader("Plots file", type=["geojson", "json", "kml", "zip", "gpkg", "csv", "tsv", "txt", "xlsx", "xls"], key="upl", disabled=not authed,
                           help="GeoJSON / KML / SHP.zip / GPKG / CSV-TSV with wkt_geom / XLSX")
    if not authed: st.caption("🔒 Locked until you sign in")
    with st.expander("📋 Paste table instead"): paste = st.text_area("Tab-separated, with a wkt_geom column", height=90, key="paste", disabled=not authed)
    if authed: st.markdown('<div class="sb-h">Project</div>', unsafe_allow_html=True); project = st.text_input("Project", project)

if not gee_ok: print(gee_err, flush=True); st.error("The data service is unavailable right now. Please contact the administrator."); st.stop()

# ============================================================ HEADER
logo_html = f'<img src="{logo}">' if logo else "🌾"
right_html = ('<span class="chip"><i class="dot on"></i>Client view</span><a class="chip ok" href="?logout=1" target="_self">⏻ Logout</a>' if client else
              (f'<span class="chip"><i class="dot on"></i>Active</span><span class="chip">Project: {project}</span><a class="chip ok" href="?logout=1" target="_self">⏻ Logout</a>') if authed
              else '<span class="chip"><i class="dot off"></i>Inactive</span><span class="chip ok login">🔐 Login / Sign in</span>')
st.markdown('<div class="hero"><div class="strip"><span>DREAM · Digital Rice Emission Avoidance Methodology</span><span>Sentinel-1 GRD · Sentinel-2 · CHIRPS V3</span></div>'
            f'<div class="body">{logo_html}<div><h2>AWD dMRV Platform</h2><small>Farmer records vs Sentinel-1 · buffer gate · dB_wet · flowering lock · paddy baseline</small></div><div class="sp"></div>{right_html}</div></div>', unsafe_allow_html=True)
if not authed: components.html(LANDING, height=620, scrolling=False); st.stop()

# ============================================================ FILE (parsed once per upload) + SIDEBAR 2 (parameters)
if not client and upl is None and not paste.strip() and st.session_state.get("g_sig") is not None:
    for k_ in ("pipe", "pipe_name", "BS", "B", "g_all", "g_sig", "dr_sig", "dr_default", "rg_sig", "rg_full", "rg_geom", "rg_order", "rg_cur", "rg_tbl",
               "sel", "ids", "s2", "sp", "job", "pjob", "adopted", "pjob_adopted", "job_seen", "pjob_seen", "last_click"):
        st.session_state.pop(k_, None)
    st.rerun()
gdf_all, _sig, cols = None, None, []
if upl is not None or paste.strip():
    _sig = (upl.name, upl.size) if upl is not None else ("paste", hashlib.md5(paste.encode()).hexdigest())
    try:
        if st.session_state.get("g_sig") != _sig:
            with st.spinner("Reading plots…"):
                st.session_state["g_all"] = load_vector(upl.name if upl is not None else "", upl.getvalue() if upl is not None else b"", paste)
            st.session_state["g_sig"] = _sig
        gdf_all = st.session_state["g_all"]
    except Exception as e: st.error(f"Could not read the plots: {e}")
if gdf_all is not None:
    cols = [c for c in gdf_all.columns if c != "geometry"]
    if st.session_state.get("dr_sig") != _sig:
        st.session_state["dr_default"] = auto_range(gdf_all, cols); st.session_state["dr_sig"] = _sig; st.session_state["n_rows_w"] = min(10, len(gdf_all))
    st.session_state["n_rows_w"] = int(min(max(st.session_state.get("n_rows_w", 1), 1), max(len(gdf_all), 1)))

cur = STORE["jobs"].get(st.session_state.get("job")); job_running = bool(cur and cur["status"] == "running")
run, Qlive, PP = False, None, None
with st.sidebar:
    if client: pass
    elif gdf_all is None:
        st.markdown('<div class="sb-h">Parameters</div>', unsafe_allow_html=True); st.caption("Upload plots above to set the analysis parameters.")
    else:
        with st.form("params"):
            with st.expander("🗂 Column mapping", expanded=True):
                def pick(label, guess, optional=False):
                    opts = ([None] if optional else []) + cols
                    return st.selectbox(label, opts, index=next((i for i, c in enumerate(opts) if c and guess in c.lower() and "iso" not in c.lower()), 0))
                c_id = pick("Plot ID", "name"); c_fm = pick("Farmer", "farmer_name", True); c_sw = pick("Sowing date", "sowing", True); c_tr = pick("Transplanting date", "transplant")
                c_pp = pick("Pipe installation", "pipe", True); c_a1 = pick("Aeration 1", "aeration_1", True); c_a2 = pick("Aeration 2", "aeration_2", True)
            with st.expander("📅 Date range", expanded=True):
                dr = st.date_input("From – To (used everywhere: S1, rain, graphs, ranges)", st.session_state["dr_default"], key=f"dr_{abs(hash(_sig))}",
                                   help="Pre-filled from the dates in your file. Change it freely, then press Run analysis.")
            with st.expander("🛰 Sentinel-1 settings"):
                orbit = st.selectbox("Orbit", ["DESCENDING", "ASCENDING", "BOTH"], index=2); buffer_m = st.number_input("Edge buffer (m)", 0, 30, 10)
                det = st.radio("Detection band (drying)", ["VV", "VH", "VV+VH"], horizontal=True)
                w0, w1 = st.slider("dB_wet search window (days after anchor date)", 0, 90, (0, 30))
                delta = st.number_input("Delta above dB_wet (dB)", 0.5, 8.0, 3.0, 0.5); tol = st.number_input("Match tolerance ± days", 1, 15, 6)
            with st.expander("🌧 Rainfall classes"):
                rain_mod = st.number_input("Moderate rain from (mm/day)", 1, 50, 10); rain_thr = st.number_input("Heavy rain / gap-fill rain event (mm/day)", 5, 150, 20)
                rain_mod = min(rain_mod, rain_thr)
            cl_mode = "Auto"; cl_col = c_id; cl_micro = True
            with st.expander("🌱 Agronomy"):
                anchor_mode = st.radio("Anchor date (dB_wet window & flowering lock)", ["Sowing", "Transplanting"], horizontal=True)
                lock_on = st.toggle("Apply flowering-lock rule", False); heading = st.number_input("Days to heading", 30, 150, 75)
                cycle = st.number_input("Monitoring window (days after anchor)", 40, 200, 120)
            with st.expander("♻ CH4 factors (editable)"):
                ef = st.number_input("Baseline EF (kg CH4/ha/day)", 0.1, 10.0, 1.3); sf = st.number_input("AWD scaling factor", 0.1, 1.0, 0.52)
                gwp = st.number_input("GWP CH4", 20, 40, 28)
                unc = st.number_input("Uncertainty deduction (%)", 0, 50, 15, help="Track 1 default 15%; 20% if ground-truth accuracy < 80%")
            run = st.form_submit_button("▶ Run analysis", type="primary", use_container_width=True, disabled=job_running)
        st.markdown('<div class="sb-h">Paddy identification</div>', unsafe_allow_html=True)
        N = lambda l, a, b, v, s=None, h=None: st.number_input(l, a, b, v, s, help=h, key="pp_" + l)
        with st.expander("🗓 Season windows (month numbers)"):
            c1_, c2_ = st.columns(2); ks, ke = c1_.number_input("Kharif from", 1, 12, 6, key="pp_ks"), c2_.number_input("Kharif to", 1, 12, 11, key="pp_ke")
            rs, re_ = c1_.number_input("Rabi from", 1, 12, 12, key="pp_rs"), c2_.number_input("Rabi to", 1, 12, 5, key="pp_re")
            _ty = dt.date.today().year
            eyr = st.number_input("Up to year (last season's year)", 2017, _ty, min(2025, _ty), key=f"pp_ey_{abs(hash(_sig))}", help="e.g. 2025 with 5 years = 2021 … 2025")
            yrs = st.number_input("Years of history", 1, 10, 5, key="pp_yrs", help="2 = last 2 years up to that year, 5 = last 5 years")
            elig = st.number_input("Eligible if paddy in at least … % of the years", 40, 100, 60, 5, key="pp_elig", help="60% = 3 of 5 years. Rounded up, so it scales with the number of years")
        with st.expander("📡 Sentinel-1 pixel rule"):
            PP = dict(flood_db=N("Flood: VV below (dB)", -30.0, -5.0, -16.0, 0.5), flood_days=N("Flood/trough searched in first N days", 10, 120, 75),
                      rise=N("Growth: VH rise trough → peak (dB)", 1.0, 12.0, 4.0, 0.5, "Good paddy rises 5-10 dB; 4 keeps a safety margin"),
                      min_days=N("Peak at least N days after trough", 10, 90, 30), max_days=N("Peak at most N days after trough", 60, 200, 130),
                      drop=N("Harvest: VH fall at end (dB)", 0.5, 10.0, 2.0, 0.5), min_obs=N("Min S1 passes per season", 3, 30, 8))
        with st.expander("🛰 Sentinel-2 (clear images only)"):
            PP["cs_min"] = N("Cloud Score+ clear threshold", 0.3, 0.9, 0.6, 0.05, "Higher = stricter. 0.5-0.65 is typical.")
            PP["use_ndvi"] = st.checkbox("Use NDVI peak test", False, key="pp_un", help="Also require an NDVI peak at the right time after the radar trough. Neutral if fewer than 3 clear scenes.")
            PP["ndvi_min"] = N("NDVI peak ≥", 0.3, 0.95, 0.55, 0.05)
            PP["use_lswi"] = st.checkbox("Use LSWI flood test", False, key="pp_ul", help="Optical flood check (LSWI + 0.05 ≥ NDVI) combined with the radar flood test. Neutral if no clear early scene.")
            PP["s2_info"] = st.checkbox("Also compute NDVI peak for display (slower)", False, key="pp_si", help="Off = fastest. The verdict never depends on it unless 'Use NDVI peak test' or 'Use LSWI flood test' is on (those compute Sentinel-2 automatically). Tick this only if you want the NDVI-peak figures in the heatmap tooltip and metric.")
        PP.update(scale=10, ks=ks, ke=ke, rs=rs, re=re_, years=int(yrs), end_year=int(eyr), paddy_pct=40, weak_pct=20, workers=32, elig_pct=int(elig))
if gdf_all is not None:
    Qlive = dict(c_id=c_id, c_fm=c_fm, c_sw=c_sw, c_tr=c_tr, c_pp=c_pp, c_a1=c_a1, c_a2=c_a2, orbit=orbit, buffer_m=buffer_m, det=det, w0=w0, w1=w1, delta=delta, tol=tol,
                 rain_mod=rain_mod, rain_thr=rain_thr, cl_mode=cl_mode, cl_col=cl_col if cl_mode == "By column" else None, cl_micro=bool(cl_micro) and cl_mode == "Auto",
                 anchor_mode=anchor_mode, lock_on=lock_on, heading=heading, cycle=cycle, ef=ef, sf=sf, gwp=gwp, unc=unc, n_rows=int(st.session_state["n_rows_w"]),
                 dr=(dr[0], dr[1]) if isinstance(dr, (tuple, list)) and len(dr) == 2 else None)
    if run and not job_running:
        st.session_state["job"] = start_job(gdf_all.head(Qlive["n_rows"]).reset_index(drop=True), Qlive)
        cur = STORE["jobs"][st.session_state["job"]]; job_running = True

if cur and cur["status"] == "done" and st.session_state.get("adopted") != cur["id"]:
    st.session_state["pipe"] = cur["result"]; st.session_state["adopted"] = cur["id"]; st.session_state["pipe_name"] = ""; st.session_state.pop("sel", None)
if cur:
    if cur["status"] == "running": job_bar(cur["id"])
    elif cur["status"] == "error" and st.session_state.get("job_seen") != cur["id"]:
        st.error(f"Analysis stopped: {safe(cur['err'])}"); st.session_state["job_seen"] = cur["id"]
    elif cur["status"] == "cancelled" and st.session_state.get("job_seen") != cur["id"]:
        st.info("Analysis cancelled."); st.session_state["job_seen"] = cur["id"]

pj = STORE["jobs"].get(st.session_state.get("pjob"))
if pj and pj["status"] == "done" and st.session_state.get("pjob_adopted") != pj["id"]:
    _r = pj["result"]; st.session_state.setdefault("BS", {})[_r.get("season", "Kharif")] = _r; st.session_state["pjob_adopted"] = pj["id"]
if pj:
    if pj["status"] == "running": job_bar(pj["id"])
    elif pj["status"] == "error" and st.session_state.get("pjob_seen") != pj["id"]: st.error(f"Paddy check stopped: {safe(pj['err'])}"); st.session_state["pjob_seen"] = pj["id"]
    elif pj["status"] == "cancelled" and st.session_state.get("pjob_seen") != pj["id"]: st.info("Paddy check cancelled."); st.session_state["pjob_seen"] = pj["id"]
PIPE = st.session_state.get("pipe"); HAS = bool(PIPE) and "rep" in PIPE
_Bd = {k: v for k, v in (st.session_state.get("BS") or {}).items() if v and v.get("res") is not None}; HAS_P = bool(_Bd)

# ============================================================ NAV BAR
st.session_state.setdefault("ws", "run"); st.session_state.setdefault("page", "Spatial Audit"); ws = st.session_state["ws"]
def _ws(w): st.session_state["ws"] = w
def _tab(k): st.session_state.update(page=k, ws="run")
with st.container(key="nav"):
    bc = st.columns([1.35] * len(NAV) + [0.8, 1.25], vertical_alignment="center")
    for c_, (lab, key_) in zip(bc, NAV):
        c_.button(lab, key=f"nav_{key_}", type="primary" if (ws == "run" and st.session_state["page"] == key_) else "secondary", use_container_width=True, on_click=_tab, args=(key_,))
    with bc[len(NAV)]:
        with st.container(key="arrows"):
            a_l, a_r = st.columns(2)
            a_l.button("◀", key="ws_l", on_click=_ws, args=("run",), disabled=ws == "run", use_container_width=True, help="Back to the analysis")
            a_r.button("▶", key="ws_r", on_click=_ws, args=("saved",), disabled=ws == "saved", use_container_width=True, help="Open saved analyses")
    with bc[len(NAV) + 1]:
        with st.container(key="savebox"):
            if client: pass
            elif HAS or HAS_P:
                with st.popover("💾 Save analysis", use_container_width=True):
                    uid = (PIPE or {}).get("uid", "x") if HAS else "paddy"
                    nm = st.text_input("Name", value=st.session_state.get("pipe_name") or (f"{project} · {PIPE['w_start']} → {PIPE['w_end']}" if HAS else f"{project} · paddy check"), key=f"save_name_{uid}")
                    st.caption("Includes: " + " · ".join(x for x, ok_ in (("AWD analysis", HAS), ("Paddy identification", HAS_P)) if ok_))
                    if not hf_token(): st.warning("Saving is not set up on this server.")
                    if st.button("Save analysis", type="primary", key=f"save_go_{uid}", use_container_width=True, disabled=not hf_token()):
                        try:
                            with st.spinner("Saving…"): save_analysis(PIPE if HAS else None, _Bd if HAS_P else None, nm.strip() or "Analysis", project)
                            st.success("Saved ✓")
                        except Exception as e: st.error(f"Save failed: {safe(e)}")
            else: st.button("💾 Save analysis", key="save_off", disabled=True, use_container_width=True, help="Run an analysis or a paddy check first")
st.write("")

page = st.session_state["page"]
_wipe = [st.empty() for _ in range(100 if (ws == "saved" or page == "Paddy") else 60)]
if ws == "saved":
    with _wipe[0].container(), st.container(key="savedws"): saved_workspace()
    st.stop()
if page == "Paddy":
    with _wipe[0].container(): paddy_page(gdf_all, Qlive, PP)
    st.stop()
if not HAS and gdf_all is None:
    st.info("This saved analysis has no AWD results. Open the Paddy Identification tab." if HAS_P else "Upload your plots in the side panel to begin.")
    st.stop()

HIDE = page in ("Ground truth", "Satellite Path")
n_rows = Qlive["n_rows"] if Qlive else 0
if not HIDE:
    cl_slot, rj_slot, sel_slot, nrow_slot = st.columns([1.3, 1.3, 1.3, 1.5], vertical_alignment="bottom")
    if gdf_all is not None:
        n_rows = int(nrow_slot.number_input(f"Plots to audit (file has {len(gdf_all)})", 1, max(len(gdf_all), 1), key="n_rows_w", help="Applies the next time you press ▶ Run analysis."))

if not HAS:
    if PIPE and PIPE.get("err"): st.error(PIPE["err"])
    if PIPE and PIPE.get("s1_empty"):
        Q0 = PIPE["Q"]
        st.warning(f"No Sentinel-1 data came back. Plots passing the −{Q0['buffer_m']} m gate: {PIPE['n_gate']}. Window: {PIPE['w_start']} → {PIPE['w_end']}, orbit: {Q0['orbit']}. Try Orbit = BOTH, a smaller edge buffer, or a wider date range.")
    pv = preview_gdf(gdf_all, Qlive["c_id"], n_rows)
    if page == "Satellite Path": satellite_page(pv, pv.lat_c.mean(), pv.lon_c.mean())
    elif page == "Spatial Audit": preview_map(pv)
    elif page == "Export": ranges_section(gdf_all)
    else: st.info("This tab fills in when the analysis finishes." if job_running else "Press ▶ Run analysis in the side panel first.")
    st.stop()

# ---- results available
Q = PIPE["Q"]; UID = PIPE.get("uid", "x")
orbit, buffer_m, det, w0, w1, delta, tol = Q["orbit"], Q["buffer_m"], Q["det"], Q["w0"], Q["w1"], Q["delta"], Q["tol"]
rain_thr, rain_mod, cl_mode, anchor_mode, lock_on = Q["rain_thr"], Q.get("rain_mod", min(10, Q["rain_thr"])), Q["cl_mode"], Q["anchor_mode"], Q["lock_on"]
heading, cycle, ef, sf, gwp, unc = Q["heading"], Q["cycle"], Q["ef"], Q["sf"], Q["gwp"], Q["unc"]
gdf, gdf_plots, cl_info, utm = PIPE["gdf"], PIPE["gdf_plots"], PIPE["cl_info"], PIPE["utm"]
rain_cells, cell_of = PIPE["rain_cells"], PIPE["cell_of"]
def rain_for(pid): return rain_cells.get(cell_of.get(pid), pd.DataFrame(columns=["date", "rain"]))
w_start, w_end = PIPE["w_start"], PIPE["w_end"]; XR = [str(w_start), str(w_end + dt.timedelta(days=1))]
st.caption(f"📅 Date range in use: **{w_start} → {w_end}**" + (f"  ·  📂 Showing saved analysis: **{st.session_state['pipe_name']}**" if st.session_state.get("pipe_name") else ""))
if PIPE.get("rain_err"): st.caption("Rainfall data unavailable for this run.")
res, rep = PIPE["res"], PIPE["rep"]; st.session_state["ids"] = rep.Plot_ID.tolist()
if HIDE: sel = st.session_state.get("sel", rep.Plot_ID.iloc[0])
else:
    with sel_slot: sel = st.selectbox("Inspect plot", rep.Plot_ID.tolist(), key="sel")
if page == "Spatial Audit":
    _rej = gdf[gdf.gate == "REJECTED"]
    if not cl_info.empty:
        with cl_slot.popover(f"🧩 {len(cl_info)} clusters", use_container_width=True):
            st.caption("Cluster Polygons formed from small plots")
            st.dataframe(cl_info.head(300), use_container_width=True, height=300)
            if (cl_info.Max_date_spread_days > tol).any(): st.warning("Some clusters have members whose dates differ by more than the match tolerance; the cluster uses the median date.")
            _cl = gdf[gdf.n_members > 1]; d1, d2 = st.columns(2)
            d1.download_button("⬇ CSV", cl_info.to_csv(index=False), "DREAM_clusters.csv", "text/csv", use_container_width=True, key="dl_cl_csv")
            d2.download_button("⬇ GeoJSON", gj_bytes(_cl[["pid", "members", "n_members", "area_ha", "core_m2", "date_spread", "geometry"]]), "DREAM_clusters.geojson", "application/geo+json", use_container_width=True, key="dl_cl_gj")
    if len(_rej):
        with rj_slot.popover(f"⚠ {len(_rej)} rejected", use_container_width=True):
            st.caption(f"No core pixel after the −{buffer_m} m buffer and no neighbour to cluster with:")
            st.text(", ".join(_rej.pid.head(60)) + (f" … +{len(_rej) - 60} more" if len(_rej) > 60 else ""))
            _rj = _rej.drop(columns=[c for c in ("lon_c", "lat_c") if c in _rej.columns]); d1, d2 = st.columns(2)
            d1.download_button("⬇ CSV", pd.DataFrame(_rj.drop(columns="geometry")).to_csv(index=False), "DREAM_rejected_plots.csv", "text/csv", use_container_width=True, key="dl_rj_csv")
            d2.download_button("⬇ GeoJSON", gj_bytes(_rj), "DREAM_rejected_plots.geojson", "application/geo+json", use_container_width=True, key="dl_rj_gj")
r = rep[rep.Plot_ID == sel].iloc[0]; g = gdf[gdf.pid == sel].iloc[0]; R = res[sel]; ts = R["ts"]

# ============================================================ KPIs / CHART HELPERS
n_valid = int((rep.Status == "VALID").sum()); tot_base = rep.Baseline_kgCH4.sum(); pct = 100 * rep.Avoided_kgCH4.sum() / tot_base if tot_base else 0
evs = [e for x in res.values() for e in x["ev"]]; conf = 100 * sum(e["verdict"] == "CONFIRMED" for e in evs) / len(evs) if evs else 0
cards = [("🌿", "#E3F7EC", f"{pct:.1f}%", "CH4 avoided vs baseline"), ("☁️", "#E3F0FF", f"{rep.Net_tCO2e.sum():,.2f}", f"tCO2e avoided (net of {unc}%)"),
         ("✅", "#E8F7E3", f"{n_valid} / {len(rep)}", "Plots valid"), ("🛰", "#FFF1D6", f"{conf:.0f}%", "Farmer aerations confirmed by S1"),
         ("📐", "#EDE7FF", f"{rep.Core_ha.sum():,.2f} ha", "Core area audited")]
COL = {"VV": "#2F80ED", "VH": "#0FB5A6", "VV+VH": "#C026D3"}
BANDS = {"VV": ["VV"], "VH": ["VH"], "VV & VH lines": ["VV", "VH"], "VV+VH combined": ["VV+VH"]}

def marks_on(fig):
    for i, (lab, d, c) in enumerate([("🌾 Sowing", g.sow, "#8B5E34"), ("🌱 Transplant", g.trans, "#16A34A"), ("🔧 Pipe", g.pipe_dt, "#64748B"),
                                     ("💧 AE1 (farmer)", g.ae1, "#F97316"), ("💧 AE2 (farmer)", g.ae2, "#F97316")]):
        if pd.isna(d): continue
        fig.add_shape(type="line", x0=d, x1=d, y0=0, y1=1, xref="x", yref="paper", line=dict(color=c, width=2, dash="dot"))
        fig.add_annotation(x=d, y=1.01 + 0.085 * (i % 2), yref="paper", yanchor="bottom", text=f"<b>{lab}</b><br>{d:%d %b}", showarrow=False,
                           font=dict(size=10, color=c), bgcolor="#fff", bordercolor=c, borderwidth=1, borderpad=2)

def chart(show, rain_on=True, audited_on=True, lock_vis=True):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.2, 0.8])
    rf = rain_for(sel) if rain_on else pd.DataFrame(); rain_idx, heavy_shapes = {"lo": [], "hi": []}, []
    if not rf.empty:
        for nm, part, colr, grp in [(f"Rain < {rain_mod} mm", rf[rf.rain < rain_mod], "#9CC9F5", "lo"), (f"Rain {rain_mod}–{rain_thr} mm", rf[(rf.rain >= rain_mod) & (rf.rain < rain_thr)], "#3B8CF5", "lo"),
                                    (f"Rain ≥ {rain_thr} mm (heavy)", rf[rf.rain >= rain_thr], "#E5484D", "hi")]:
            if not part.empty: fig.add_bar(x=part.date, y=part.rain, name=nm, marker_color=colr, row=1, col=1, hovertemplate="%{y:.1f} mm"); rain_idx[grp].append(len(fig.data) - 1)
        fig.add_hline(y=rain_mod, row=1, col=1, line=dict(color="#3B8CF5", dash="dot", width=1), annotation_text=f"{rain_mod} mm", annotation_position="top left", annotation_font_size=9)
        fig.add_hline(y=rain_thr, row=1, col=1, line=dict(color="#E5484D", dash="dot", width=1), annotation_text=f"{rain_thr} mm", annotation_position="top left", annotation_font_size=9)
        heavy = rf[rf.rain >= rain_thr]
        if not heavy.empty:
            fig.add_scatter(x=heavy.date, y=heavy.rain, mode="markers+text", showlegend=False, row=1, col=1, text=[f"⛈ {v:.0f} mm" for v in heavy.rain], textposition="bottom center",
                            textfont=dict(size=10, color="#C53030"), marker=dict(symbol="triangle-down", size=9, color="#E5484D"), hovertemplate="%{y:.1f} mm heavy rain")
            rain_idx["hi"].append(len(fig.data) - 1)
            for d in heavy.date:
                heavy_shapes.append(len(fig.layout.shapes))
                fig.add_shape(type="rect", x0=d - pd.Timedelta(hours=12), x1=d + pd.Timedelta(hours=12), y0=0, y1=1, xref="x", yref="paper", fillcolor="#E5484D", opacity=.10, line_width=0, layer="below")
    for b in BANDS[show]:
        if ts.empty: break
        fig.add_scatter(x=ts.date, y=ts[b], name=f"{b} (dB)", mode="lines+markers", line=dict(color=COL[b], width=2.4), marker=dict(size=6), row=2, col=1, hovertemplate="%{y:.2f} dB")
        fig.add_hline(y=R["wet"][b], row=2, col=1, line=dict(color=COL[b], dash="dot", width=1.2), annotation_text=f"dB_wet {b}", annotation_position="bottom right", annotation_font_size=10)
        fig.add_hline(y=R["aer"][b], row=2, col=1, line=dict(color="#E5484D", dash="dash", width=1.2), annotation_text=f"Drying trigger {b}", annotation_position="top right", annotation_font_size=10)
        fig.add_scatter(x=[R["wet_date"][b]], y=[R["wet"][b]], mode="markers", name=f"Min {b} (dB_wet)", row=2, col=1, marker=dict(symbol="star", size=15, color="#F5A623", line=dict(color="#fff", width=1.5)))
    if not ts.empty:
        a = ts[ts.aerated]
        fig.add_scatter(x=a.date, y=a[det], mode="markers", name=f"S1 drying detected ({det})", row=2, col=1, marker=dict(symbol="diamond", size=11, color="#E5484D", line=dict(color="#fff", width=1.2)))
        if audited_on: fig.add_scatter(x=ts.date, y=ts.audited, name=f"Audited {det} (lock applied)", mode="lines", row=2, col=1, line=dict(color="#1F2937", width=1.6, dash="dash"))
        for e in R["ev"]:
            if e["obs"] is not None and e["verdict"] == "CONFIRMED" and e.get("hit"):
                fig.add_scatter(x=[e["obs"]], y=[e["val"]], mode="markers", showlegend=False, row=2, col=1, marker=dict(symbol="circle-open", size=26, color="#16A34A", line=dict(width=3)), hovertemplate=f"{e['name']} confirmed by S1")
    if not ts.empty and pd.notna(g.anchor):
        b0, b1 = g.anchor + pd.Timedelta(days=w0), g.anchor + pd.Timedelta(days=w1)
        fig.add_shape(type="rect", x0=b0, x1=b1, y0=0, y1=1, xref="x", yref="paper", fillcolor="#2F80ED", opacity=.13, line=dict(color="#2F80ED", width=1, dash="dot"), layer="below")
        fig.add_annotation(x=b0 + (b1 - b0) / 2, y=0.76, yref="paper", yanchor="top", showarrow=False, text=f"💧 Flooded-baseline window (day {w0}–{w1}) → dB_wet", font=dict(size=10, color="#1D5FD1"))
    for a_, b_, _n in R["runs"]:
        fig.add_shape(type="rect", x0=a_ - pd.Timedelta(hours=12), x1=b_ + pd.Timedelta(hours=12), y0=0, y1=0.77, xref="x", yref="paper", fillcolor="#16A34A", opacity=.13, line_width=0, layer="below")
    if R["runs"]: fig.add_scatter(x=[None], y=[None], mode="markers", name="Credited dry days (≥ 3 d)", row=2, col=1, marker=dict(symbol="square", size=11, color="rgba(22,163,74,.35)"))
    if lock_vis and pd.notna(R["ls"]):
        fig.add_shape(type="rect", x0=R["ls"], x1=R["le"], y0=0, y1=1, xref="x", yref="paper", fillcolor="#FFC857", opacity=.22, line_width=0, layer="below")
        fig.add_annotation(x=R["ls"] + (R["le"] - R["ls"]) / 2, y=0.0, yref="paper", text="🌸 Flowering lock", showarrow=False, font=dict(size=10, color="#B7791F"), yanchor="bottom")
    marks_on(fig)
    ms = dict(type="buttons", direction="right", y=1.22, yanchor="bottom", bgcolor="#fff", bordercolor="#C9D8EE", font=dict(size=11, color="#0A2342"), pad=dict(r=3, t=2, b=2))
    anchor = g.sow if pd.notna(g.sow) else (g.trans if pd.notna(g.trans) else (ts.date.min() if not ts.empty else pd.NaT)); zb = []
    if pd.notna(anchor):
        for m in (1, 2, 3):
            lo, hi = str(anchor.date()), str((anchor + pd.Timedelta(days=30 * m)).date())
            zb.append(dict(label=f"{m}m", method="relayout", args=[{"xaxis.range": [lo, hi], "xaxis2.range": [lo, hi]}]))
    zb.append(dict(label="All", method="relayout", args=[{"xaxis.range": XR, "xaxis2.range": XR}]))
    menus = [dict(ms, x=0, xanchor="left", buttons=zb, active=len(zb) - 1)]
    if rain_idx["lo"] or rain_idx["hi"]:
        n = len(fig.data)
        def vis(lo_on, hi_on):
            v = [True] * n
            for i in rain_idx["lo"]: v[i] = lo_on
            for i in rain_idx["hi"]: v[i] = hi_on
            return [{"visible": v}, {f"shapes[{k}].visible": hi_on for k in heavy_shapes}]
        menus.append(dict(ms, x=1, xanchor="right", active=0, buttons=[dict(label="All rain", method="update", args=vis(True, True)),
                          dict(label=f"< {rain_thr} mm", method="update", args=vis(True, False)), dict(label=f"≥ {rain_thr} mm", method="update", args=vis(False, True))]))
    fig.add_annotation(x=0, y=1.29, xref="paper", yref="paper", xanchor="left", yanchor="bottom", showarrow=False, text="📅 Zoom from sowing date", font=dict(size=10, color="#6B84A3"))
    fig.add_annotation(x=1, y=1.29, xref="paper", yref="paper", xanchor="right", yanchor="bottom", showarrow=False, text="🌧 Rainfall filter", font=dict(size=10, color="#6B84A3"))
    fig.update_layout(template="plotly_white", height=720, hovermode="x unified", paper_bgcolor="#fff", plot_bgcolor="#fff", margin=dict(l=10, r=10, t=150, b=150),
                      legend=dict(orientation="h", yanchor="top", y=-0.3, x=0, font_size=11), xaxis2=dict(rangeslider=dict(visible=True, thickness=0.05, range=XR)), updatemenus=menus)
    fig.update_xaxes(range=XR); rmax = float(rf.rain.max()) if not rf.empty else 0.0
    fig.update_yaxes(title_text="Rain (mm)", range=[max(rmax, rain_thr) * 1.5, 0], row=1, col=1, showgrid=False)
    fig.update_yaxes(title_text="Backscatter (dB)", row=2, col=1, gridcolor="#EEF3FA")
    return fig

def badge(v):
    m = {"VALID": "b-ok", "CONFIRMED": "b-ok", "PARTIAL": "b-warn", "NOT_CONFIRMED": "b-warn", "DRY_NOT_CREDITED": "b-warn", "NO_PASS": "b-gray", "LOCK_VIOLATION": "b-bad",
         "NO_AERATION": "b-warn", "NO_DATA": "b-gray", "REJECTED_SMALL": "b-bad"}
    return f'<span class="badge {m.get(v, "b-gray")}">{v.replace("_", " ")}</span>'

def event_cards():
    if not R["ev"] and not R["extra"]: st.caption("No farmer aeration dates mapped for this plot."); return
    cs = st.columns(max(len(R["ev"]) + (1 if R["extra"] else 0), 1))
    for c, e in zip(cs, R["ev"]):
        colr = {"CONFIRMED": "#16A34A", "NOT_CONFIRMED": "#F5A623", "DRY_NOT_CREDITED": "#F5A623", "NO_PASS": "#94A3B8"}[e["verdict"]]
        if e["verdict"] == "CONFIRMED" and not e.get("hit"): msg = "Dry days credited around this date from the gap-filling rule (A 2.3.6), at least 3 consecutive days"
        elif e["verdict"] == "DRY_NOT_CREDITED": msg = f"S1 saw a dry pass on {e['obs']:%d %b}, but it did not reach 3 consecutive creditable days (single pass, rain gap, or lock)"
        elif e["verdict"] == "CONFIRMED": msg = f"S1 saw drying on <b>{e['obs']:%d %b}</b> ({abs((e['obs'] - e['date']).days)} d from report) · {det} {e['val']:.1f} dB ≥ trigger"
        elif e["verdict"] == "NOT_CONFIRMED": msg = f"Nearest S1 pass {e['obs']:%d %b}: {det} {e['val']:.1f} dB stayed below the {R['aer'][det]:.1f} dB trigger → field still wet"
        else: msg = f"No Sentinel-1 pass within ±{tol} days"
        if pd.notna(R["ls"]) and R["ls"] <= e["date"] <= R["le"]: msg += "<br>⚠️ <b>Reported inside the flowering lock window</b> (field must stay flooded)"
        c.markdown(f'<div class="ev" style="--c:{colr}"><b>{e["name"]}: farmer reported {e["date"]:%d %b %Y}</b> {badge(e["verdict"])}<div class="m">{msg}</div></div>', unsafe_allow_html=True)
    if R["extra"]:
        cs[-1].markdown('<div class="ev" style="--c:#E5484D"><b>Satellite-only drying</b><div class="m">S1 detected drying on ' + ", ".join(f"{d:%d %b}" for d in R["extra"]) + " with no matching farmer record.</div></div>", unsafe_allow_html=True)

@st.fragment
def chart_block():
    st.markdown("#### 📈 Farmer actions vs Sentinel-1 · rainfall on top, backscatter below")
    a, b, c, d = st.columns([2.6, 1, 1, 1])
    show = a.radio("Show band", list(BANDS), horizontal=True, key="bmain"); rain_on = b.toggle("CHIRPS rain", True, key="rmain")
    aud_on = c.toggle("Audited signal", False, key="amain"); lock_vis = d.toggle("Lock window", False, key="lmain")
    show_plot(lambda: chart(show, rain_on, aud_on, lock_vis), 720, "main", ck=("main", UID, sel, show, rain_on, aud_on, lock_vis, rain_mod, rain_thr))

def method_panel():
    n_pass = int((rep.Gate == "PASSED").sum())
    items = [("A 2.3.2", "GRD pre-processing", f"Sentinel-1 GRD · IW · VV+VH · orbit {orbit} · multi-temporal ratio + 3×3 boxcar speckle filter"),
             ("A 2.3.3", "Core-zone buffer gate", f"−{buffer_m} m inner buffer · {n_pass}/{len(rep)} plots pass"),
             ("A 2.3.4", "Flooded baseline (dB_wet)", f"minimum {det} in days {w0}–{w1} after the {anchor_mode.lower()} date"),
             ("A 2.3.5", "Aeration trigger", f"dB_wet + {delta} dB · matched to farmer dates ±{tol} d"),
             ("A 2.4", "Flowering lock", (f"{anchor_mode.lower()} + {heading} d ± 10 d · always flooded" if lock_on else "rule switched off")),
             ("A 2.3.6–7", "Gap-filling & 3-day rule", f"wet→dry from midpoint · dry→dry unless ≥{rain_thr} mm rain · credit only ≥3 consecutive dry days"),
             ("A 2.3.3b", "Cluster polygons", f"mode {cl_mode} · {len(cl_info)} cluster(s) formed"),
             ("Rain", "CHIRPS V3 daily", f"plot-centroid sample · classes <{rain_mod} / {rain_mod}–{rain_thr} / ≥{rain_thr} mm/day")]
    st.markdown('<div class="card"><h4>📘 Methodology &amp; compliance</h4>' + "".join(f'<div class="row"><span>{a} · {b}</span><span style="text-align:right;max-width:70%">{c}</span></div>' for a, b, c in items) + '</div>', unsafe_allow_html=True)
    params = dict(buffer_m=buffer_m, orbit=orbit, detection_band=det, dB_wet_window_days=[w0, w1], delta_dB=delta, tolerance_days=tol, days_to_heading=heading, anchor=anchor_mode,
                  cluster_mode=cl_mode, uncertainty_pct=unc, flowering_lock=lock_on, monitoring_days=cycle, moderate_rain_mm=rain_mod, heavy_rain_mm=rain_thr, ef=ef,
                  scaling_factor=sf, gwp=gwp, window=[str(w_start), str(w_end)], plots_audited=len(rep))
    st.download_button("⬇ Methodology parameters (JSON)", json.dumps(params, indent=2), "DREAM_parameters.json")

# ============================================================ PAGES
_slots = {p: st.empty() for p in ("Spatial Audit", "Export", "Multispectral Analysis", "Ground truth", "Satellite Path")}
for _p, _s in _slots.items():
    if _p != page: _s.empty()
with _slots[page].container():
    if page == "Spatial Audit":
        left, right = st.columns([1.7, 1])
        with left:
            c = g.geometry.centroid
            m = folium.Map([c.y, c.x], zoom_start=17, tiles=None); esri(m); MousePosition().add_to(m)
            sc = {"VALID": "#22C55E", "LOCK_VIOLATION": "#EF4444", "PARTIAL": "#F59E0B", "NOT_CONFIRMED": "#F59E0B"}; near = gdf
            if len(gdf) > 100:
                near = gdf.iloc[np.argsort(((gdf["lon_c"] - g["lon_c"]) ** 2 + (gdf["lat_c"] - g["lat_c"]) ** 2).to_numpy())[:100]]
                st.caption(f"Map shows the 100 plots nearest to the selected one (of {len(gdf):,}).")
            gj = near[["pid", "geometry"]].merge(rep[["Plot_ID", "Status"]], left_on="pid", right_on="Plot_ID")
            folium.GeoJson(gj, name="Plots (status colour)", style_function=lambda f: {"color": sc.get(f["properties"]["Status"], "#94A3B8"), "weight": 2, "fillOpacity": .08},
                           tooltip=folium.GeoJsonTooltip(["pid", "Status"])).add_to(m)
            folium.GeoJson(g.geometry.__geo_interface__, name="Selected raw boundary", style_function=lambda f: {"color": "red", "fillOpacity": 0, "weight": 3}).add_to(m)
            if g.n_members > 1:
                folium.GeoJson(gdf_plots[gdf_plots.pid.isin(str(g.members).split(", "))][["pid", "geometry"]], name="Cluster member plots",
                               style_function=lambda f: {"color": "#F59E0B", "weight": 2, "fillOpacity": .15}, tooltip=folium.GeoJsonTooltip(["pid"])).add_to(m)
            cb = gpd.GeoSeries(g.geometry, crs=4326).to_crs(utm).buffer(-buffer_m).to_crs(4326)
            if not cb.iloc[0].is_empty:
                folium.GeoJson(cb.__geo_interface__, name=f"Buffered core (-{buffer_m} m)", style_function=lambda f: {"color": "cyan", "weight": 3, "fillOpacity": .15}).add_to(m)
            folium.LayerControl().add_to(m)
            out = st_folium(m, height=420, use_container_width=True, returned_objects=["last_active_drawing"])
            pid_ = (((out or {}).get("last_active_drawing") or {}).get("properties") or {}).get("pid")
            if pid_ and pid_ != sel and pid_ != st.session_state.get("last_click"):
                st.session_state["last_click"] = pid_; st.session_state["pending"] = pid_; st.rerun()
        with right:
            f = lambda d: d.strftime("%d %b %Y") if pd.notna(d) else "—"
            nm = lambda x: f"{x:.2f} dB" if pd.notna(x) else "—"
            st.markdown('<div class="card" style="min-height:455px"><h4>🔍 Plot Audit Inspector</h4>' + "".join(f'<div class="row"><span>{a}</span><span>{b}</span></div>' for a, b in [
                ("Plot ID", sel), ("Farmer", r.Farmer), ("Gate", f"{r.Gate} (−{buffer_m} m)"), ("Core area", f"{r.Core_ha} ha"), ("Sowing", f(g.sow)), ("Transplant", f(g.trans)), ("Pipe installed", f(g.pipe_dt)),
                (f"dB_wet ({det})", nm(R['wet'].get(det))), ("Min reached on", f(R['wet_date'].get(det))), (f"Drying trigger (+{delta} dB)", nm(R['aer'].get(det))),
                ("Flowering lock", f"{R['ls']:%d %b} – {R['le']:%d %b}" if pd.notna(R['ls']) else "—"), ("S1 observations", R["n_obs"]), ("Lock violations", R["lock_hits"]),
                ("Credited dry days", f"{R['dry_days']} in {R['dry_events']} event(s)"), ("Anchor date", f(g.anchor)),
                ("Unit", "Cluster of " + str(int(g.n_members)) + " plots" if g.n_members > 1 else "Single plot")]) + f'<div style="margin-top:10px">Status: {badge(R["status"])}</div></div>', unsafe_allow_html=True)
        chart_block()
        st.markdown("#### 🧾 Verification: did the satellite see what the farmer reported?")
        event_cards(); st.write(""); method_panel()

    elif page == "Export":
        kpi_row(cards); st.write("")
        top = rep.sort_values("Net_tCO2e", ascending=False).head(TOPN)
        st.caption(f"📊 Charts show the top {len(top)} of {len(rep):,} plots by net tCO₂e. KPIs, the table and exports cover all plots.")
        a, b = st.columns([2, 1])
        with a:
            def _stack():
                fig = go.Figure()
                fig.add_bar(x=top.Plot_ID, y=top.Avoided_kgCH4, name="CH4 avoided (kg)", marker_color="#16A34A")
                fig.add_bar(x=top.Plot_ID, y=top.Baseline_kgCH4 - top.Avoided_kgCH4, name="Remaining emission (kg)", marker_color="#9CC9F5")
                fig.update_layout(template="plotly_white", barmode="stack", height=380, title=f"Baseline CH4, top {len(top)} plots: avoided vs remaining (kg)", margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2))
                fig.update_xaxes(type="category"); return fig
            show_plot(_stack, 380, "stack", ck=("stack", UID))
        with b:
            def _pie():
                cnt = rep.Status.value_counts(); pie = go.Figure(go.Pie(labels=cnt.index, values=cnt.values, hole=.55))
                pie.update_layout(template="plotly_white", height=380, title="Plot status (all plots)", margin=dict(l=10, r=10, t=40, b=10)); return pie
            show_plot(_pie, 380, "pie", ck=("pie", UID))
        def _net():
            net = go.Figure(go.Bar(x=top.Plot_ID, y=top.Net_tCO2e, marker_color="#2F80ED"))
            net.update_layout(template="plotly_white", height=300, title=f"Net tCO2e, top {len(top)} plots (after {unc}% deduction)", margin=dict(l=10, r=10, t=40, b=10)); net.update_xaxes(type="category"); return net
        show_plot(_net, 300, "net", ck=("net", UID))
        st.caption("Estimate = EF × window days × core ha × (1 − scaling factor), VALID plots only. Replace factors with your approved methodology values.")
        st.dataframe(rep.head(500), use_container_width=True)
        if len(rep) > 500: st.caption(f"Table shows the first 500 of {len(rep):,} rows. The exports below contain every row.")
        st.markdown("##### ⬇ Export audit results"); X = PIPE.get("exp")
        if X is None:
            if st.button("⚙ Prepare KML / GeoJSON / Shapefile exports", key="prep_exp", help="Built on demand so the analysis itself finishes faster. CSV is always ready."):
                with st.spinner("Building exports…"): PIPE["exp"] = make_exports(gdf, rep)
                st.rerun()
            X = {"csv": rep.to_csv(index=False).encode(), "kml": None, "geojson": None, "shp": None}
        for col, (lab, k, fn, mime) in zip(st.columns(4), [("CSV", "csv", "DREAM_audit.csv", "text/csv"), ("KML", "kml", "DREAM_audit.kml", "application/vnd.google-earth.kml+xml"),
                                                            ("GeoJSON", "geojson", "DREAM_audit.geojson", "application/geo+json"), ("Shapefile (zip)", "shp", "DREAM_audit_shp.zip", "application/zip")]):
            col.download_button(f"⬇ {lab}", X[k] or b"", fn, mime, use_container_width=True, disabled=X[k] is None, key=f"dl_{k}")

    elif page == "Multispectral Analysis":
        INFO = {"NDVI": ("Greenness / crop vigour. The peak is roughly the heading stage.", "#16A34A"), "NDMI": ("Canopy moisture (NIR vs SWIR). Falls when the crop or soil dries.", "#0FB5A6"),
                "NDWI": ("Open water (green vs NIR). Above 0 usually means standing water.", "#2F80ED"), "MNDWI": ("Water and wet soil (green vs SWIR). Good in the early, open-canopy stage.", "#7C3AED"),
                "EVI": ("Greenness that does not saturate in dense canopy.", "#F59E0B"), "SAVI": ("Greenness with soil-background correction for sparse early canopy.", "#8B5E34")}
        st.markdown("#### 🛰️ Sentinel-2 multispectral analysis")
        with st.form("s2form"):
            c1, c2, c3, c4 = st.columns([2.4, 1, 1, 1])
            idxs = c1.multiselect("Indices", list(INFO), default=["NDVI", "NDMI", "NDWI"]); cloud = c2.slider("Max scene cloud %", 10, 100, 60, 5)
            minclear = c3.slider("Min clear share in plot", 0.1, 1.0, 0.5, 0.1); c4.write(""); s2_run = c4.form_submit_button("▶ Run Sentinel-2", type="primary", use_container_width=True)
        if s2_run: st.session_state["s2"] = dict(idxs=idxs, cloud=cloud, minclear=minclear)
        req = st.session_state.get("s2")
        if not req: st.info("Pick the indices and press ▶ Run Sentinel-2. It analyses the plot chosen under 'Inspect plot'.")
        else:
            cg = gpd.GeoSeries([g.geometry], crs=4326).to_crs(utm).buffer(-buffer_m).to_crs(4326).iloc[0]
            with st.spinner("Querying Sentinel-2…"):
                d2 = fetch_s2(json.dumps(mapping(g.geometry if cg.is_empty else cg)), str(w_start), str(w_end + dt.timedelta(days=1)), req["cloud"])
            d2 = d2[d2.clear >= req["minclear"]] if not d2.empty else d2
            if d2.empty: st.warning("No usable Sentinel-2 scenes for this plot and window. Raise the cloud limit or lower the clear-share limit (monsoon clouds are common).")
            else:
                use = [k for k in req["idxs"] if k in d2.columns]; pk = d2.loc[d2.NDVI.idxmax()]
                kpi_row([("🌱", "#E3F7EC", f"{pk.NDVI:.2f}", f"NDVI peak · {pk.date:%d %b}"), ("📅", "#E3F0FF", (f"{(pk.date - g.anchor).days} d" if pd.notna(g.anchor) else "—"), "Peak NDVI, days after anchor"),
                         ("💧", "#E8F7E3", f"{int((d2.MNDWI > 0).sum())} of {len(d2)}", "Scenes with MNDWI > 0 (water)"), ("🛰", "#FFF1D6", f"{len(d2)}", "Clear Sentinel-2 scenes used")])
                st.write("")
                def _s2fig():
                    f2 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.2, 0.8]); rf2 = rain_for(sel)
                    if not rf2.empty: f2.add_bar(x=rf2.date, y=rf2.rain, name="CHIRPS rain (mm/d)", row=1, col=1, hovertemplate="%{y:.1f} mm", marker_color=["#E5484D" if v >= rain_thr else "#7DB8F5" for v in rf2.rain])
                    for k in use: f2.add_scatter(x=d2.date, y=d2[k], name=k, mode="lines+markers", line=dict(color=INFO[k][1], width=2.2), marker=dict(size=7), row=2, col=1, hovertemplate="%{y:.3f}")
                    if "NDVI" in use: f2.add_scatter(x=[pk.date], y=[pk.NDVI], mode="markers", name="NDVI peak", row=2, col=1, marker=dict(symbol="star", size=15, color="#F5A623", line=dict(color="#fff", width=1.5)))
                    f2.add_hline(y=0, row=2, col=1, line=dict(color="#94A3B8", dash="dot", width=1)); marks_on(f2); rmax = float(rf2.rain.max()) if not rf2.empty else 0.0
                    f2.update_layout(template="plotly_white", height=680, hovermode="x unified", paper_bgcolor="#fff", plot_bgcolor="#fff", margin=dict(l=10, r=10, t=110, b=140),
                                     legend=dict(orientation="h", yanchor="top", y=-0.3, x=0, font_size=11), xaxis2=dict(rangeslider=dict(visible=True, thickness=0.05, range=XR)))
                    f2.update_xaxes(range=XR); f2.update_yaxes(title_text="Rain (mm)", range=[max(rmax, rain_thr) * 1.5, 0], row=1, col=1, showgrid=False)
                    f2.update_yaxes(title_text="Index value", row=2, col=1, gridcolor="#EEF3FA"); return f2
                show_plot(_s2fig, 680, "s2", ck=("s2", UID, sel, tuple(use), req["cloud"], req["minclear"], rain_thr))
                with st.expander("What do these indices tell me?"):
                    st.markdown("\n".join(f"- **{k}**: {v[0]}" for k, v in INFO.items()))
                    st.caption("Sentinel-2 is optical, so cloudy monsoon dates are removed (SCL mask) and gaps are normal. Use it to support the radar result, not to replace it.")
                st.dataframe(d2[["date"] + use + ["clear", "cloud"]].round(3), use_container_width=True)
                st.download_button("⬇ Sentinel-2 indices CSV", d2.to_csv(index=False), f"DREAM_S2_{sel}.csv")

    elif page == "Ground truth":
        st.markdown("#### 🧪 Ground-truth accuracy check (DREAM 13.4)")
        st.caption("Upload water-tube observations (Pani-pipe photos or sensor readings): one row per observation with plot ID, date and wet/dry.")
        gt = st.file_uploader("Observations (CSV / XLSX)", type=["csv", "xlsx"], key="gt")
        if gt is None: st.info("Columns needed: plot ID, date, and either text (Wet/Dry, Water visible/Soil visible) or water level in cm."); st.stop()
        gdf_in = pd.read_csv(gt, dtype=str) if gt.name.lower().endswith("csv") else pd.read_excel(gt, dtype=str)
        c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1, 1.2])
        gid, gdate, gval = c1.selectbox("Plot ID", gdf_in.columns), c2.selectbox("Date", gdf_in.columns), c3.selectbox("Observation", gdf_in.columns)
        gval2 = c4.selectbox("Water level column (optional)", [None] + list(gdf_in.columns)); kind = c5.radio("Observation type", ["Text (wet/dry)", "Water level (cm)"], horizontal=True)
        to_unit = {m.strip(): u for u, ms in zip(gdf.pid, gdf.members) for m in str(ms).split(",")}
        def num_dry(v):
            if pd.isna(v): return None
            try: return float(str(v).strip()) <= -15
            except ValueError: return None
        def gt_dry(v):
            if pd.isna(v): return None
            t = str(v).strip().lower()
            if kind.startswith("Water"):
                try: return float(t) <= -15
                except ValueError: return None
            if any(k in t for k in ("dry", "soil", "aerat", "drain")): return True
            if any(k in t for k in ("wet", "water", "flood")): return False
            return None
        def sat_dry(pid, d):
            R_ = res.get(to_unit.get(str(pid).strip(), str(pid).strip()))
            if R_ is None or R_["daily"].empty: return None
            row = R_["daily"][R_["daily"].date == d]
            return None if row.empty else bool(row.dry.iloc[0])
        t = pd.DataFrame({"Plot": gdf_in[gid], "Date": gdf_in[gdate].apply(parse_day).dt.normalize(),
                          "Ground": [a if a is not None else b for a, b in zip(gdf_in[gval].apply(gt_dry), gdf_in[gval2].apply(num_dry) if gval2 else [None] * len(gdf_in))]})
        t["Satellite"] = [sat_dry(p_, d_) for p_, d_ in zip(t.Plot, t.Date)]
        t["Match"] = [("✔" if a == b else "✘") if (a is not None and b is not None and not pd.isna(a) and not pd.isna(b)) else "—" for a, b in zip(t.Ground, t.Satellite)]
        ok = t.dropna(subset=["Ground", "Satellite"])
        if ok.empty: st.warning("No observation matched a plot/date with satellite status. Check plot IDs, dates and the audit window."); st.dataframe(t, use_container_width=True); st.stop()
        tp = int(((ok.Ground == True) & (ok.Satellite == True)).sum()); tn = int(((ok.Ground == False) & (ok.Satellite == False)).sum())
        fp = int(((ok.Ground == False) & (ok.Satellite == True)).sum()); fn = int(((ok.Ground == True) & (ok.Satellite == False)).sum()); acc = 100 * (tp + tn) / len(ok)
        m1, m2, m3 = st.columns(3)
        m1.metric("Accuracy", f"{acc:.1f}%", "pass ≥ 80%" if acc >= 80 else "below 80%", delta_color="normal" if acc >= 80 else "inverse")
        m2.metric("Matched samples", f"{len(ok)} of {len(t)}"); m3.metric("Uncertainty deduction", "15%" if acc >= 80 else "20%")
        if acc < 80: st.error("Accuracy below 80%: the draft (13.4.2.2) raises the deduction to 20% for this period and requires recalibrating the backscatter thresholds before the next season.")
        cm = go.Figure(go.Heatmap(z=[[tp, fn], [fp, tn]], x=["Satellite dry", "Satellite wet"], y=["Ground dry", "Ground wet"], text=[[tp, fn], [fp, tn]], texttemplate="%{text}", colorscale="Blues", showscale=False))
        cm.update_layout(template="plotly_white", height=300, margin=dict(l=10, r=10, t=30, b=10), title="Confusion matrix"); show_plot(cm, 300, "cm")
        _lab = lambda v: "—" if v is None or pd.isna(v) else ("Dry" if v else "Wet")
        shown = t.head(1000).copy(); shown["Date"] = shown.Date.dt.strftime("%d %b %Y"); shown["Ground"], shown["Satellite"] = shown.Ground.map(_lab), shown.Satellite.map(_lab)
        _clr = lambda v: ("background-color:#FFE4CC;color:#C2570C;font-weight:600" if v == "Dry" else "background-color:#DCEBFF;color:#1D5FD1;font-weight:600" if v == "Wet" else "")
        sty = shown.style; sty = (sty.map if hasattr(sty, "map") else sty.applymap)(_clr, subset=["Ground", "Satellite"])
        st.caption("🟧 Dry (orange) · 🟦 Wet (blue)"); st.dataframe(sty, use_container_width=True)

    elif page == "Satellite Path":
        satellite_page(gdf, gdf.lat_c.mean(), gdf.lon_c.mean())
