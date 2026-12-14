"""
Premier Insight - Aplikasi Streamlit
Halaman:
  1. Home                  : logo semua tim (klik logo -> statistik lengkap tim) + berita terbaru
  2. Statistik Tim         : profil, klasemen, form, home/away, grafik, cedera, jadwal (dari klik logo)
  3. Prediksi Pertandingan : pilih laga -> riwayat pertandingan -> tombol Prediksi -> Explainable AI
                             (model default: Random Forest)
Logo Premier League: taruh file "pl_logo.png" (atau .svg) di folder yang sama dengan app.py.

Jalankan:  streamlit run app.py
Butuh file di folder yang sama: model_dataset.csv (notebook sel 18) dan model_rf.joblib
"""
import base64
import html
import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st

# Gaya grafik gelap agar serasi dengan latar aplikasi
plt.rcParams.update({
    "figure.facecolor": "#26124d", "axes.facecolor": "#26124d", "savefig.facecolor": "#26124d",
    "axes.edgecolor": "#6b5a9e", "axes.labelcolor": "#e9e4ff", "text.color": "#f3f0ff",
    "xtick.color": "#cfc6f5", "ytick.color": "#cfc6f5", "grid.color": "#4a3a80",
    "axes.grid": False, "legend.facecolor": "#26124d", "legend.edgecolor": "#6b5a9e",
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
})

try:
    import shap
    HAS_SHAP = True
except ImportError:          # SHAP opsional: tanpa SHAP, penjelasan memakai what-if
    HAS_SHAP = False

# ============================== KONFIGURASI ==============================
def _find_data_file():
    """Cari model_dataset.csv (keluaran sel 18 notebook) di S7_PSD/ lalu di folder yang sama,
    relatif terhadap lokasi app.py maupun folder tempat streamlit dijalankan."""
    here = os.path.dirname(os.path.abspath(__file__))
    for base in (here, os.getcwd()):
        for sub in (os.path.join("Progres", "model_dataset.csv"), "model_dataset.csv"):
            path = os.path.join(base, sub)
            if os.path.exists(path):
                return path
    return os.path.join(here, "Progres", "model_dataset.csv")


def _find_optional(*names):
    """Cari file pendukung (opsional) di folder app.py, folder kerja, dan S7_PSD/."""
    here = os.path.dirname(os.path.abspath(__file__))
    for base in (here, os.getcwd()):
        for sub in ("", "S7_PSD"):
            for n in names:
                path = os.path.join(base, sub, n)
                if os.path.exists(path):
                    return path
    return None


DATA_FILE = _find_data_file()
MODEL_FILE = _find_optional("model_rf.joblib")     # model Random Forest yang sudah dilatih
PL_LOGO_FILES = ("pl_logo.png", "pl_logo.svg", "premier_league_logo.png", "premier_league_logo.svg",
                 "logo_pl.png", "logo premier league.png")
PL_LOGO_URLS = ("https://crests.football-data.org/PL.png",
                "https://upload.wikimedia.org/wikipedia/en/f/f2/Premier_League_Logo.svg")
CLUB_STATS_FILES = ("final_stats_with_team_and_venue_id.csv", "cleaned_final_stats_with_team_and_venue_id.csv")
INJURED_FILES = ("injured.csv",)
BANNER_IMAGE = "bg judul.jpg"          # opsional (dari fix.py); jika tidak ada dipakai gradasi
# ---- API KEY (ditulis langsung di sini; jangan bagikan/unggah file ini ke tempat publik) ----
NEWS_API_KEY = "d54f31ab690946cd8f737d93a9005184"     # newsapi.org (opsional; kosong = pakai Google News RSS)
FOOTBALL_DATA_API_KEY = "8cfa0d5b37844f7288201914c2bb72b5"   # token football-data.org (untuk logo klub)

# ---- YouTube Data API v3 (opsional, gratis): untuk memuat video highlight langsung di aplikasi ----
# Tanpa key, aplikasi tetap menampilkan tombol "Cari highlight di YouTube". Isi di sini atau lewat
# environment variable YOUTUBE_API_KEY.
YOUTUBE_API_KEY = "AIzaSyBDSSNdKbIRBnDJYVA5dtIfWda_Xh1-R2o"

CLASSES = ["Away Win", "Draw", "Home Win"]     # urutan kolom predict_proba
USE_INJURY = False                     # fitur cedera dimatikan
MODEL_NAME = "Random Forest"
WIB_OFFSET = timedelta(hours=7)        # kolom Kickoff pada data berformat UTC

FEATURES_ALL = ["value_log_diff", "possession_diff", "sot_pg_diff", "shot_acc_diff",
                "ppg_before_diff", "gd_pg_before_diff", "form5_diff", "injury_share_diff"]

NAMA_FITUR = {
    "value_log_diff": "Nilai pasar skuad",
    "possession_diff": "Penguasaan bola",
    "sot_pg_diff": "Tembakan tepat sasaran per laga",
    "shot_acc_diff": "Akurasi tembakan",
    "ppg_before_diff": "Rata-rata poin per laga sebelumnya",
    "gd_pg_before_diff": "Rata-rata selisih gol per laga sebelumnya",
    "form5_diff": "Form 5 laga terakhir",
    "injury_share_diff": "Proporsi nilai pemain cedera",
}

# Logo cadangan (crest football-data.org). Kunci = club_key(nama klub).
# Logo asli diambil dari API bila FOOTBALL_DATA_API_KEY tersedia; jika gagal dipakai tabel ini,
# dan bila klub tidak ada di sini akan tampil lencana inisial.
STATIC_CREST_IDS = {
    "arsenal": 57, "astonvilla": 58, "chelsea": 61, "everton": 62, "fulham": 63,
    "liverpool": 64, "manchestercity": 65, "manchesterunited": 66, "newcastleunited": 67,
    "sunderland": 71, "tottenhamhotspur": 73, "wolverhamptonwanderers": 76, "burnley": 328,
    "leedsunited": 341, "coventrycity": 1076, "hullcity": 322, "ipswichtown": 349, "nottinghamforest": 351, "crystalpalace": 354,
    "brightonandhovealbion": 397, "brentford": 402, "westhamunited": 563, "bournemouth": 1044,
}


# Logo alternatif bila logo utama gagal dimuat (urutan: utama -> alternatif -> lencana inisial)
STATIC_ALT_URLS = {
    "ipswichtown": "https://media.api-sports.io/football/teams/57.png",
}


# ============================== UTILITAS ==============================
def get_secret(name):
    """Ambil API key dari konstanta di atas; bila kosong, coba environment variable."""
    return (globals().get(name) or os.environ.get(name, "") or "").strip()


def club_key(name):
    name = str(name).lower().replace("&", "and")
    name = re.sub(r"\b(afc|fc)\b", "", name)
    return re.sub(r"[^a-z0-9]", "", name)


def short_name(name):
    s = re.sub(r"\b(AFC|FC)\b", "", str(name))
    return re.sub(r"\s+", " ", s).strip()


def esc(x):
    return html.escape(str(x), quote=True)


def initials_uri(team):
    words = short_name(team).split()
    txt = "".join(w[0] for w in words[:3]).upper() if len(words) > 1 else short_name(team)[:3].upper()
    svg = ("<svg xmlns='http://www.w3.org/2000/svg' width='80' height='80'>"
           "<circle cx='40' cy='40' r='38' fill='#38003c'/>"
           f"<text x='40' y='48' font-family='Arial' font-size='24' font-weight='bold' "
           f"fill='#00ff85' text-anchor='middle'>{txt}</text></svg>")
    return "data:image/svg+xml;utf8," + urllib.parse.quote(svg)


# ============================== DATA ==============================
@st.cache_data(show_spinner=False)
def load_data(path, stamp):
    df = pd.read_csv(path)
    df["Kickoff"] = pd.to_datetime(df["Kickoff"])
    df["is_played"] = df["is_played"].astype(bool)
    return df.sort_values("Kickoff").reset_index(drop=True)


def get_features(use_injury):
    return FEATURES_ALL if use_injury else [f for f in FEATURES_ALL if f != "injury_share_diff"]


@st.cache_data(ttl=3600, show_spinner=False)
def crest_map(teams):
    out = {}
    key = get_secret("FOOTBALL_DATA_API_KEY")
    if re.fullmatch(r"[0-9a-fA-F]{32}", key or ""):      # token football-data.org = 32 karakter heksadesimal
        try:
            r = requests.get("https://api.football-data.org/v4/competitions/PL/teams",
                             headers={"X-Auth-Token": key}, timeout=10)
            r.raise_for_status()
            for t in r.json().get("teams", []):
                if t.get("crest"):
                    out[club_key(t["name"])] = t["crest"]
        except Exception:
            pass
    for t in teams:
        k = club_key(t)
        if k not in out and k in STATIC_CREST_IDS:
            out[k] = f"https://crests.football-data.org/{STATIC_CREST_IDS[k]}.png"
    return out


def logo_img(team, crests, size=60):
    """Urutan logo: API (cache) -> daftar statis -> alternatif -> lencana inisial.
    Daftar statis dibaca langsung di sini (tidak lewat cache) agar perubahan kode langsung berlaku."""
    k = club_key(team)
    fb = initials_uri(team)
    static = f"https://crests.football-data.org/{STATIC_CREST_IDS[k]}.png" if k in STATIC_CREST_IDS else None
    chain = []
    for u in (crests.get(k), static, STATIC_ALT_URLS.get(k)):
        if u and u not in chain:
            chain.append(u)
    first, rest = (chain[0], chain[1:]) if chain else (fb, [])
    if rest:
        # coba tiap alternatif berurutan, terakhir lencana inisial
        js = f"this.onerror=null;this.src='{fb}'"
        for u in reversed(rest):
            js = f"this.onerror=function(){{{js}}};this.src='{u}'"
    else:
        js = f"this.onerror=null;this.src='{fb}'"
    pad = max(3, int(size * 0.12))
    return (f"<img src='{esc(first)}' width='{size}' height='{size}' alt='{esc(team)}' "
            f"style='object-fit:contain;background:rgba(255,255,255,.95);border-radius:50%;"
            f"padding:{pad}px;box-sizing:content-box' onerror=\"{js}\">")


@st.cache_data(show_spinner=False)
def pl_logo_html(height=58):
    """Logo Premier League: file lokal (pl_logo.png) -> URL resmi -> tulisan teks."""
    fb = "this.replaceWith(Object.assign(document.createElement('b'),{textContent:'PREMIER LEAGUE'}))"
    here = os.path.dirname(os.path.abspath(__file__))
    src, urls = None, []
    for base in (here, os.getcwd()):
        for n in PL_LOGO_FILES:
            f = os.path.join(base, n)
            if src is None and os.path.exists(f):
                mime = "image/svg+xml" if f.endswith(".svg") else "image/png"
                with open(f, "rb") as fh:
                    src = f"data:{mime};base64,{base64.b64encode(fh.read()).decode()}"
    if src is None:
        src, urls = PL_LOGO_URLS[0], list(PL_LOGO_URLS[1:])
    js = fb
    for u in reversed(urls):
        js = f"this.onerror=function(){{{js}}};this.src='{u}'"
    return (f"<img src='{src}' alt='Premier League' style='height:{height}px;max-width:200px;"
            f"object-fit:contain' onerror=\"{js}\">")


# ============================== BERITA ==============================
# (sumber, url RSS, perlu disaring hanya berita Premier League?)
NEWS_FEEDS = [
    ("The Guardian", "https://www.theguardian.com/football/premierleague/rss", True),
    ("BBC Sport", "https://feeds.bbci.co.uk/sport/football/rss.xml", True),
    ("Sky Sports", "https://www.skysports.com/rss/12040", True),
]
MEDIA_NS = "{http://search.yahoo.com/mrss/}"
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0"}
EPOCH = datetime(1970, 1, 1)


def _to_utc_naive(d):
    if d.tzinfo is not None:
        d = d.astimezone(timezone.utc).replace(tzinfo=None)
    return d


def _clean_text(text, n=160):
    text = html.unescape(re.sub(r"<[^>]+>", " ", text or ""))
    return re.sub(r"\s+", " ", text).strip()[:n]


def _rss_image(it):
    """Ambil gambar terbesar dari media:content / media:thumbnail / enclosure / <img> di deskripsi."""
    best, best_w = None, -1
    for tag in ("content", "thumbnail"):
        for m in it.findall(MEDIA_NS + tag):
            u = m.get("url")
            if not u or (m.get("medium") and m.get("medium") != "image"):
                continue
            w = m.get("width") or "0"
            w = int(w) if str(w).isdigit() else 0
            if w > best_w:
                best, best_w = u, w
    if best:
        return best
    enc = it.find("enclosure")
    if enc is not None and enc.get("url") and (enc.get("type", "image").startswith("image")):
        return enc.get("url")
    m = re.search(r"<img[^>]+src=[\"']([^\"']+)", it.findtext("description") or "")
    return m.group(1) if m else None


def _parse_feed(source, url, needs_filter, keywords):
    r = requests.get(url, headers=HTTP_HEADERS, timeout=8)
    r.raise_for_status()
    out = []
    for it in ET.fromstring(r.content).iter("item"):
        title = _clean_text(it.findtext("title"), 200)
        desc = _clean_text(it.findtext("description"))
        if not title:
            continue
        if needs_filter and not any(k in (title + " " + desc).lower() for k in keywords):
            continue
        try:
            date = _to_utc_naive(parsedate_to_datetime(it.findtext("pubDate")))
        except Exception:
            date = EPOCH
        out.append({"title": title, "desc": desc, "url": it.findtext("link") or "#",
                    "image": _rss_image(it), "source": source, "date": date})
    return out


def _newsapi(key, query):
    out = []
    try:
        r = requests.get("https://newsapi.org/v2/everything",
                         params={"q": query, "apiKey": key, "sortBy": "publishedAt",
                                 "language": "en", "pageSize": 40}, timeout=10)
        r.raise_for_status()
        for a in r.json().get("articles", []):
            if not a.get("title") or not a.get("urlToImage"):
                continue
            out.append({"title": a["title"], "desc": _clean_text(a.get("description")),
                        "url": a.get("url", "#"), "image": a.get("urlToImage"),
                        "source": (a.get("source") or {}).get("name", ""),
                        "date": datetime.strptime(a["publishedAt"], "%Y-%m-%dT%H:%M:%SZ")})
    except Exception:
        return []
    return out


def _google_news(query):
    out = []
    try:
        url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
            {"q": f"{query} when:7d", "hl": "en-GB", "gl": "GB", "ceid": "GB:en"})
        r = requests.get(url, timeout=10, headers=HTTP_HEADERS)
        r.raise_for_status()
        for it in ET.fromstring(r.content).iter("item"):
            src = it.findtext("source") or ""
            title = it.findtext("title") or ""
            if src and title.endswith(" - " + src):
                title = title[: -len(src) - 3]
            try:
                date = _to_utc_naive(parsedate_to_datetime(it.findtext("pubDate")))
            except Exception:
                date = EPOCH
            out.append({"title": title, "desc": "", "url": it.findtext("link") or "#",
                        "image": None, "source": src, "date": date})
    except Exception:
        return []
    return out


@st.cache_data(ttl=900, show_spinner=False)
def fetch_news(query="Premier League", limit=8, keywords=()):
    """Berita bergambar: NewsAPI (bila key valid) + RSS Guardian/BBC/Sky (ada gambarnya);
    Google News RSS hanya sebagai cadangan terakhir. Berita bergambar ditampilkan lebih dulu."""
    kws = tuple(k.lower() for k in keywords) + ("premier league",)
    items = []
    key = get_secret("NEWS_API_KEY")
    if key:
        items += _newsapi(key, query)
    with ThreadPoolExecutor(max_workers=len(NEWS_FEEDS)) as ex:
        futures = [ex.submit(_parse_feed, s_, u, f, kws) for s_, u, f in NEWS_FEEDS]
        for fu in futures:
            try:
                items += fu.result()
            except Exception:
                pass
    if not items:
        items = _google_news(query)

    seen, uniq = set(), []
    for a in items:
        k = re.sub(r"\W+", "", a["title"].lower())
        if k and k not in seen:
            seen.add(k)
            uniq.append(a)
    uniq.sort(key=lambda a: a["date"], reverse=True)          # terbaru dulu
    uniq.sort(key=lambda a: a["image"] is None)               # yang bergambar di depan (urutan stabil)
    return uniq[:limit]


# ============================== HIGHLIGHT YOUTUBE ==============================
def yt_search_url(home, away, kickoff=None):
    q = f"{short_name(home)} vs {short_name(away)} highlights Premier League"
    if kickoff is not None:
        q += f" {kickoff.strftime('%Y')}"
    return "https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(q)


def _name_tokens(team):
    """Kata kunci nama klub untuk mencocokkan judul video (mis. 'Man City' -> 'city')."""
    stop = {"united", "city", "town", "albion", "hotspur", "wanderers", "and", "hove"}
    words = [w for w in re.findall(r"[a-z]+", short_name(team).lower()) if len(w) > 2]
    core = [w for w in words if w not in stop] or words
    return core


@st.cache_data(ttl=86400, show_spinner=False)
def find_highlight(home, away, kickoff_iso):
    """Cari video highlight di YouTube. Hasil: {'id','title'} atau None (tanpa key / tidak ketemu)."""
    key = get_secret("YOUTUBE_API_KEY")
    if not key:
        return None
    try:
        after = (datetime.fromisoformat(kickoff_iso) - timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
        r = requests.get("https://www.googleapis.com/youtube/v3/search", timeout=10, params={
            "part": "snippet", "type": "video", "maxResults": 8, "videoEmbeddable": "true",
            "q": f"{short_name(home)} vs {short_name(away)} highlights Premier League",
            "publishedAfter": after, "key": key})
        r.raise_for_status()
        items = r.json().get("items", [])
    except Exception:
        return None
    th, ta = _name_tokens(home), _name_tokens(away)
    def score(it):
        t = it["snippet"]["title"].lower()
        return (any(w in t for w in th)) + (any(w in t for w in ta)) + ("highlight" in t)
    items = [it for it in items if it.get("id", {}).get("videoId")]
    if not items:
        return None
    best = max(items, key=score)                 # urutan relevansi YouTube dipertahankan bila skor sama
    tb = best["snippet"]["title"].lower()
    if not (any(w in tb for w in th) and any(w in tb for w in ta)):      # judul harus memuat KEDUA tim
        return None
    return {"id": best["id"]["videoId"], "title": html.unescape(best["snippet"]["title"])}


def render_highlight(home, away, kickoff, key):
    """Video highlight (jika ketemu) + tombol cari manual di YouTube."""
    link = (f"<a class='pi-yt' href='{esc(yt_search_url(home, away, kickoff))}' target='_blank' "
            f"rel='noopener'>▶ Cari highlight di YouTube</a>")
    if get_secret("YOUTUBE_API_KEY"):
        with st.spinner("Mencari video highlight ..."):
            hit = find_highlight(home, away, pd.Timestamp(kickoff).isoformat())
        if hit:
            st.video(f"https://www.youtube.com/watch?v={hit['id']}")
            st.caption(f"{hit['title']}")
        else:
            st.caption("Video highlight belum ditemukan otomatis.")
    st.markdown(link, unsafe_allow_html=True)


# ============================== MODEL ==============================
def predict_pct(model, X):
    """Persentase (n x 3) dengan urutan kolom CLASSES."""
    P = model.predict_proba(X)
    return P[:, [list(model.classes_).index(c) for c in CLASSES]]


@st.cache_resource(show_spinner=False)
def _read_model(path, mtime):
    """Baca file joblib sekali saja; dibaca ulang hanya bila filenya berubah."""
    return joblib.load(path)


def load_model():
    return _read_model(MODEL_FILE, os.path.getmtime(MODEL_FILE))


def get_forest(model):
    """Ambil RandomForestClassifier, baik model tersimpan sebagai GridSearchCV maupun RF langsung."""
    return getattr(model, "best_estimator_", model)


@st.cache_resource(show_spinner=False)
def get_explainer(model_mtime):
    return shap.TreeExplainer(get_forest(load_model()))


def shap_values_to_frame(sv, classes_rf, index):
    """Samakan bentuk keluaran SHAP (list per kelas / array 3D) -> (n_sampel, n_fitur, n_kelas urut CLASSES)."""
    if isinstance(sv, list):
        sv = np.stack(sv, axis=-1)
    sv = np.asarray(sv)
    return sv[:, :, [list(classes_rf).index(c) for c in CLASSES]]


def shap_local(x):
    rf = get_forest(load_model())
    exp = get_explainer(os.path.getmtime(MODEL_FILE))
    sv = shap_values_to_frame(exp.shap_values(x), rf.classes_, x.columns)[0]
    base = np.atleast_1d(np.asarray(exp.expected_value, dtype=float))
    base = base[[list(rf.classes_).index(c) for c in CLASSES]]
    return pd.DataFrame(sv, index=list(x.columns), columns=CLASSES), base


def whatif_local(model, x, baseline):
    """Ganti tiap fitur dengan nilai rata-rata (netral); selisih peluang = kontribusi fitur."""
    rows = []
    for f in x.columns:
        r = x.iloc[0].copy()
        r[f] = baseline[f]
        rows.append(r)
    P2 = predict_pct(model, pd.DataFrame(rows))
    P = predict_pct(model, x)[0]
    return pd.DataFrame(P - P2, index=list(x.columns), columns=CLASSES)


@st.cache_data(show_spinner=False)
def global_importance(features, stamp, model_mtime):
    rf = get_forest(load_model())
    imp = pd.Series(rf.feature_importances_, index=list(features))
    mean_abs = None
    if HAS_SHAP:
        try:
            df = load_data(DATA_FILE, stamp)
            X = df[df["is_played"]][list(features)]
            sv = shap_values_to_frame(get_explainer(model_mtime).shap_values(X), rf.classes_, X.columns)
            mean_abs = pd.DataFrame(np.abs(sv).mean(axis=0), index=list(features), columns=CLASSES)
        except Exception:
            mean_abs = None
    return imp, mean_abs


# ============================== PENJELASAN BAHASA SEDERHANA ==============================
def class_label(c, home, away):
    return {"Home Win": f"{short_name(home)} menang", "Away Win": f"{short_name(away)} menang",
            "Draw": "seri"}[c]


def direction_text(f, v, home, away):
    if abs(v) < 1e-9:
        return f"{NAMA_FITUR[f]} setara"
    who = short_name(home if v > 0 else away)
    if f == "injury_share_diff":
        return f"{who} lebih terdampak cedera"
    return f"{who} unggul pada {NAMA_FITUR[f].lower()}"


def explain_table(contrib, x, cls, home, away):
    rows = []
    for f in contrib.index:
        c = float(contrib.loc[f, cls])
        v = float(x.iloc[0][f])
        rows.append({"Fitur": NAMA_FITUR[f], "Nilai (Home - Away)": round(v, 3),
                     "Kontribusi (poin %)": round(c * 100, 1),
                     "Arti": f"{direction_text(f, v, home, away)} -> "
                             f"{'mendorong' if c > 0 else 'menahan'} peluang {class_label(cls, home, away)}"})
    return pd.DataFrame(rows).sort_values("Kontribusi (poin %)", key=lambda s: s.abs(), ascending=False)


def contrib_chart(contrib_series, title):
    s = contrib_series.reindex(contrib_series.abs().sort_values().index) * 100
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh([NAMA_FITUR[f] for f in s.index], s.values,
            color=["#00e08a" if v >= 0 else "#ff4d8d" for v in s.values])
    ax.axvline(0, color="#cfc6f5", lw=0.8)
    ax.set_xlabel("Kontribusi terhadap peluang (poin %)  |  hijau = mendorong, merah = menahan")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    return fig


# ============================== TAMPILAN ==============================
CSS = """
<style>
/* ===== latar: ungu-indigo gelap (bukan hitam) dengan cahaya lembut ===== */
.stApp{background:
   radial-gradient(900px 520px at 8% -8%, rgba(233,0,82,.20), transparent 60%),
   radial-gradient(800px 560px at 96% 4%, rgba(4,245,255,.14), transparent 60%),
   radial-gradient(900px 600px at 50% 112%, rgba(0,255,133,.13), transparent 60%),
   linear-gradient(160deg,#1c0a3d 0%,#2b1259 48%,#14305a 100%);
   background-attachment:fixed;color:#f3f0ff}
[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:2.2rem;max-width:1200px}
.stApp, .stApp p, .stApp li, .stApp label, .stApp span{color:#f3f0ff}
h1,h2,h3,h4,h5{color:#fff !important;letter-spacing:.2px}
h2,h3{border-left:5px solid #00ff85;padding:.15rem 0 .15rem 16px !important;line-height:1.25 !important;
      border-radius:3px;margin-top:.6rem}
[data-testid="stHeading"] h2,[data-testid="stHeading"] h3{padding:.15rem 0 .15rem 16px !important}
.stCaption, [data-testid="stCaptionContainer"]{color:#b9aee6 !important}
hr{border-color:rgba(255,255,255,.14)}
a{color:#7dffc0}

/* ===== banner + logo PL ===== */
.pi-banner{padding:24px 28px;border-radius:18px;color:#fff;margin-bottom:14px;display:flex;align-items:center;
           gap:22px;border:1px solid rgba(255,255,255,.18);box-shadow:0 10px 30px rgba(0,0,0,.30)}
.pi-banner h1{color:#fff;margin:0;font-size:40px;border:0;padding:0;line-height:1.1}
.pi-banner p{color:#ece8ff;margin:6px 0 0 0;font-size:16px}
.pi-pl{background:#fff;border-radius:16px;padding:10px 16px;display:flex;align-items:center;
       justify-content:center;min-width:92px;min-height:70px;box-shadow:0 4px 14px rgba(0,0,0,.28);
       color:#38003c;font-size:15px;text-align:center;font-weight:800}

/* ===== navigasi ===== */
.pi-nav{display:flex;gap:8px;margin:0 0 18px 0;flex-wrap:wrap}
.pi-nav a{padding:8px 18px;border-radius:999px;background:rgba(255,255,255,.08);color:#e9e4ff !important;
          border:1px solid rgba(255,255,255,.16);text-decoration:none;font-weight:600;font-size:14px}
.pi-nav a:hover{background:rgba(255,255,255,.16)}
.pi-nav a.on{background:#00ff85;color:#26004a !important;border-color:#00ff85}

/* ===== kartu kaca ===== */
.pi-card{background:rgba(255,255,255,.07);color:#f3f0ff;border:1px solid rgba(255,255,255,.14);
         border-radius:16px;padding:16px;margin-bottom:14px;box-shadow:0 6px 20px rgba(0,0,0,.22);
         backdrop-filter:blur(6px)}
.pi-card h4{color:#fff !important;margin:10px 0 6px 0;font-size:16px;line-height:1.35;border:0;padding:0}
.pi-card p{color:#d6cff5}.pi-card small{color:#b9aee6}
.pi-card a{color:#7dffc0;font-weight:600;text-decoration:none}
.pi-card h5{margin:0 0 10px 0;font-size:15px;color:#00ff85 !important;text-transform:uppercase;letter-spacing:1px}

/* ===== tile klub (bisa diklik) ===== */
a.pi-team{display:block;text-align:center;padding:16px 6px 12px 6px;margin-bottom:12px;border-radius:16px;
          background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.14);text-decoration:none;
          transition:transform .15s ease,background .15s ease,box-shadow .15s ease,border-color .15s ease}
a.pi-team:hover{transform:translateY(-4px);background:rgba(255,255,255,.14);border-color:#00ff85;
                box-shadow:0 10px 24px rgba(0,255,133,.18)}
a.pi-team .nm{display:block;font-size:13px;font-weight:700;margin-top:8px;color:#f3f0ff}
a.pi-team .go{display:block;color:#00ff85;font-size:11px;margin-top:2px;opacity:0;transition:opacity .15s}
a.pi-team:hover .go{opacity:1}
a.pi-lnk{color:inherit !important;text-decoration:none}
a.pi-lnk:hover b{color:#00ff85}
.pi-ph{height:170px;border-radius:10px;background:linear-gradient(135deg,#38003c,#00a35a);
       display:flex;align-items:center;justify-content:center;font-size:48px}

/* ===== pertandingan, form ===== */
.pi-match{display:flex;align-items:center;justify-content:space-between;gap:10px}
.pi-match .side{flex:1;text-align:center;color:#fff}
.pi-match .vs{font-size:28px;font-weight:800;color:#00ff85}
.pi-form{display:inline-block;width:28px;height:28px;line-height:28px;text-align:center;
         border-radius:8px;color:#fff;font-weight:800;margin-right:5px;font-size:13px}
.pi-W{background:#00b86b}.pi-D{background:#7a7f99}.pi-L{background:#ff3b6b}
.pi-row{display:flex;align-items:center;gap:8px;padding:6px 0;border-bottom:1px solid rgba(255,255,255,.10);font-size:14px}
.pi-row:last-child{border-bottom:0}
.pi-bar{display:flex;height:30px;border-radius:10px;overflow:hidden;margin:10px 0 6px 0}

/* ===== halaman statistik tim ===== */
.pi-hero{display:flex;align-items:center;gap:22px;flex-wrap:wrap}
.pi-hero h2{margin:0;font-size:34px;border:0;padding:0}
.pi-chip{display:inline-block;padding:4px 12px;border-radius:999px;background:rgba(0,255,133,.14);
         border:1px solid rgba(0,255,133,.45);color:#9dffd0;font-size:13px;font-weight:700;margin:6px 8px 0 0}
.pi-chip.alt{background:rgba(255,255,255,.08);border-color:rgba(255,255,255,.22);color:#e9e4ff}
.pi-stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(112px,1fr));gap:10px;margin-bottom:14px}
.pi-stat{background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.14);border-radius:14px;
         padding:14px 8px;text-align:center}
.pi-stat .n{font-size:28px;font-weight:800;color:#fff;line-height:1.1}
.pi-stat .l{font-size:12px;color:#b9aee6;margin-top:4px;text-transform:uppercase;letter-spacing:.6px}
.pi-stat.hi .n{color:#00ff85}
.pi-kv{display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px solid rgba(255,255,255,.10);font-size:14px;gap:12px}
.pi-kv:last-child{border-bottom:0}.pi-kv span{color:#b9aee6}.pi-kv b{color:#fff;text-align:right}
.pi-meter{height:10px;border-radius:6px;background:rgba(255,255,255,.12);overflow:hidden;margin:4px 0 10px 0}
.pi-meter div{height:100%;border-radius:6px;background:linear-gradient(90deg,#00b86b,#00ff85)}

/* ===== tabel gelap ===== */
table.pi-tbl{width:100%;border-collapse:collapse;font-size:14px;color:#f3f0ff}
table.pi-tbl th{background:rgba(255,255,255,.10);color:#00ff85;text-align:left;padding:9px 10px;font-size:12px;
                text-transform:uppercase;letter-spacing:.6px;position:sticky;top:0}
table.pi-tbl td{padding:8px 10px;border-bottom:1px solid rgba(255,255,255,.08);vertical-align:top}
table.pi-tbl tr:hover td{background:rgba(255,255,255,.05)}
.pi-scroll{max-height:420px;overflow:auto;border-radius:12px;border:1px solid rgba(255,255,255,.12)}

/* ===== widget bawaan Streamlit ===== */
[data-testid="stMetric"]{background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.14);
                         border-radius:14px;padding:12px 16px}
[data-testid="stMetricValue"]{color:#00ff85}
[data-testid="stExpander"]{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.14);border-radius:14px}
[data-testid="stAlert"]{border-radius:14px}
.stButton>button[kind="primary"]{background:linear-gradient(90deg,#00ff85,#04f5ff);color:#26004a;border:0;
                                 font-weight:800;border-radius:12px;padding:.6rem 1.4rem}
.stButton>button[kind="primary"]:hover{filter:brightness(1.08);color:#26004a}
.stButton>button[kind="primary"] *,[data-testid="stBaseButton-primary"] *{color:#26004a !important;font-weight:800}
[data-testid="stBaseButton-primary"]{background:linear-gradient(90deg,#00ff85,#04f5ff);border:0;border-radius:12px}
a.pi-yt{display:inline-block;margin:6px 0 4px 0;padding:8px 16px;border-radius:999px;background:#ff2e4d;
        color:#fff !important;font-weight:700;font-size:13px;text-decoration:none}
a.pi-yt:hover{filter:brightness(1.12)}
button[data-baseweb="tab"]{color:#cfc6f5}
button[data-baseweb="tab"][aria-selected="true"]{color:#00ff85}
</style>
"""


@st.cache_data(show_spinner=False)
def banner_css():
    bg = "linear-gradient(135deg,#38003c 0%,#6a0dad 60%,#00a35a 130%)"
    if os.path.exists(BANNER_IMAGE):
        try:
            with open(BANNER_IMAGE, "rb") as fh:
                enc = base64.b64encode(fh.read()).decode()
            bg = ("linear-gradient(rgba(56,0,60,.55),rgba(56,0,60,.55)),"
                  f"url('data:image/jpg;base64,{enc}') center/cover no-repeat")
        except Exception:
            pass
    return f"<style>.pi-banner{{background:{bg}}}</style>"


def banner(title, subtitle=""):
    st.markdown(f"<div class='pi-banner'><div class='pi-pl'>{pl_logo_html(58)}</div>"
                f"<div><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div></div>", unsafe_allow_html=True)


def nav(active):
    items = [("home", "Home"), ("predict", "Prediksi Pertandingan")]
    links = "".join(f"<a href='?page={k}' target='_self' class='{'on' if k == active else ''}'>{v}</a>"
                    for k, v in items)
    st.markdown(f"<div class='pi-nav'>{links}</div>", unsafe_allow_html=True)


def team_href(team):
    return "?page=team&team=" + urllib.parse.quote(str(team))


def html_table(df, scroll=False):
    """Tabel HTML bertema gelap (menggantikan st.dataframe)."""
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in r) + "</tr>"
                   for r in df.itertuples(index=False))
    t = f"<table class='pi-tbl'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    return f"<div class='pi-scroll'>{t}</div>" if scroll else t


# ---------------------------------- HOME ----------------------------------
def page_home(df, crests):
    st.subheader("Klub Premier League")
    st.caption("Klik logo klub untuk melihat statistik lengkapnya.")
    teams = sorted(set(df["Tim Tuan Rumah"]) | set(df["Tim Tamu"]), key=short_name)
    per_row = 5
    for i in range(0, len(teams), per_row):
        cols = st.columns(per_row)
        for col, team in zip(cols, teams[i:i + per_row]):
            with col:
                st.markdown(f"<a class='pi-team' href='{team_href(team)}' target='_self'>"
                            f"{logo_img(team, crests, 70)}<span class='nm'>{esc(short_name(team))}</span>"
                            f"<span class='go'>Lihat statistik &rarr;</span></a>", unsafe_allow_html=True)

    st.subheader("Berita Terbaru")
    news = fetch_news("Premier League", 8, tuple(short_name(t) for t in teams))
    if not news:
        st.warning("Berita tidak dapat dimuat. Periksa koneksi internet atau NEWS_API_KEY.")
        return
    cols = st.columns(2)
    for i, a in enumerate(news):
        img = (f"<img src='{esc(a['image'])}' referrerpolicy='no-referrer' loading='lazy' "
               f"style='width:100%;height:170px;object-fit:cover;border-radius:10px' "
               f"onerror=\"this.style.display='none'\">") if a["image"] else "<div class='pi-ph'>⚽</div>"
        desc = f"<p>{esc(a['desc'])}</p>" if a["desc"] else ""
        date = a["date"].strftime("%d %b %Y") if a["date"] != EPOCH else ""
        with cols[i % 2]:
            st.markdown(
                f"<div class='pi-card'>{img}<h4>{esc(a['title'])}</h4>{desc}"
                f"<small>{esc(a['source'])} &middot; {date}</small><br>"
                f"<a href='{esc(a['url'])}' target='_blank'>Baca selengkapnya &rarr;</a></div>",
                unsafe_allow_html=True)



# ---------------------------------- STATISTIK TIM ----------------------------------
@st.cache_data(show_spinner=False)
def load_club_info(path, stamp):
    """Profil klub (stadion, kapasitas, nilai pasar, penguasaan bola, dst). Opsional."""
    if not path:
        return {}
    d = pd.read_csv(path)
    if "Club" not in d.columns:
        return {}
    d = d.drop_duplicates("Club")
    return {club_key(r["Club"]): r.to_dict() for _, r in d.iterrows()}


@st.cache_data(show_spinner=False)
def load_injured(path, stamp):
    if not path:
        return pd.DataFrame()
    d = pd.read_csv(path)
    d["key"] = d["Club"].map(club_key)
    return d


def _fmt_num(v):
    try:
        f = float(v)
        if f != f:
            return "-"
        if f < 1000 and f != int(f):          # "23.808" = 23.808 orang (titik ribuan)
            f *= 1000
        return f"{f:,.0f}".replace(",", ".")
    except (TypeError, ValueError):
        return "-"


def _shown(v):
    s_ = "" if v is None else str(v).strip()
    return s_ if s_ and s_.lower() != "nan" and s_ != "-" else "-"


def team_matches(played, team):
    m = played[(played["Tim Tuan Rumah"] == team) | (played["Tim Tamu"] == team)].sort_values("Kickoff")
    rows = []
    for _, r in m.iterrows():
        home = r["Tim Tuan Rumah"] == team
        gf, ga = (r["Goals Home"], r["Goals Away"]) if home else (r["Goals Away"], r["Goals Home"])
        gf, ga = int(gf), int(ga)
        rows.append({"FID": int(r["Fixture ID"]), "HomeT": r["Tim Tuan Rumah"], "AwayT": r["Tim Tamu"],
                     "Pekan": int(r["Pekan"]), "Kickoff": r["Kickoff"], "Lawan": r["Tim Tamu"] if home else r["Tim Tuan Rumah"],
                     "Venue": "H" if home else "A", "GF": gf, "GA": ga,
                     "Res": "W" if gf > ga else ("L" if gf < ga else "D"),
                     "Pts": 3 if gf > ga else (1 if gf == ga else 0)})
    return pd.DataFrame(rows, columns=["FID", "HomeT", "AwayT", "Pekan", "Kickoff", "Lawan", "Venue", "GF", "GA", "Res", "Pts"])


def summarize(m):
    return {"P": len(m), "W": int((m.Res == "W").sum()), "D": int((m.Res == "D").sum()),
            "L": int((m.Res == "L").sum()), "GF": int(m.GF.sum()), "GA": int(m.GA.sum()),
            "Pts": int(m.Pts.sum())}


def league_table(played, teams):
    rows = []
    for t in teams:
        sm = summarize(team_matches(played, t))
        sm.update(Tim=t, GD=sm["GF"] - sm["GA"])
        rows.append(sm)
    tb = pd.DataFrame(rows).sort_values(["Pts", "GD", "GF"], ascending=False).reset_index(drop=True)
    tb["Pos"] = tb.index + 1
    return tb


def stat_tiles(items):
    html_ = "".join(f"<div class='pi-stat {'hi' if hi else ''}'><div class='n'>{esc(n)}</div>"
                    f"<div class='l'>{esc(l)}</div></div>" for n, l, hi in items)
    return f"<div class='pi-stats'>{html_}</div>"


def kv(rows):
    return "".join(f"<div class='pi-kv'><span>{esc(k)}</span><b>{v}</b></div>" for k, v in rows)


def meter(label, pct):
    return (f"<div style='display:flex;justify-content:space-between;font-size:13px'><span>{esc(label)}</span>"
            f"<b>{pct:.0f}%</b></div><div class='pi-meter'><div style='width:{max(0, min(100, pct)):.1f}%'></div></div>")


def page_team(df, crests, team):
    played = df[df["is_played"]]
    upcoming = df[~df["is_played"]]
    teams = sorted(set(df["Tim Tuan Rumah"]) | set(df["Tim Tamu"]))
    m = team_matches(played, team)
    tb = league_table(played, teams)
    pos_row = tb[tb["Tim"] == team].iloc[0]
    ov = summarize(m)
    gd = ov["GF"] - ov["GA"]
    n = max(ov["P"], 1)
    info = load_club_info(_find_optional(*CLUB_STATS_FILES), 0).get(club_key(team), {})

    st.markdown(f"<a href='?page=home' target='_self' style='font-weight:700'>&larr; Semua klub</a>",
                unsafe_allow_html=True)

    chips = f"<span class='pi-chip'>Posisi {int(pos_row['Pos'])} dari {len(teams)}</span>"
    chips += f"<span class='pi-chip alt'>{ov['Pts']} poin</span>"
    chips += f"<span class='pi-chip alt'>Data sampai pekan {int(played['Pekan'].max())}</span>"
    sub = ""
    if _shown(info.get("Stadium")) != "-":
        sub = f"<div style='color:#cfc6f5;margin-top:8px'>🏟️ {esc(info['Stadium'])}"
        if _shown(info.get("Capacity")) != "-":
            sub += f" &middot; kapasitas {_fmt_num(info['Capacity'])}"
        sub += "</div>"
    st.markdown(f"<div class='pi-card'><div class='pi-hero'>{logo_img(team, crests, 110)}"
                f"<div><h2>{esc(short_name(team))}</h2>{chips}{sub}</div></div></div>", unsafe_allow_html=True)

    st.markdown(stat_tiles([(ov["P"], "Main", False), (ov["W"], "Menang", False), (ov["D"], "Seri", False),
                            (ov["L"], "Kalah", False), (ov["GF"], "Gol", False), (ov["GA"], "Kebobolan", False),
                            (f"{gd:+d}", "Selisih gol", False), (ov["Pts"], "Poin", True)]), unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        last5 = m.tail(5).iloc[::-1]
        badges = "".join(f"<span class='pi-form pi-{r.Res}'>{r.Res}</span>" for r in last5.itertuples()) or "-"
        lines = "".join(
            f"<div class='pi-row'><span style='width:52px;color:#b9aee6'>Pkn {r.Pekan}</span>"
            f"{logo_img(r.Lawan, crests, 22)}<span style='flex:1'>{esc(short_name(r.Lawan))} "
            f"<small>({'Home' if r.Venue == 'H' else 'Away'})</small></span><b>{r.GF} - {r.GA}</b></div>"
            for r in last5.itertuples())
        st.markdown(f"<div class='pi-card'><h5>Form 5 laga terakhir</h5><div style='margin-bottom:8px'>{badges}</div>"
                    f"{lines}</div>", unsafe_allow_html=True)
    with c2:
        bar = (f"<div class='pi-bar'><div style='background:#00b86b;width:{ov['W'] / n * 100:.1f}%'></div>"
               f"<div style='background:#7a7f99;width:{ov['D'] / n * 100:.1f}%'></div>"
               f"<div style='background:#ff3b6b;width:{ov['L'] / n * 100:.1f}%'></div></div>")
        cs = int((m.GA == 0).sum())
        fts = int((m.GF == 0).sum())
        st.markdown(
            "<div class='pi-card'><h5>Performa</h5>" + bar +
            meter("Persentase menang", ov["W"] / n * 100) +
            meter("Clean sheet (tidak kebobolan)", cs / n * 100) +
            meter("Mencetak gol", (n - fts) / n * 100) +
            kv([("Poin per laga", f"{ov['Pts'] / n:.2f}"), ("Gol per laga", f"{ov['GF'] / n:.2f}"),
                ("Kebobolan per laga", f"{ov['GA'] / n:.2f}"), ("Clean sheet", cs), ("Gagal mencetak gol", fts)]) +
            "</div>", unsafe_allow_html=True)

    # ---- home vs away
    def split(v):
        sm = summarize(m[m.Venue == v])
        return [sm["P"], sm["W"], sm["D"], sm["L"], sm["GF"], sm["GA"], sm["GF"] - sm["GA"], sm["Pts"]]
    sp = pd.DataFrame([["Home"] + split("H"), ["Away"] + split("A"), ["Total"] + [
        ov["P"], ov["W"], ov["D"], ov["L"], ov["GF"], ov["GA"], gd, ov["Pts"]]],
        columns=["", "Main", "M", "S", "K", "Gol", "Kebobolan", "SG", "Poin"])
    best = m.loc[(m.GF - m.GA).idxmax()] if len(m) else None
    worst = m.loc[(m.GF - m.GA).idxmin()] if len(m) else None
    c3, c4 = st.columns([3, 2])
    with c3:
        st.markdown("<div class='pi-card'><h5>Home vs Away</h5>" + html_table(sp) +
                    "<small>M = menang, S = seri, K = kalah, SG = selisih gol</small></div>", unsafe_allow_html=True)
    with c4:
        rows_ = []
        if best is not None:
            rows_.append(("Kemenangan terbesar", f"{best.GF}-{best.GA} vs {esc(short_name(best.Lawan))}"
                          if best.GF > best.GA else "-"))
            rows_.append(("Kekalahan terbesar", f"{worst.GF}-{worst.GA} vs {esc(short_name(worst.Lawan))}"
                          if worst.GF < worst.GA else "-"))
        st.markdown("<div class='pi-card'><h5>Catatan laga</h5>" + kv(rows_) + "</div>", unsafe_allow_html=True)

    # ---- grafik
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("##### Akumulasi poin")
        fig, ax = plt.subplots(figsize=(6.4, 3.3))
        cum = m.Pts.cumsum().values
        avg = []
        per_team = [team_matches(played, t).Pts.cumsum().values for t in teams]
        for i in range(len(cum)):
            vals = [c[i] for c in per_team if len(c) > i]
            avg.append(np.mean(vals) if vals else np.nan)
        xs = np.arange(1, len(cum) + 1)
        ax.plot(xs, avg, color="#b9aee6", lw=1.8, ls="--", label="Rata-rata liga")
        ax.plot(xs, cum, color="#00ff85", lw=2.6, marker="o", ms=4, label=short_name(team))
        ax.set_xlabel("Laga ke-")
        ax.set_ylabel("Poin kumulatif")
        ax.legend(loc="upper left", frameon=True)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close("all")
    with g2:
        st.markdown("##### Gol dicetak vs kebobolan tiap laga")
        fig, ax = plt.subplots(figsize=(6.4, 3.3))
        xs = np.arange(len(m))
        ax.bar(xs - 0.2, m.GF, width=0.4, color="#00ff85", label="Gol")
        ax.bar(xs + 0.2, m.GA, width=0.4, color="#ff4d8d", label="Kebobolan")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{p}" for p in m.Pekan])
        ax.set_xlabel("Pekan")
        ax.set_ylabel("Jumlah gol")
        ax.yaxis.get_major_locator().set_params(integer=True)
        ax.legend(loc="upper left", ncol=2, frameon=True)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close("all")

    # ---- profil klub + cedera
    inj_all = load_injured(_find_optional(*INJURED_FILES), 0)
    inj = inj_all[inj_all["key"] == club_key(team)] if len(inj_all) else inj_all
    c5, c6 = st.columns(2)
    with c5:
        prof = []
        if info:
            for lab, col in [("Nilai pasar skuad", "Current Value"), ("Rata-rata penguasaan bola", "Average Possession Club"),
                             ("Tembakan tepat sasaran", "Shoot On Target"), ("Rasio konversi gol", "Goal Ratio"),
                             ("Rata-rata penonton", "Average Attendance")]:
                v = info.get(col)
                prof.append((lab, _fmt_num(v) if col == "Average Attendance" else _shown(v)))
        st.markdown("<div class='pi-card'><h5>Profil klub</h5>" +
                    (kv(prof) if prof else "<small>Letakkan <b>final_stats_with_team_and_venue_id.csv</b> di folder "
                     "yang sama dengan app.py untuk menampilkan profil klub.</small>") + "</div>", unsafe_allow_html=True)
    with c6:
        if len(inj):
            t_ = inj[["Player", "Injury", "Until", "Market Value"]].fillna("-")
            t_.columns = ["Pemain", "Cedera", "Pulih", "Nilai pasar"]
            body = html_table(t_)
        elif len(inj_all):
            body = "<small>Tidak ada pemain cedera pada data.</small>"
        else:
            body = "<small>Letakkan <b>injured.csv</b> di folder yang sama dengan app.py untuk menampilkan daftar cedera.</small>"
        st.markdown(f"<div class='pi-card'><h5>Pemain cedera</h5>{body}</div>", unsafe_allow_html=True)

    # ---- jadwal mendatang
    nxt = upcoming[(upcoming["Tim Tuan Rumah"] == team) | (upcoming["Tim Tamu"] == team)].sort_values("Kickoff").head(6)
    if len(nxt):
        lines = ""
        for _, r in nxt.iterrows():
            home = r["Tim Tuan Rumah"] == team
            opp = r["Tim Tamu"] if home else r["Tim Tuan Rumah"]
            wib = r["Kickoff"] + WIB_OFFSET
            lines += (f"<div class='pi-row'><span style='width:70px;color:#b9aee6'>Pkn {int(r['Pekan'])}</span>"
                      f"<span style='width:150px;color:#b9aee6'>{wib.strftime('%d %b %Y, %H:%M')} WIB</span>"
                      f"{logo_img(opp, crests, 24)}<a class='pi-lnk' href='{team_href(opp)}' target='_self' style='flex:1'>"
                      f"<b>{esc(short_name(opp))}</b></a><span class='pi-chip alt' style='margin:0'>"
                      f"{'Home' if home else 'Away'}</span></div>")
        st.markdown(f"<div class='pi-card'><h5>Jadwal berikutnya (WIB)</h5>{lines}</div>", unsafe_allow_html=True)

    # ---- highlight YouTube
    if len(m):
        st.markdown("##### Highlight pertandingan")
        recent = m.iloc[::-1].head(8)
        opts = {int(r.FID): f"Pekan {r.Pekan}: {short_name(r.HomeT)} {r.GF if r.Venue == 'H' else r.GA} - "
                            f"{r.GA if r.Venue == 'H' else r.GF} {short_name(r.AwayT)}" for r in recent.itertuples()}
        fid_ = st.selectbox("Pilih pertandingan", list(opts), format_func=opts.get, key=f"hl_{club_key(team)}")
        r_ = recent[recent.FID == fid_].iloc[0]
        render_highlight(r_.HomeT, r_.AwayT, r_.Kickoff, fid_)

    # ---- semua hasil
    with st.expander(f"Semua hasil {short_name(team)} musim ini"):
        t_ = m.iloc[::-1].copy()
        t_["Tanggal"] = t_["Kickoff"].dt.strftime("%d %b %Y")
        t_["Skor"] = t_["GF"].astype(str) + " - " + t_["GA"].astype(str)
        t_["Lawan"] = t_["Lawan"].map(short_name)
        t_["Venue"] = t_["Venue"].map({"H": "Home", "A": "Away"})
        t_["Hasil"] = t_["Res"].map({"W": "Menang", "D": "Seri", "L": "Kalah"})
        st.markdown(html_table(t_[["Pekan", "Tanggal", "Lawan", "Venue", "Skor", "Hasil"]], scroll=True),
                    unsafe_allow_html=True)

    with st.expander("Klasemen sementara (dihitung dari data pekan 1-11)"):
        t_ = tb.copy()
        t_["Tim"] = t_["Tim"].map(short_name)
        t_ = t_[["Pos", "Tim", "P", "W", "D", "L", "GF", "GA", "GD", "Pts"]]
        t_.columns = ["Pos", "Tim", "Main", "M", "S", "K", "Gol", "Kebobolan", "SG", "Poin"]
        st.markdown(html_table(t_, scroll=True), unsafe_allow_html=True)


# ---------------------------------- RIWAYAT ----------------------------------
def team_history(played, team, n=5):
    m = played[(played["Tim Tuan Rumah"] == team) | (played["Tim Tamu"] == team)]
    m = m.sort_values("Kickoff", ascending=False).head(n)
    rows = []
    for _, r in m.iterrows():
        home = r["Tim Tuan Rumah"] == team
        gf, ga = (r["Goals Home"], r["Goals Away"]) if home else (r["Goals Away"], r["Goals Home"])
        rows.append({"opp": r["Tim Tamu"] if home else r["Tim Tuan Rumah"], "venue": "H" if home else "A",
                     "gf": int(gf), "ga": int(ga), "pekan": int(r["Pekan"]),
                     "res": "W" if gf > ga else ("L" if gf < ga else "D")})
    return rows


def render_form(team, played, crests):
    rows = team_history(played, team)
    badges = "".join(f"<span class='pi-form pi-{r['res']}'>{r['res']}</span>" for r in rows) or "-"
    lines = "".join(
        f"<div class='pi-row'><span style='width:52px;color:#b9aee6'>Pkn {r['pekan']}</span>"
        f"{logo_img(r['opp'], crests, 22)}<span style='flex:1'>{esc(short_name(r['opp']))} "
        f"<small>({'Home' if r['venue'] == 'H' else 'Away'})</small></span>"
        f"<b>{r['gf']} - {r['ga']}</b></div>" for r in rows)
    st.markdown(f"<div class='pi-card'><div style='display:flex;align-items:center;gap:8px'>"
                f"{logo_img(team, crests, 32)}<b>{esc(short_name(team))}</b></div>"
                f"<div style='margin:8px 0'>{badges}</div>{lines}</div>", unsafe_allow_html=True)


def render_history(row, played, crests):
    home, away = row["Tim Tuan Rumah"], row["Tim Tamu"]
    st.markdown("#### Riwayat Pertandingan")
    c1, c2 = st.columns(2)
    with c1:
        st.caption("5 laga terakhir (Home / Away)")
        render_form(home, played, crests)
    with c2:
        st.caption("5 laga terakhir (Home / Away)")
        render_form(away, played, crests)

    h2h = played[((played["Tim Tuan Rumah"] == home) & (played["Tim Tamu"] == away)) |
                 ((played["Tim Tuan Rumah"] == away) & (played["Tim Tamu"] == home))]
    if h2h.empty:
        st.info("Kedua tim belum bertemu pada musim ini (data sampai pekan "
                f"{int(played['Pekan'].max())}).")
    else:
        for _, r in h2h.sort_values("Kickoff", ascending=False).iterrows():
            st.markdown(
                f"<div class='pi-card'><small>Pertemuan musim ini &middot; Pekan {int(r['Pekan'])}</small>"
                f"<div class='pi-match'><div class='side'>{logo_img(r['Tim Tuan Rumah'], crests, 40)}<br>"
                f"{esc(short_name(r['Tim Tuan Rumah']))}</div>"
                f"<div class='vs'>{int(r['Goals Home'])} - {int(r['Goals Away'])}</div>"
                f"<div class='side'>{logo_img(r['Tim Tamu'], crests, 40)}<br>"
                f"{esc(short_name(r['Tim Tamu']))}</div></div></div>", unsafe_allow_html=True)
            if st.toggle("▶ Tonton highlight pertemuan ini", key=f"yt_{int(r['Fixture ID'])}"):
                render_highlight(r["Tim Tuan Rumah"], r["Tim Tamu"], r["Kickoff"], int(r["Fixture ID"]))

    with st.expander("Semua hasil pertandingan musim ini"):
        tbl = played.sort_values("Kickoff", ascending=False).copy()
        tbl["Skor"] = tbl["Goals Home"].astype(int).astype(str) + " - " + tbl["Goals Away"].astype(int).astype(str)
        tbl["Tanggal"] = tbl["Kickoff"].dt.strftime("%d %b %Y")
        tbl["Tim Tuan Rumah"] = tbl["Tim Tuan Rumah"].map(short_name)
        tbl["Tim Tamu"] = tbl["Tim Tamu"].map(short_name)
        st.markdown(html_table(tbl[["Pekan", "Tanggal", "Tim Tuan Rumah", "Skor", "Tim Tamu"]], scroll=True),
                    unsafe_allow_html=True)


# ---------------------------------- PREDIKSI + XAI ----------------------------------
def render_prediction(row, features, stamp, labeled):
    home, away = row["Tim Tuan Rumah"], row["Tim Tamu"]
    x = pd.DataFrame([row[list(features)].astype(float)])

    with st.spinner(f"Memuat model {MODEL_NAME} ..."):
        model = load_model()
    P = predict_pct(model, x)[0]
    k = int(P.argmax())
    pred = CLASSES[k]

    # ---- hasil prediksi
    st.markdown("#### Hasil Prediksi")
    st.success(f"Prediksi {MODEL_NAME}: **{class_label(pred, home, away)}** "
               f"(peluang {P[k] * 100:.1f}%)")
    colors = {"Home Win": "#00c46a", "Draw": "#7a7f99", "Away Win": "#ff2e93"}
    bar = "".join(f"<div style='background:{colors[c]};width:{P[CLASSES.index(c)] * 100:.2f}%'></div>"
                  for c in ["Home Win", "Draw", "Away Win"])
    st.markdown(f"<div class='pi-bar'>{bar}</div>", unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric(f"{short_name(home)} menang", f"{P[2] * 100:.1f}%")
    m2.metric("Seri", f"{P[1] * 100:.1f}%")
    m3.metric(f"{short_name(away)} menang", f"{P[0] * 100:.1f}%")

    # ---- explainable AI
    st.markdown("#### Penjelasan Prediksi (Explainable AI)")
    base = None
    if HAS_SHAP:
        try:
            contrib, base = shap_local(x)
            method = "SHAP (TreeExplainer) pada Random Forest"
        except Exception as e:
            st.warning(f"SHAP gagal dijalankan ({e}); memakai penjelasan what-if.")
            contrib = whatif_local(model, x, labeled[list(features)].mean())
            method = "What-if (fitur diganti nilai rata-rata)"
    else:
        contrib = whatif_local(model, x, labeled[list(features)].mean())
        method = "What-if (fitur diganti nilai rata-rata)"
        st.caption("Library `shap` belum terpasang (`pip install shap`); memakai penjelasan what-if.")
    st.caption(f"Metode: {method}. Nilai fitur berupa selisih Home - Away; kontribusi dalam poin "
               "persentase terhadap peluang masing-masing hasil.")

    top = explain_table(contrib, x, pred, home, away).head(3)
    st.markdown(f"**Alasan utama prediksi \"{class_label(pred, home, away)}\":**")
    for _, r in top.iterrows():
        st.markdown(f"- {r['Arti']} ({r['Kontribusi (poin %)']:+.1f} poin)")
    if base is not None:
        st.caption(f"Peluang dasar model {base[k] * 100:.1f}% + total kontribusi fitur "
                   f"{contrib[pred].sum() * 100:+.1f} poin = {P[k] * 100:.1f}%.")

    tabs = st.tabs([("⭐ " if c == pred else "") + class_label(c, home, away).capitalize() for c in CLASSES])
    for tab, c in zip(tabs, CLASSES):
        with tab:
            st.pyplot(contrib_chart(contrib[c], f"Kontribusi fitur terhadap peluang: {class_label(c, home, away)}"))
            plt.close("all")
            st.markdown(html_table(explain_table(contrib, x, c, home, away)), unsafe_allow_html=True)

    with st.expander("Pentingnya fitur secara umum (Random Forest, seluruh laga berlabel)"):
        imp, mean_abs = global_importance(tuple(features), stamp, os.path.getmtime(MODEL_FILE))
        fig, ax = plt.subplots(figsize=(7, 3.2))
        s = imp.sort_values()
        ax.barh([NAMA_FITUR[f] for f in s.index], s.values, color="#00e08a")
        ax.set_title("Impurity importance")
        fig.tight_layout()
        st.pyplot(fig)
        if mean_abs is not None:
            fig, ax = plt.subplots(figsize=(7, 3.6))
            order = mean_abs.sum(axis=1).sort_values().index
            mean_abs.loc[order].rename(index=NAMA_FITUR).plot.barh(ax=ax)
            ax.set_title("Rata-rata |SHAP| per fitur dan kelas")
            fig.tight_layout()
            st.pyplot(fig)
        plt.close("all")

    st.caption("Catatan: model dilatih pada ±110 laga (pekan 1-11), sehingga persentase adalah estimasi "
               "relatif, bukan kepastian. Cedera mendadak, susunan pemain, dan taktik tidak dimodelkan.")


def page_predict(df, crests, features, stamp):
    played = df[df["is_played"]]
    upcoming = df[~df["is_played"]]
    if upcoming.empty:
        st.info("Tidak ada pertandingan mendatang pada data.")
        return

    c1, c2, c3 = st.columns([1, 3, 2])
    weeks = sorted(upcoming["Pekan"].unique())
    with c1:
        week = st.selectbox("Pekan", weeks, index=0)
    wk = upcoming[upcoming["Pekan"] == week].sort_values("Kickoff")
    labels = {int(r["Fixture ID"]): f"{short_name(r['Tim Tuan Rumah'])} vs {short_name(r['Tim Tamu'])}"
              for _, r in wk.iterrows()}
    with c2:
        fid = st.selectbox("Pertandingan", list(labels), format_func=labels.get)
    with c3:
        st.markdown("<div style='font-size:14px;margin-bottom:6px'>Model prediksi</div>"
                    "<span class='pi-chip' style='margin:0'>🌲 Random Forest</span>", unsafe_allow_html=True)

    row = upcoming[upcoming["Fixture ID"] == fid].iloc[0]
    home, away = row["Tim Tuan Rumah"], row["Tim Tamu"]
    wib = row["Kickoff"] + WIB_OFFSET
    st.markdown(
        f"<div class='pi-card'><div style='text-align:center;color:#b9aee6'>Pekan {int(row['Pekan'])} &middot; "
        f"{wib.strftime('%d %B %Y, %H:%M')} WIB</div><div class='pi-match'>"
        f"<a class='side pi-lnk' href='{team_href(home)}' target='_self'>{logo_img(home, crests, 70)}<br><b>{esc(short_name(home))}</b></a>"
        f"<div class='vs'>VS</div>"
        f"<a class='side pi-lnk' href='{team_href(away)}' target='_self'>{logo_img(away, crests, 70)}<br><b>{esc(short_name(away))}</b></a>"
        f"</div></div>", unsafe_allow_html=True)

    render_history(row, played, crests)

    st.markdown("---")
    key = (int(fid), tuple(features))
    if st.button("🔮 Prediksi Pertandingan", type="primary"):
        st.session_state["pred_key"] = key
    if st.session_state.get("pred_key") == key:
        render_prediction(row, features, stamp, played)


# ---------------------------------- MAIN ----------------------------------
def main():
    st.set_page_config(page_title="Premier Insight", page_icon="⚽", layout="wide",
                       initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(banner_css(), unsafe_allow_html=True)

    if not os.path.exists(DATA_FILE):
        st.error(f"File model_dataset.csv tidak ditemukan. Sudah dicari di: {DATA_FILE}. "
                 "Letakkan di folder S7_PSD (di samping app.py) atau jalankan notebook sampai sel 18.")
        st.stop()
    stamp = os.path.getmtime(DATA_FILE)
    df = load_data(DATA_FILE, stamp)

    features = get_features(USE_INJURY)
    missing = [f for f in features if f not in df.columns]
    if missing:
        st.error(f"Kolom fitur tidak ada di {DATA_FILE}: {missing}")
        st.stop()

    if MODEL_FILE is None:
        st.error("File model_rf.joblib tidak ditemukan. Letakkan di folder yang sama dengan app.py.")
        st.stop()
    # urutan kolom input harus sama persis dengan saat model dilatih
    features = list(getattr(load_model(), "feature_names_in_", features))
    missing = [f for f in features if f not in df.columns]
    if missing:
        st.error(f"Kolom yang dibutuhkan model tidak ada di {DATA_FILE}: {missing}")
        st.stop()

    teams = tuple(sorted(set(df["Tim Tuan Rumah"]) | set(df["Tim Tamu"])))
    crests = crest_map(teams)

    qp = st.query_params
    page = qp.get("page", "home")
    team = qp.get("team")
    if team is not None and team not in teams:
        key_ = club_key(team)
        team = next((t for t in teams if club_key(t) == key_), None)
    if page == "team" and team is None:
        page = "home"

    if page == "team":
        banner(short_name(team), "Statistik lengkap klub musim 2026/27")
        nav("home")
        page_team(df, crests, team)
    elif page == "predict":
        banner("Prediksi Pertandingan", "Riwayat laga, peluang menang/seri/kalah, dan penjelasan model")
        nav("predict")
        page_predict(df, crests, features, stamp)
    else:
        banner("Premier Insight", "Prediksi hasil Premier League dengan Explainable AI")
        nav("home")
        page_home(df, crests)

    st.markdown("---")
    st.caption("Premier Insight - Proyek Sains Data. Prediksi bersifat estimasi.")


if __name__ == "__main__":
    main()