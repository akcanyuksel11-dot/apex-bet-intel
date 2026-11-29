import io
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
import requests
import pandas as pd

TR_TZ = timezone(timedelta(hours=3))
EKSTRA_CACHE_YOLU = "ekstra_maclar_cache.parquet"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0"}

FOOTBALL_DATA_KODLARI = [
    ("E0", "İngiltere Premier Lig"),
    ("E1", "İngiltere Championship"),
    ("SP1", "İspanya La Liga"),
    ("I1", "İtalya Serie A"),
    ("D1", "Almanya Bundesliga"),
    ("F1", "Fransa Ligue 1"),
    ("T1", "Türkiye Süper Lig"),
    ("N1", "Hollanda Eredivisie"),
    ("P1", "Portekiz Primeira Liga"),
    ("B1", "Belçika Pro League"),
    ("SC0", "İskoçya Premiership"),
    ("G1", "Yunanistan Süper Lig"),
]

OPENFOOTBALL_DOSYALAR = [
    ("2026-27/en.1.json", "İngiltere Premier Lig"),
    ("2026-27/es.1.json", "İspanya La Liga"),
    ("2026-27/it.1.json", "İtalya Serie A"),
    ("2026-27/de.1.json", "Almanya Bundesliga"),
    ("2026-27/fr.1.json", "Fransa Ligue 1"),
    ("2025-26/en.1.json", "İngiltere Premier Lig"),
    ("2025-26/es.1.json", "İspanya La Liga"),
    ("2025-26/it.1.json", "İtalya Serie A"),
    ("2025-26/de.1.json", "Almanya Bundesliga"),
    ("2025-26/fr.1.json", "Fransa Ligue 1"),
]

ESPN_GECMIS_LIGLER = [
    ("eng.1", "İngiltere Premier Lig"),
    ("esp.1", "İspanya La Liga"),
    ("ita.1", "İtalya Serie A"),
    ("ger.1", "Almanya Bundesliga"),
    ("fra.1", "Fransa Ligue 1"),
    ("tur.1", "Türkiye Süper Lig"),
    ("uefa.champions", "UEFA Şampiyonlar Ligi"),
    ("uefa.europa", "UEFA Avrupa Ligi"),
    ("ned.1", "Hollanda Eredivisie"),
    ("por.1", "Portekiz Primeira Liga"),
]


def _tarih_normalize(val):
    s = str(val).strip()
    for fmt in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d", "%d.%m.%Y"):
        try:
            return datetime.strptime(s[:10], fmt).strftime("%d.%m.%Y")
        except Exception:
            continue
    return s


def _football_data_cek():
    kayitlar = []
    for sezon in ["2627", "2526"]:
        for kod, lig_adi in FOOTBALL_DATA_KODLARI:
            url = f"https://www.football-data.co.uk/mmz4281/{sezon}/{kod}.csv"
            try:
                r = requests.get(url, headers=HEADERS, timeout=10)
                if r.status_code != 200 or len(r.text) < 100:
                    continue
                df_c = pd.read_csv(io.StringIO(r.text), on_bad_lines="skip")
                if not {"HomeTeam", "AwayTeam", "FTHG", "FTAG"}.issubset(df_c.columns):
                    continue
                df_c = df_c.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"])
                for _, row in df_c.iterrows():
                    ms_ev = int(float(row["FTHG"]))
                    ms_dep = int(float(row["FTAG"]))
                    iy_ev = int(float(row["HTHG"])) if pd.notna(row.get("HTHG")) else 0
                    iy_dep = int(float(row["HTAG"])) if pd.notna(row.get("HTAG")) else 0

                    ms_son = "H" if ms_ev > ms_dep else ("A" if ms_dep > ms_ev else "D")
                    iy_son = ("H" if iy_ev > iy_dep else ("A" if iy_dep > iy_ev else "D")) if pd.notna(row.get("HTHG")) else "?"

                    o1 = float(row["B365H"]) if pd.notna(row.get("B365H")) and float(row["B365H"]) > 1.01 else 2.35
                    ox = float(row["B365D"]) if pd.notna(row.get("B365D")) and float(row["B365D"]) > 1.01 else 3.30
                    o2 = float(row["B365A"]) if pd.notna(row.get("B365A")) and float(row["B365A"]) > 1.01 else 2.95

                    korner = (float(row["HC"]) + float(row["AC"])) if pd.notna(row.get("HC")) and pd.notna(row.get("AC")) else None
                    kart = None
                    if pd.notna(row.get("HY")) and pd.notna(row.get("AY")):
                        kart = float(row["HY"]) + float(row["AY"]) + float(row.get("HR", 0) or 0) + float(row.get("AR", 0) or 0)

                    kayitlar.append({
                        "Tarih": _tarih_normalize(row.get("Date", "")),
                        "Lig": lig_adi,
                        "Ev": str(row["HomeTeam"]).strip(),
                        "Dep": str(row["AwayTeam"]).strip(),
                        "IY_Ev": iy_ev,
                        "IY_Dep": iy_dep,
                        "MS_Ev": ms_ev,
                        "MS_Dep": ms_dep,
                        "MS_Sonuc": ms_son,
                        "IY_Sonuc": iy_son,
                        "Toplam_Gol": ms_ev + ms_dep,
                        "IY_Toplam_Gol": iy_ev + iy_dep,
                        "KG_Var": bool(ms_ev > 0 and ms_dep > 0),
                        "Oran_1": o1,
                        "Oran_X": ox,
                        "Oran_2": o2,
                        "Toplam_Korner": korner,
                        "Toplam_Kart": kart,
                    })
            except Exception:
                continue
    return kayitlar


def _espn_son_45_gun_cek():
    kayitlar = []
    simdi = datetime.now(TR_TZ).replace(tzinfo=None)
    bas = (simdi - timedelta(days=45)).strftime("%Y%m%d")
    bit = simdi.strftime("%Y%m%d")

    def lig_cek(slug, lig_adi):
        out = []
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={bas}-{bit}&limit=300"
        try:
            r = requests.get(url, headers=HEADERS, timeout=12)
            if r.status_code != 200:
                return out
            for ev in r.json().get("events", []):
                comps = ev.get("competitions", [])
                if not comps:
                    continue
                comp = comps[0]
                if comp.get("status", {}).get("type", {}).get("state") != "post":
                    continue
                ev_t = dep_t = ""
                ms_ev = ms_dep = None
                for c in comp.get("competitors", []):
                    ad = str(c.get("team", {}).get("displayName") or "").strip()
                    try:
                        sk = int(float(c.get("score")))
                    except Exception:
                        sk = None
                    if c.get("homeAway") == "home":
                        ev_t, ms_ev = ad, sk
                    elif c.get("homeAway") == "away":
                        dep_t, ms_dep = ad, sk
                if not ev_t or not dep_t or ms_ev is None or ms_dep is None:
                    continue
                try:
                    dt_tr = datetime.fromisoformat(str(ev.get("date")).replace("Z", "+00:00")).astimezone(TR_TZ)
                    t_str = dt_tr.strftime("%d.%m.%Y")
                except Exception:
                    t_str = ""
                ms_son = "H" if ms_ev > ms_dep else ("A" if ms_dep > ms_ev else "D")
                out.append({
                    "Tarih": t_str,
                    "Lig": lig_adi,
                    "Ev": ev_t,
                    "Dep": dep_t,
                    "IY_Ev": 0,
                    "IY_Dep": 0,
                    "MS_Ev": ms_ev,
                    "MS_Dep": ms_dep,
                    "MS_Sonuc": ms_son,
                    "IY_Sonuc": "?",
                    "Toplam_Gol": ms_ev + ms_dep,
                    "IY_Toplam_Gol": 0,
                    "KG_Var": bool(ms_ev > 0 and ms_dep > 0),
                    "Oran_1": 2.35,
                    "Oran_X": 3.30,
                    "Oran_2": 2.95,
                    "Toplam_Korner": None,
                    "Toplam_Kart": None,
                })
        except Exception:
            pass
        return out

    with ThreadPoolExecutor(max_workers=8) as pool:
        for f in as_completed([pool.submit(lig_cek, s, l) for s, l in ESPN_GECMIS_LIGLER]):
            try:
                kayitlar.extend(f.result())
            except Exception:
                pass
    return kayitlar


def _openfootball_cek():
    kayitlar = []
    for yol, lig_adi in OPENFOOTBALL_DOSYALAR:
        url = f"https://raw.githubusercontent.com/openfootball/football.json/master/{yol}"
        try:
            r = requests.get(url, headers=HEADERS, timeout=10)
            if r.status_code != 200:
                continue
            for m in r.json().get("matches", []):
                ft = (m.get("score") or {}).get("ft")
                if not ft or len(ft) < 2:
                    continue
                ms_ev, ms_dep = int(ft[0]), int(ft[1])
                ht = (m.get("score") or {}).get("ht")
                iy_ev = int(ht[0]) if ht and len(ht) >= 2 else 0
                iy_dep = int(ht[1]) if ht and len(ht) >= 2 else 0
                ms_son = "H" if ms_ev > ms_dep else ("A" if ms_dep > ms_ev else "D")
                iy_son = ("H" if iy_ev > iy_dep else ("A" if iy_dep > iy_ev else "D")) if ht else "?"
                kayitlar.append({
                    "Tarih": _tarih_normalize(m.get("date", "")),
                    "Lig": lig_adi,
                    "Ev": str(m.get("team1", "")).strip(),
                    "Dep": str(m.get("team2", "")).strip(),
                    "IY_Ev": iy_ev,
                    "IY_Dep": iy_dep,
                    "MS_Ev": ms_ev,
                    "MS_Dep": ms_dep,
                    "MS_Sonuc": ms_son,
                    "IY_Sonuc": iy_son,
                    "Toplam_Gol": ms_ev + ms_dep,
                    "IY_Toplam_Gol": iy_ev + iy_dep,
                    "KG_Var": bool(ms_ev > 0 and ms_dep > 0),
                    "Oran_1": 2.35,
                    "Oran_X": 3.30,
                    "Oran_2": 2.95,
                    "Toplam_Korner": None,
                    "Toplam_Kart": None,
                })
        except Exception:
            continue
    return kayitlar


def havuzu_guncelle_ve_birlestir(df_ana, zorla_yenile=False):
    """
    Ana parquet veritabanina 3 ekstra kaynaktan (Football-Data.co.uk, ESPN Son 45 Gun,
    OpenFootball JSON) oynanmis guncel maclari ekleyip tekillestirir.
    """
    ekstra_df = pd.DataFrame()

    if not zorla_yenile and os.path.exists(EKSTRA_CACHE_YOLU):
        try:
            ekstra_df = pd.read_parquet(EKSTRA_CACHE_YOLU)
        except Exception:
            ekstra_df = pd.DataFrame()

    if ekstra_df.empty or zorla_yenile:
        fd_maclar = _football_data_cek()
        espn_maclar = _espn_son_45_gun_cek()
        of_maclar = _openfootball_cek()
        tum_yeni = fd_maclar + espn_maclar + of_maclar
        if tum_yeni:
            ekstra_df = pd.DataFrame(tum_yeni)
            try:
                ekstra_df.to_parquet(EKSTRA_CACHE_YOLU, index=False)
            except Exception:
                pass

    if ekstra_df.empty:
        return df_ana, 0

    for col in ["Oran_1", "Oran_X", "Oran_2", "Toplam_Korner", "Toplam_Kart"]:
        if col in ekstra_df.columns:
            ekstra_df[col] = pd.to_numeric(ekstra_df[col], errors="coerce")
    if "KG_Var" in ekstra_df.columns:
        ekstra_df["KG_Var"] = ekstra_df["KG_Var"].astype(bool)

    birlesik = pd.concat([df_ana, ekstra_df], ignore_index=True)
    birlesik["_anahtar"] = (
        birlesik["Tarih"].astype(str).str.strip()
        + "_"
        + birlesik["Ev"].astype(str).str.lower().str.strip()
        + "_"
        + birlesik["Dep"].astype(str).str.lower().str.strip()
    )
    birlesik = birlesik.drop_duplicates(subset=["_anahtar"], keep="last").drop(columns=["_anahtar"]).reset_index(drop=True)
    eklenen_sayisi = max(0, len(birlesik) - len(df_ana))
    return birlesik, eklenen_sayisi