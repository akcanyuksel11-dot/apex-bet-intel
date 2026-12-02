import math
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import requests
import numpy as np
import pandas as pd

TR_TZ = timezone(timedelta(hours=3))

ESPN_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json",
}

ESPN_LIG_HARITASI = {
    "türkiye süper lig": "tur.1",
    "trendyol süper lig": "tur.1",
    "süper lig": "tur.1",
    "türkiye 1. lig": "tur.2",
    "ingiltere premier": "eng.1",
    "premier lig": "eng.1",
    "premier league": "eng.1",
    "championship": "eng.2",
    "ispanya laliga": "esp.1",
    "la liga": "esp.1",
    "segunda": "esp.2",
    "italya serie a": "ita.1",
    "serie a": "ita.1",
    "serie b": "ita.2",
    "almanya bundesliga": "ger.1",
    "bundesliga": "ger.1",
    "2. bundesliga": "ger.2",
    "fransa ligue 1": "fra.1",
    "ligue 1": "fra.1",
    "ligue 2": "fra.2",
    "hollanda eredivisie": "ned.1",
    "eredivisie": "ned.1",
    "portekiz": "por.1",
    "belçika": "bel.1",
    "iskoçya": "sco.1",
    "brezilya": "bra.1",
    "arjantin": "arg.1",
    "şampiyonlar ligi": "uefa.champions",
    "avrupa ligi": "uefa.europa",
    "konferans ligi": "uefa.europa.conf",
}

TAKIM_SOZLUGU = {
    "manchester utd": "manchester united",
    "man utd": "manchester united",
    "man city": "manchester city",
    "nottm forest": "nottingham forest",
    "nott forest": "nottingham forest",
    "wolves": "wolverhampton",
    "spurs": "tottenham",
    "tottenham hotspur": "tottenham",
    "newcastle utd": "newcastle united",
    "west ham utd": "west ham united",
    "west ham": "west ham united",
    "sheffield utd": "sheffield united",
    "leeds utd": "leeds united",
    "inter milan": "inter",
    "internazionale": "inter",
    "ac milan": "milan",
    "as roma": "roma",
    "ss lazio": "lazio",
    "hellas verona": "verona",
    "atletico madrid": "atletico",
    "atl madrid": "atletico",
    "athletic bilbao": "athletic club",
    "real betis": "betis",
    "real sociedad": "sociedad",
    "bayern munich": "bayern munchen",
    "bayer leverkusen": "leverkusen",
    "borussia dortmund": "dortmund",
    "borussia monchengladbach": "monchengladbach",
    "eintracht frankfurt": "frankfurt",
    "rb leipzig": "leipzig",
    "paris saint germain": "psg",
    "paris sg": "psg",
    "olympique lyon": "lyon",
    "olympique marseille": "marseille",
    "istanbul basaksehir": "basaksehir",
    "rams basaksehir": "basaksehir",
    "fatih karagumruk": "karagumruk",
    "caykur rizespor": "rizespor",
    "kasimpasa": "kasimpasa",
    "eyupspor": "eyupspor",
    "goztepe": "goztepe",
    "samsunspor": "samsunspor",
    "gaziantep fk": "gaziantep",
    "adana demirspor": "adana demirspor",
    "atalanta bc": "atalanta",
    "sporting cp": "sporting lisbon",
}

_ESPN_BELLEK = {}


def takim_normalize(ad):
    if not ad:
        return ""
    s = str(ad).lower().strip()
    s = (
        s.replace("ı", "i")
        .replace("İ", "i")
        .replace("ğ", "g")
        .replace("ü", "u")
        .replace("ş", "s")
        .replace("ö", "o")
        .replace("ç", "c")
    )
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    for ek in [
        "fc", "fk", "sk", "jk", "as", "cf", "sc", "ac", "bc", "sv",
        "vfb", "tsg", "1", "04", "05", "1899", "1907", "1905", "1903",
    ]:
        s = re.sub(rf"\b{ek}\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return TAKIM_SOZLUGU.get(s, s)


def takim_eslesme_skoru(ad1, ad2):
    n1 = takim_normalize(ad1)
    n2 = takim_normalize(ad2)
    if not n1 or not n2:
        return 0.0
    if n1 == n2:
        return 1.0
    if n1 in n2 or n2 in n1:
        return 0.85
    k1 = set(n1.split())
    k2 = set(n2.split())
    if not k1 or not k2:
        return 0.0
    return len(k1 & k2) / len(k1 | k2)


def _espn_lig_kodu_bul(lig_adi):
    l = str(lig_adi or "").lower()
    if any(x in l for x in ["kadın", "women", "u19", "u21", "rezerv", "2. lig", "3. lig"]):
        return None
    for anahtar, kod in ESPN_LIG_HARITASI.items():
        if anahtar in l:
            return kod
    return None


def _espn_json_cek(url):
    try:
        r = requests.get(url, headers=ESPN_HEADERS, timeout=(2.5, 4.0))
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


def espn_lig_ozeti_getir(lig_adi):
    kod = _espn_lig_kodu_bul(lig_adi)
    if not kod:
        return {}

    simdi_ts = datetime.now().timestamp()
    if kod in _ESPN_BELLEK and (simdi_ts - _ESPN_BELLEK[kod]["ts"] < 1800):
        return _ESPN_BELLEK[kod]["veri"]

    url_st = f"https://site.api.espn.com/apis/v2/sports/soccer/{kod}/standings"
    url_sb = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{kod}/scoreboard"

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_st = ex.submit(_espn_json_cek, url_st)
        f_sb = ex.submit(_espn_json_cek, url_sb)
        v_st = f_st.result()
        v_sb = f_sb.result()

    takim_harita = {}
    if isinstance(v_st, dict):
        for child in v_st.get("children") or [v_st]:
            entries = ((child.get("standings") or {}).get("entries")) or []
            for idx, ent in enumerate(entries, start=1):
                t_obj = ent.get("team") or {}
                t_ad = t_obj.get("displayName") or t_obj.get("name") or ""
                norm = takim_normalize(t_ad)
                stats_map = {s.get("name"): s.get("value") for s in (ent.get("stats") or [])}
                takim_harita[norm] = {
                    "espn_ad": t_ad,
                    "sira": int(stats_map.get("rank") or idx),
                    "puan": int(stats_map.get("points") or 0),
                    "oynanan": int(stats_map.get("gamesPlayed") or 0),
                    "atilan": float(stats_map.get("pointsFor") or 0),
                    "yenilen": float(stats_map.get("pointsAgainst") or 0),
                    "form": "",
                    "sakatlar": [],
                }

    if isinstance(v_sb, dict):
        for ev in (v_sb.get("events") or []):
            comp = (ev.get("competitions") or [{}])[0]
            for c in (comp.get("competitors") or []):
                t_ad = (c.get("team") or {}).get("displayName") or ""
                norm = takim_normalize(t_ad)
                if norm not in takim_harita:
                    takim_harita[norm] = {
                        "espn_ad": t_ad,
                        "sira": None,
                        "puan": None,
                        "oynanan": 0,
                        "atilan": 0,
                        "yenilen": 0,
                        "form": "",
                        "sakatlar": [],
                    }
                if c.get("form"):
                    takim_harita[norm]["form"] = str(c.get("form"))

    _ESPN_BELLEK[kod] = {"ts": simdi_ts, "veri": takim_harita}
    return takim_harita


def poisson_olasiliklar(lam_ev, lam_dep):
    lam_ev = max(0.25, min(4.2, float(lam_ev or 1.35)))
    lam_dep = max(0.25, min(4.2, float(lam_dep or 1.15)))

    ms1 = msx = ms2 = 0.0
    u15 = u25 = u35 = 0.0
    kg_var = iy_05 = gol_2_3 = 0.0
    ev_05 = ev_15 = dep_05 = dep_15 = 0.0
    ms1_15 = ms2_15 = ms1_kg = ms2_kg = 0.0
    skor_olasilik = {}

    for i in range(7):
        pi = (math.exp(-lam_ev) * (lam_ev ** i)) / math.factorial(i)
        for j in range(7):
            pj = (math.exp(-lam_dep) * (lam_dep ** j)) / math.factorial(j)
            p = pi * pj
            tot = i + j
            skor_olasilik[f"{i}-{j}"] = round(p * 100.0, 2)

            if i > j:
                ms1 += p
                if tot >= 2:
                    ms1_15 += p
                if i >= 1 and j >= 1:
                    ms1_kg += p
            elif i == j:
                msx += p
            else:
                ms2 += p
                if tot >= 2:
                    ms2_15 += p
                if i >= 1 and j >= 1:
                    ms2_kg += p

            if tot >= 2:
                u15 += p
            if tot >= 3:
                u25 += p
            if tot <= 3:
                u35 += p
            if 2 <= tot <= 3:
                gol_2_3 += p
            if i >= 1 and j >= 1:
                kg_var += p
            if i >= 1:
                ev_05 += p
            if i >= 2:
                ev_15 += p
            if j >= 1:
                dep_05 += p
            if j >= 2:
                dep_15 += p
            if tot >= 1:
                iy_05 += p * 0.45

    top_skorlar = sorted(
        [(k, round(v, 1)) for k, v in skor_olasilik.items()],
        key=lambda x: x[1],
        reverse=True,
    )
    return {
        "MS1_%": round(ms1 * 100, 1),
        "MSX_%": round(msx * 100, 1),
        "MS2_%": round(ms2 * 100, 1),
        "U15_%": round(u15 * 100, 1),
        "U25_%": round(u25 * 100, 1),
        "A25_%": round((1.0 - u25) * 100, 1),
        "A35_%": round(u35 * 100, 1),
        "Gol_2_3_%": round(gol_2_3 * 100, 1),
        "KG_Var_%": round(kg_var * 100, 1),
        "KG_Yok_%": round((1.0 - kg_var) * 100, 1),
        "IY_05U_%": round(min(92.0, iy_05 * 100), 1),
        "Ev_05U_%": round(ev_05 * 100, 1),
        "Ev_15U_%": round(ev_15 * 100, 1),
        "Dep_05U_%": round(dep_05 * 100, 1),
        "Dep_15U_%": round(dep_15 * 100, 1),
        "MS1_15U_%": round(ms1_15 * 100, 1),
        "MS2_15U_%": round(ms2_15 * 100, 1),
        "MS1_KGV_%": round(ms1_kg * 100, 1),
        "MS2_KGV_%": round(ms2_kg * 100, 1),
        "Top_Skorlar": top_skorlar,
    }


def espn_ve_arsiv_tam_analiz(mac_bilgisi, df_gecmis=None):
    ev = str(mac_bilgisi.get("Ev") or "").strip()
    dep = str(mac_bilgisi.get("Dep") or "").strip()
    lig = str(mac_bilgisi.get("Lig") or "").strip()
    ev_norm = takim_normalize(ev)
    dep_norm = takim_normalize(dep)

    espn_harita = espn_lig_ozeti_getir(lig)
    ev_espn = espn_harita.get(ev_norm)
    dep_espn = espn_harita.get(dep_norm)
    if not ev_espn:
        for k, val in espn_harita.items():
            if takim_eslesme_skoru(ev_norm, k) >= 0.65:
                ev_espn = val
                break
    if not dep_espn:
        for k, val in espn_harita.items():
            if takim_eslesme_skoru(dep_norm, k) >= 0.65:
                dep_espn = val
                break

    ev_ic_at = 1.45
    ev_ic_ye = 1.05
    dep_dis_at = 1.10
    dep_dis_ye = 1.35
    ev_dinlenme = None
    dep_dinlenme = None
    yorgunluk_notu = []

    if df_gecmis is not None and not df_gecmis.empty:
        ev_col = df_gecmis["Ev_Norm"] if "Ev_Norm" in df_gecmis.columns else df_gecmis["Ev"].astype(str).apply(takim_normalize)
        dep_col = df_gecmis["Dep_Norm"] if "Dep_Norm" in df_gecmis.columns else df_gecmis["Dep"].astype(str).apply(takim_normalize)

        ev_ic_maclar = df_gecmis[ev_col == ev_norm].tail(15)
        dep_dis_maclar = df_gecmis[dep_col == dep_norm].tail(15)

        if not ev_ic_maclar.empty:
            ev_ic_at = round(float(ev_ic_maclar["MS_Ev"].mean()), 2)
            ev_ic_ye = round(float(ev_ic_maclar["MS_Dep"].mean()), 2)
        if not dep_dis_maclar.empty:
            dep_dis_at = round(float(dep_dis_maclar["MS_Dep"].mean()), 2)
            dep_dis_ye = round(float(dep_dis_maclar["MS_Ev"].mean()), 2)

        if "Tarih" in df_gecmis.columns:
            try:
                mac_dt = datetime.strptime(str(mac_bilgisi.get("Tarih") or ""), "%d.%m.%Y")
                ev_tum = df_gecmis[(ev_col == ev_norm) | (dep_col == ev_norm)].tail(10)
                dep_tum = df_gecmis[(ev_col == dep_norm) | (dep_col == dep_norm)].tail(10)
                if not ev_tum.empty:
                    son_ev_dt = pd.to_datetime(ev_tum["Tarih"], dayfirst=True, errors="coerce").max()
                    if pd.notna(son_ev_dt):
                        fark = (mac_dt - son_ev_dt.to_pydatetime()).days
                        if 1 <= fark <= 14:
                            ev_dinlenme = fark
                            if fark <= 3:
                                yorgunluk_notu.append(f"{ev} son maçını {fark} gün önce oynadı (yorgunluk riski)")
                if not dep_tum.empty:
                    son_dep_dt = pd.to_datetime(dep_tum["Tarih"], dayfirst=True, errors="coerce").max()
                    if pd.notna(son_dep_dt):
                        fark = (mac_dt - son_dep_dt.to_pydatetime()).days
                        if 1 <= fark <= 14:
                            dep_dinlenme = fark
                            if fark <= 3:
                                yorgunluk_notu.append(f"{dep} son maçını {fark} gün önce oynadı (deplasman yorgunluğu)")
            except Exception:
                pass

    if ev_espn and ev_espn.get("oynanan", 0) >= 3:
        oy = ev_espn["oynanan"]
        ev_ic_at = round(0.55 * ev_ic_at + 0.45 * (ev_espn["atilan"] / oy) * 1.12, 2)
        ev_ic_ye = round(0.55 * ev_ic_ye + 0.45 * (ev_espn["yenilen"] / oy) * 0.90, 2)
    if dep_espn and dep_espn.get("oynanan", 0) >= 3:
        oy = dep_espn["oynanan"]
        dep_dis_at = round(0.55 * dep_dis_at + 0.45 * (dep_espn["atilan"] / oy) * 0.88, 2)
        dep_dis_ye = round(0.55 * dep_dis_ye + 0.45 * (dep_espn["yenilen"] / oy) * 1.10, 2)

    lam_ev = (ev_ic_at + dep_dis_ye) / 2.0
    lam_dep = (dep_dis_at + ev_ic_ye) / 2.0

    o1 = mac_bilgisi.get("Oran_1")
    o2 = mac_bilgisi.get("Oran_2")
    try:
        if o1 and o2 and float(o1) > 1.01 and float(o2) > 1.01:
            oran_oran = float(o2) / float(o1)
            lam_ev = 0.65 * lam_ev + 0.35 * (1.35 * (oran_oran ** 0.32))
            lam_dep = 0.65 * lam_dep + 0.35 * (1.15 * ((1.0 / oran_oran) ** 0.32))
    except Exception:
        pass

    if ev_dinlenme and ev_dinlenme <= 3:
        lam_ev *= 0.94
    if dep_dinlenme and dep_dinlenme <= 3:
        lam_dep *= 0.93

    lam_ev = round(float(np.clip(lam_ev, 0.45, 3.60)), 2)
    lam_dep = round(float(np.clip(lam_dep, 0.35, 3.30)), 2)

    kaynak_etiket = (
        "ESPN Canlı API + İç/Dış Saha Arşivi"
        if (ev_espn or dep_espn)
        else "İç/Dış Saha Arşivi + Canlı Oran Dengesi"
    )

    return {
        "kaynak": kaynak_etiket,
        "ev_sira": ev_espn.get("sira") if ev_espn else None,
        "ev_puan": ev_espn.get("puan") if ev_espn else None,
        "dep_sira": dep_espn.get("sira") if dep_espn else None,
        "dep_puan": dep_espn.get("puan") if dep_espn else None,
        "ev_form": ev_espn.get("form", "") if ev_espn else "",
        "dep_form": dep_espn.get("form", "") if dep_espn else "",
        "ev_atilan_ort": ev_ic_at,
        "ev_yenilen_ort": ev_ic_ye,
        "dep_atilan_ort": dep_dis_at,
        "dep_yenilen_ort": dep_dis_ye,
        "lambda_ev": lam_ev,
        "lambda_dep": lam_dep,
        "toplam_gol_beklenti": round(lam_ev + lam_dep, 2),
        "yorgunluk_notu": " | ".join(yorgunluk_notu) if yorgunluk_notu else "Normal dinlenme süresi",
    }
