import math
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
import requests

try:
    import cloudscraper
    _SCRAPER = cloudscraper.create_scraper(browser={"browser": "chrome", "platform": "windows", "mobile": False})
except Exception:
    _SCRAPER = None

TR_TZ = timezone(timedelta(hours=3))

SOFA_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "*/*",
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
    "Origin": "https://www.sofascore.com",
    "Referer": "https://www.sofascore.com/",
}

_SOFA_CACHE = {}


def _sofa_get(yol, timeout=10):
    url = yol if yol.startswith("http") else f"https://api.sofascore.com/api/v1{yol}"
    if url in _SOFA_CACHE:
        return _SOFA_CACHE[url]

    for istemci in ([_SCRAPER, requests] if _SCRAPER else [requests]):
        try:
            r = istemci.get(url, headers=SOFA_HEADERS, timeout=timeout)
            if r.status_code == 200:
                veri = r.json()
                _SOFA_CACHE[url] = veri
                return veri
        except Exception:
            continue
    return {}


def _takim_normalize(ad):
    if not ad:
        return ""
    s = str(ad).lower().strip()
    tr_map = str.maketrans("şğüöçıİ", "sguocii")
    s = s.translate(tr_map)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    kisaltmalar = [
        (r"\bman\.?\s*city\b", "manchester city"),
        (r"\bman\.?\s*utd\b|\bman\.?\s*united\b", "manchester united"),
        (r"\bb\.?\s*munih\b|\bbayern munih\b", "bayern munchen"),
        (r"\bb\.?\s*dortmund\b", "borussia dortmund"),
        (r"\batl\.?\s*madrid\b", "atletico madrid"),
        (r"\bsp\.?\s*lisbon\b|\bsporting cp\b", "sporting"),
        (r"\bpsg\b", "paris saint germain"),
        (r"\binter milan\b", "inter"),
        (r"\bfc\b|\bfk\b|\bsk\b|\bjk\b|\bac\b|\bas\b|\bcd\b|\bcf\b|\bsc\b|\bafc\b|\brc\b|\bud\b|\bsv\b|\bvfb\b|\bvfl\b", " "),
    ]
    for pat, rep in kisaltmalar:
        s = re.sub(pat, rep, s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


def _takim_eslesme_skoru(ad1, ad2):
    n1 = _takim_normalize(ad1)
    n2 = _takim_normalize(ad2)
    if not n1 or not n2:
        return 0.0
    if n1 == n2 or n1 in n2 or n2 in n1:
        return 1.0
    t1 = set(n1.split())
    t2 = set(n2.split())
    if not t1 or not t2:
        return 0.0
    kesisim = len(t1 & t2)
    if kesisim > 0:
        return kesisim / max(len(t1), len(t2))
    # Ilk 5 harf benzerligi
    if len(n1) >= 5 and len(n2) >= 5 and n1[:5] == n2[:5]:
        return 0.75
    return 0.0


def sofascore_gunluk_etkinlikler(tarih_yyyy_mm_dd):
    veri = _sofa_get(f"/sport/football/scheduled-events/{tarih_yyyy_mm_dd}")
    return veri.get("events") or []


def sofascore_mac_ara_ve_eslestir(ev_ad, dep_ad, tarih_dd_mm_yyyy="", mac_zamani=None):
    """
    Nesine macini Sofascore veritabanindaki gercek event_id, takim ID'leri ve sezon ID'si ile eslestirir.
    """
    tarihler = []
    if mac_zamani is not None:
        try:
            tarihler.append(mac_zamani.strftime("%Y-%m-%d"))
            tarihler.append((mac_zamani - timedelta(days=1)).strftime("%Y-%m-%d"))
        except Exception:
            pass
    elif tarih_dd_mm_yyyy:
        try:
            dt = datetime.strptime(str(tarih_dd_mm_yyyy)[:10], "%d.%m.%Y")
            tarihler.append(dt.strftime("%Y-%m-%d"))
            tarihler.append((dt - timedelta(days=1)).strftime("%Y-%m-%d"))
        except Exception:
            pass

    if not tarihler:
        simdi = datetime.now(TR_TZ).replace(tzinfo=None)
        tarihler = [simdi.strftime("%Y-%m-%d"), (simdi + timedelta(days=1)).strftime("%Y-%m-%d")]

    en_iyi_ev = None
    en_iyi_skor = 0.0

    for t_str in dict.fromkeys(tarihler):
        for ev in sofascore_gunluk_etkinlikler(t_str):
            h_name = (ev.get("homeTeam") or {}).get("name", "")
            a_name = (ev.get("awayTeam") or {}).get("name", "")
            s_ev = _takim_eslesme_skoru(ev_ad, h_name)
            s_dep = _takim_eslesme_skoru(dep_ad, a_name)
            toplam = (s_ev + s_dep) / 2.0
            if s_ev >= 0.5 and s_dep >= 0.5 and toplam > en_iyi_skor:
                en_iyi_skor = toplam
                en_iyi_ev = ev

    # Gunluk programda bulunamazsa Sofascore Search API uzerinden ara
    if en_iyi_ev is None:
        sorgu = requests.utils.quote(f"{ev_ad} {dep_ad}")
        arama = _sofa_get(f"/search/all?q={sorgu}")
        for item in (arama.get("results") or []):
            if item.get("type") == "event":
                ev = item.get("entity") or {}
                h_name = (ev.get("homeTeam") or {}).get("name", "")
                a_name = (ev.get("awayTeam") or {}).get("name", "")
                if _takim_eslesme_skoru(ev_ad, h_name) >= 0.5 and _takim_eslesme_skoru(dep_ad, a_name) >= 0.5:
                    en_iyi_ev = ev
                    break

    if not en_iyi_ev:
        return {}

    tourn = en_iyi_ev.get("tournament") or {}
    ut = tourn.get("uniqueTournament") or {}
    season = en_iyi_ev.get("season") or {}
    home_t = en_iyi_ev.get("homeTeam") or {}
    away_t = en_iyi_ev.get("awayTeam") or {}

    return {
        "sofa_event_id": en_iyi_ev.get("id"),
        "sofa_home_id": home_t.get("id"),
        "sofa_away_id": away_t.get("id"),
        "sofa_home_name": home_t.get("name", ev_ad),
        "sofa_away_name": away_t.get("name", dep_ad),
        "sofa_ut_id": ut.get("id"),
        "sofa_season_id": season.get("id"),
        "sofa_lig": ut.get("name") or tourn.get("name", ""),
    }


def _takim_son_maclar_ozet(team_id):
    if not team_id:
        return {}
    veri = _sofa_get(f"/team/{team_id}/events/last/0")
    events = [e for e in (veri.get("events") or []) if (e.get("status") or {}).get("type") == "finished"]
    son_5 = events[-5:] if len(events) >= 5 else events
    if not son_5:
        return {}

    atilan = yenilen = puan = ust25 = kg_var = 0
    form_harfler = []
    for e in son_5:
        h_id = (e.get("homeTeam") or {}).get("id")
        hs = int((e.get("homeScore") or {}).get("current", 0) or 0)
        as_ = int((e.get("awayScore") or {}).get("current", 0) or 0)
        if h_id == team_id:
            att, yed = hs, as_
        else:
            att, yed = as_, hs
        atilan += att
        yenilen += yed
        if att + yed >= 3:
            ust25 += 1
        if att > 0 and yed > 0:
            kg_var += 1
        if att > yed:
            puan += 3
            form_harfler.append("G")
        elif att == yed:
            puan += 1
            form_harfler.append("B")
        else:
            form_harfler.append("M")

    n = len(son_5)
    return {
        "form_str": "-".join(form_harfler),
        "son5_puan": puan,
        "son5_atilan_ort": round(atilan / n, 2),
        "son5_yenilen_ort": round(yenilen / n, 2),
        "son5_ust25_%": round((ust25 / n) * 100, 1),
        "son5_kg_%": round((kg_var / n) * 100, 1),
    }


def _takim_sezon_istatistik(team_id, ut_id, season_id):
    if not (team_id and ut_id and season_id):
        return {}
    veri = _sofa_get(f"/team/{team_id}/unique-tournament/{ut_id}/season/{season_id}/statistics/overall")
    st = veri.get("statistics") or {}
    if not st:
        return {}
    mac_sayisi = max(1, int(st.get("matches", 1) or 1))
    gol_atilan = float(st.get("goalsScored", 0) or 0)
    gol_yenilen = float(st.get("goalsConceded", 0) or 0)
    korner = float(st.get("corners", 0) or 0)
    sut = float(st.get("shots", 0) or 0)
    isabetli_sut = float(st.get("shotsOnTarget", 0) or 0)
    top_sahip = float(st.get("ballPossession", 50) or 50)
    buyuk_sans = float(st.get("bigChances", 0) or 0)
    sari_kart = float(st.get("yellowCards", 0) or 0)
    orta = float(st.get("crosses", 0) or 0)
    ceza_ici_sut = float(st.get("shotsInsideBox", 0) or 0)

    baski_tarzi = "Kanat & Korner Yoğunluklu" if (korner / mac_sayisi) >= 5.5 or (orta / mac_sayisi) >= 16 else (
        "Ceza Sahası İçi Kısa Pas" if (ceza_ici_sut / max(1.0, sut)) >= 0.62 else "Dengeli / Geçiş Oyunu"
    )

    return {
        "mac_sayisi": mac_sayisi,
        "sezon_atilan_ort": round(gol_atilan / mac_sayisi, 2),
        "sezon_yenilen_ort": round(gol_yenilen / mac_sayisi, 2),
        "korner_ort": round(korner / mac_sayisi, 2),
        "sut_ort": round(sut / mac_sayisi, 1),
        "isabetli_sut_ort": round(isabetli_sut / mac_sayisi, 1),
        "topa_sahip_%": round(top_sahip, 1),
        "buyuk_sans_ort": round(buyuk_sans / mac_sayisi, 2),
        "kart_ort": round(sari_kart / mac_sayisi, 2),
        "isi_haritasi_egilim": baski_tarzi,
    }


def _takim_en_iyi_oyuncular(team_id, ut_id, season_id):
    if not (team_id and ut_id and season_id):
        return {"golculer": [], "asistciler": []}
    veri = _sofa_get(f"/team/{team_id}/unique-tournament/{ut_id}/season/{season_id}/top-players/overall")
    top_p = veri.get("topPlayers") or {}

    golculer = []
    for item in (top_p.get("goals") or [])[:3]:
        p = item.get("player") or {}
        st = item.get("statistics") or {}
        if p.get("name"):
            golculer.append(f"{p['name']} ({st.get('goals', 0)} gol)")

    asistciler = []
    for item in (top_p.get("assists") or [])[:2]:
        p = item.get("player") or {}
        st = item.get("statistics") or {}
        if p.get("name"):
            asistciler.append(f"{p['name']} ({st.get('assists', 0)} asist)")

    return {"golculer": golculer, "asistciler": asistciler}


def sofascore_tam_analiz_paketi(mac_bilgisi):
    """
    Bir mac icin Sofascore'daki tum verileri (Puan durumu, form, sezon gol/korner/sut/topa sahip olma,
    isi haritasi baski egilimi, H2H, golcu ve asistci oyuncular) paralel olarak ceker ve
    Poisson gol/korner beklentilerini uretir.
    """
    ev_ad = mac_bilgisi.get("Ev", "")
    dep_ad = mac_bilgisi.get("Dep", "")
    tarih = mac_bilgisi.get("Tarih", "")
    mac_z = mac_bilgisi.get("Mac_Zamani")

    meta = {
        "sofa_event_id": mac_bilgisi.get("sofa_event_id"),
        "sofa_home_id": mac_bilgisi.get("sofa_home_id"),
        "sofa_away_id": mac_bilgisi.get("sofa_away_id"),
        "sofa_ut_id": mac_bilgisi.get("sofa_ut_id"),
        "sofa_season_id": mac_bilgisi.get("sofa_season_id"),
    }
    if not meta.get("sofa_event_id"):
        meta = sofascore_mac_ara_ve_eslestir(ev_ad, dep_ad, tarih, mac_z)

    ev_id = meta.get("sofa_home_id")
    dep_id = meta.get("sofa_away_id")
    ut_id = meta.get("sofa_ut_id")
    season_id = meta.get("sofa_season_id")
    event_id = meta.get("sofa_event_id")

    pregame = {}
    h2h_ozet = ""
    ev_son5 = {}
    dep_son5 = {}
    ev_sezon = {}
    dep_sezon = {}
    ev_oyuncu = {"golculer": [], "asistciler": []}
    dep_oyuncu = {"golculer": [], "asistciler": []}

    with ThreadPoolExecutor(max_workers=8) as pool:
        f_pre = pool.submit(_sofa_get, f"/event/{event_id}/pregame-form") if event_id else None
        f_h2h = pool.submit(_sofa_get, f"/event/{event_id}/h2h") if event_id else None
        f_e5 = pool.submit(_takim_son_maclar_ozet, ev_id)
        f_d5 = pool.submit(_takim_son_maclar_ozet, dep_id)
        f_es = pool.submit(_takim_sezon_istatistik, ev_id, ut_id, season_id)
        f_ds = pool.submit(_takim_sezon_istatistik, dep_id, ut_id, season_id)
        f_eo = pool.submit(_takim_en_iyi_oyuncular, ev_id, ut_id, season_id)
        f_do = pool.submit(_takim_en_iyi_oyuncular, dep_id, ut_id, season_id)

        if f_pre:
            pregame = f_pre.result() or {}
        if f_h2h:
            h2h_raw = (f_h2h.result() or {}).get("teamDuel") or {}
            if h2h_raw:
                h2h_ozet = f"Ev {h2h_raw.get('homeWins', 0)}G - {h2h_raw.get('draws', 0)}B - Dep {h2h_raw.get('awayWins', 0)}G"
        ev_son5 = f_e5.result() or {}
        dep_son5 = f_d5.result() or {}
        ev_sezon = f_es.result() or {}
        dep_sezon = f_ds.result() or {}
        ev_oyuncu = f_eo.result() or ev_oyuncu
        dep_oyuncu = f_do.result() or dep_oyuncu

    hp = pregame.get("homeTeam") or {}
    ap = pregame.get("awayTeam") or {}

    ev_sira = hp.get("position", "-")
    dep_sira = ap.get("position", "-")
    ev_puan = hp.get("value", "-")
    dep_puan = ap.get("value", "-")
    ev_rating = hp.get("avgRating", "-")
    dep_rating = ap.get("avgRating", "-")
    ev_form = "-".join(hp.get("form") or []) or ev_son5.get("form_str", "-")
    dep_form = "-".join(ap.get("form") or []) or dep_son5.get("form_str", "-")

    # Sofascore verilerinden gercekci xG / Gol Beklentisi (Lambda) hesabi
    ev_att = ev_sezon.get("sezon_atilan_ort") or ev_son5.get("son5_atilan_ort") or 1.38
    ev_def = ev_sezon.get("sezon_yenilen_ort") or ev_son5.get("son5_yenilen_ort") or 1.15
    dep_att = dep_sezon.get("sezon_atilan_ort") or dep_son5.get("son5_atilan_ort") or 1.18
    dep_def = dep_sezon.get("sezon_yenilen_ort") or dep_son5.get("son5_yenilen_ort") or 1.32

    # Son 5 mac form ivmesiyle harmanla
    if ev_son5.get("son5_atilan_ort") is not None:
        ev_att = 0.6 * ev_att + 0.4 * ev_son5["son5_atilan_ort"]
    if dep_son5.get("son5_atilan_ort") is not None:
        dep_att = 0.6 * dep_att + 0.4 * dep_son5["son5_atilan_ort"]

    lambda_ev = round(max(0.45, min(3.40, ((ev_att + dep_def) / 2.0) * 1.08)), 2)
    lambda_dep = round(max(0.35, min(3.10, ((dep_att + ev_def) / 2.0) * 0.94)), 2)

    ev_korner = ev_sezon.get("korner_ort", 5.1)
    dep_korner = dep_sezon.get("korner_ort", 4.4)
    toplam_korner_beklenti = round(ev_korner + dep_korner, 1)

    veri_bulundu = bool(event_id or ev_sezon or ev_son5)

    return {
        "veri_bulundu": veri_bulundu,
        "ev_sira": ev_sira,
        "dep_sira": dep_sira,
        "ev_puan": ev_puan,
        "dep_puan": dep_puan,
        "ev_rating": ev_rating,
        "dep_rating": dep_rating,
        "ev_form": ev_form,
        "dep_form": dep_form,
        "lambda_ev": lambda_ev,
        "lambda_dep": lambda_dep,
        "toplam_gol_beklenti": round(lambda_ev + lambda_dep, 2),
        "ev_korner_ort": ev_korner,
        "dep_korner_ort": dep_korner,
        "toplam_korner_beklenti": toplam_korner_beklenti,
        "ev_sut_ort": ev_sezon.get("sut_ort", "-"),
        "dep_sut_ort": dep_sezon.get("sut_ort", "-"),
        "ev_isabet_ort": ev_sezon.get("isabetli_sut_ort", "-"),
        "dep_isabet_ort": dep_sezon.get("isabetli_sut_ort", "-"),
        "ev_top_sahip": ev_sezon.get("topa_sahip_%", "-"),
        "dep_top_sahip": dep_sezon.get("topa_sahip_%", "-"),
        "ev_isi_egilim": ev_sezon.get("isi_haritasi_egilim", "Dengeli"),
        "dep_isi_egilim": dep_sezon.get("isi_haritasi_egilim", "Dengeli"),
        "ev_golculer": ev_oyuncu.get("golculer", []),
        "ev_asistciler": ev_oyuncu.get("asistciler", []),
        "dep_golculer": dep_oyuncu.get("golculer", []),
        "dep_asistciler": dep_oyuncu.get("asistciler", []),
        "h2h_ozet": h2h_ozet or "Veri yok",
        "ev_son5": ev_son5,
        "dep_son5": dep_son5,
    }


def poisson_olasiliklar(lambda_ev, lambda_dep):
    """
    Sofascore gol beklentilerinden (lambda_ev, lambda_dep) tum marketlerin
    gercek matematiksel olasiliklarini (%55 bilesen icin) uretir.
    """
    max_g = 7
    p_ev = [math.exp(-lambda_ev) * (lambda_ev ** k) / math.factorial(k) for k in range(max_g + 1)]
    p_dep = [math.exp(-lambda_dep) * (lambda_dep ** k) / math.factorial(k) for k in range(max_g + 1)]

    p1 = px = p2 = 0.0
    p_u15 = p_u25 = p_a25 = p_a35 = p_gol_2_3 = 0.0
    p_kg_var = p_ev_15u = p_dep_15u = 0.0
    p_ms1_u15 = p_ms2_u15 = p_ms1_kg = p_ms2_kg = 0.0
    skor_harita = {}

    for i in range(max_g + 1):
        for j in range(max_g + 1):
            prob = p_ev[i] * p_dep[j]
            skor_harita[f"{i}-{j}"] = prob
            if i > j:
                p1 += prob
            elif i == j:
                px += prob
            else:
                p2 += prob

            top = i + j
            if top >= 2:
                p_u15 += prob
            if top >= 3:
                p_u25 += prob
            if top <= 2:
                p_a25 += prob
            if top <= 3:
                p_a35 += prob
            if 2 <= top <= 3:
                p_gol_2_3 += prob
            if i > 0 and j > 0:
                p_kg_var += prob
            if i >= 2:
                p_ev_15u += prob
            if j >= 2:
                p_dep_15u += prob
            if i > j and top >= 2:
                p_ms1_u15 += prob
            if j > i and top >= 2:
                p_ms2_u15 += prob
            if i > j and i > 0 and j > 0:
                p_ms1_kg += prob
            if j > i and i > 0 and j > 0:
                p_ms2_kg += prob

    # Ilk yari gol beklentisi (~%44)
    l_iy = (lambda_ev + lambda_dep) * 0.44
    p_iy_u05 = (1.0 - math.exp(-l_iy)) * 100.0
    p_ev_yari_kaz = min(88.0, (p1 * 100.0) * 1.12)
    p_dep_yari_kaz = min(88.0, (p2 * 100.0) * 1.12)

    sirali_skorlar = sorted(skor_harita.items(), key=lambda x: x[1], reverse=True)[:3]

    return {
        "MS1_%": p1 * 100.0,
        "MSX_%": px * 100.0,
        "MS2_%": p2 * 100.0,
        "U15_%": p_u15 * 100.0,
        "U25_%": p_u25 * 100.0,
        "A25_%": p_a25 * 100.0,
        "A35_%": p_a35 * 100.0,
        "Gol_2_3_%": p_gol_2_3 * 100.0,
        "KG_Var_%": p_kg_var * 100.0,
        "KG_Yok_%": (1.0 - p_kg_var) * 100.0,
        "Ev_15U_%": p_ev_15u * 100.0,
        "Dep_15U_%": p_dep_15u * 100.0,
        "MS1_15U_%": p_ms1_u15 * 100.0,
        "MS2_15U_%": p_ms2_u15 * 100.0,
        "MS1_KGV_%": p_ms1_kg * 100.0,
        "MS2_KGV_%": p_ms2_kg * 100.0,
        "IY_05U_%": p_iy_u05,
        "Ev_Yari_Kaz_%": p_ev_yari_kaz,
        "Dep_Yari_Kaz_%": p_dep_yari_kaz,
        "Top_Skorlar": [(k, round(v * 100.0, 1)) for k, v in sirali_skorlar],
    }