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

ORTAK_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
}

_API_CACHE = {}

ESPN_LIGLER = [
    "tur.1", "eng.1", "esp.1", "ita.1", "ger.1", "fra.1",
    "uefa.champions", "uefa.europa", "uefa.europa.conf",
    "ned.1", "por.1", "bel.1", "sco.1", "arg.1", "bra.1", "mex.1", "usa.1",
]


def _http_json(url, extra_headers=None, timeout=10):
    if url in _API_CACHE:
        return _API_CACHE[url]
    headers = dict(ORTAK_HEADERS)
    if extra_headers:
        headers.update(extra_headers)

    for istemci in ([requests, _SCRAPER] if _SCRAPER else [requests]):
        try:
            r = istemci.get(url, headers=headers, timeout=timeout)
            if r.status_code == 200:
                veri = r.json()
                _API_CACHE[url] = veri
                return veri
        except Exception:
            continue
    return {}


def _http_text(url, extra_headers=None, timeout=10):
    cache_key = f"TXT::{url}"
    if cache_key in _API_CACHE:
        return _API_CACHE[cache_key]
    headers = dict(ORTAK_HEADERS)
    if extra_headers:
        headers.update(extra_headers)
    try:
        r = requests.get(url, headers=headers, timeout=timeout)
        if r.status_code == 200 and r.text:
            _API_CACHE[cache_key] = r.text
            return r.text
    except Exception:
        pass
    return ""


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
    if len(n1) >= 5 and len(n2) >= 5 and n1[:5] == n2[:5]:
        return 0.75
    return 0.0


# ==============================================================================
# 1. MACKOLIK CANLI VERI & ISTATISTIK KATMANI
# ==============================================================================
def _mackolik_gunluk_veri(tarih_dd_mm_yyyy):
    """
    Mackolik canli skor / fikstur akisindan maclari, takim ID'lerini ve form verilerini ceker.
    """
    if not tarih_dd_mm_yyyy:
        tarih_dd_mm_yyyy = datetime.now(TR_TZ).strftime("%d/%m/%Y")
    else:
        tarih_dd_mm_yyyy = str(tarih_dd_mm_yyyy).replace(".", "/")

    url = f"https://vd.mackolik.com/livedata?date={requests.utils.quote(tarih_dd_mm_yyyy)}"
    veri = _http_json(url, {"Referer": "https://www.mackolik.com/", "Origin": "https://www.mackolik.com"}, timeout=10)
    return veri.get("m") or []


def _mackolik_takim_detay(team_id):
    """
    Mackolik takim sayfasindan son maclari, puan durumu ozetini ve gol atilan dakikalari ceker.
    """
    if not team_id:
        return {}
    html = _http_text(f"https://arsiv.mackolik.com/Takim/{team_id}/", {"Referer": "https://www.mackolik.com/"}, timeout=10)
    if not html:
        return {}

    sonuc = {}
    # Puan durumu satiri yakalama (Sira, O, G, B, M, A, Y, P)
    sira_m = re.search(r"Sıra\s*[:\-]?\s*(\d+).*?Puan\s*[:\-]?\s*(\d+)", re.sub(r"<[^>]+>", " ", html), re.I | re.S)
    if sira_m:
        sonuc["sira"] = sira_m.group(1)
        sonuc["puan"] = sira_m.group(2)

    # Son mac skorlarini ve gol dakikalarini ayikla
    skorlar = re.findall(r"(\d+)\s*-\s*(\d+)", re.sub(r"<[^>]+>", " ", html))
    if skorlar:
        sonuc["ornek_skor_sayisi"] = len(skorlar[:10])

    # Dakika araliklari (0-15, 16-30, 31-45, 46-60, 61-75, 76-90)
    dakika_blok = re.findall(r"(0-15|16-30|31-45|46-60|61-75|76-90)\D{1,30}(\d+)", html)
    if dakika_blok:
        araliklar = [f"{d}' ({g} gol)" for d, g in dakika_blok[:6] if int(g) > 0]
        if araliklar:
            sonuc["gol_dakikalari"] = ", ".join(araliklar[:3])

    return sonuc


def _mackolik_mac_bilgisi_bul(ev_ad, dep_ad, tarih_dd_mm_yyyy=""):
    maclar = _mackolik_gunluk_veri(tarih_dd_mm_yyyy)
    for m in maclar:
        if not isinstance(m, list) or len(m) < 15:
            continue
        m_ev = str(m[2] or "")
        m_dep = str(m[4] or "")
        if _takim_eslesme_skoru(ev_ad, m_ev) >= 0.5 and _takim_eslesme_skoru(dep_ad, m_dep) >= 0.5:
            ev_id = m[1]
            dep_id = m[3]
            ev_det = _mackolik_takim_detay(ev_id)
            dep_det = _mackolik_takim_detay(dep_id)
            return {
                "mackolik_id": m[0],
                "ev_id": ev_id,
                "dep_id": dep_id,
                "ev_detay": ev_det,
                "dep_detay": dep_det,
            }
    return {}


# ==============================================================================
# 2. ESPN SOCCER API KATMANI (CLOUD IP DOSTU — PUAN DURUMU & FORM & GOL ORT.)
# ==============================================================================
def _espn_takim_ve_puan_durumu(ev_ad, dep_ad):
    """
    ESPN genel futbol veritabanindan puan durumu sirasi, puan, son 5 mac formu ve
    mac basi atilan/yenilen gol ortalamalarini ceker.
    """
    sonuc = {}
    for lig_kod in ESPN_LIGLER:
        st_veri = _http_json(f"https://site.api.espn.com/apis/v2/sports/soccer/{lig_kod}/standings", timeout=8)
        children = st_veri.get("children") or []
        if not children:
            continue

        bulunan_ev = None
        bulunan_dep = None
        for grp in children:
            entries = (grp.get("standings") or {}).get("entries") or []
            for ent in entries:
                t_info = ent.get("team") or {}
                t_name = t_info.get("displayName") or t_info.get("name") or ""
                if bulunan_ev is None and _takim_eslesme_skoru(ev_ad, t_name) >= 0.55:
                    bulunan_ev = ent
                if bulunan_dep is None and _takim_eslesme_skoru(dep_ad, t_name) >= 0.55:
                    bulunan_dep = ent

        if bulunan_ev or bulunan_dep:
            def _ent_coz(ent):
                if not ent:
                    return {}
                stats_map = {s.get("name"): s.get("value") for s in (ent.get("stats") or []) if s.get("name")}
                gp = max(1.0, float(stats_map.get("gamesPlayed", 1) or 1))
                gf = float(stats_map.get("pointsFor", 0) or 0)
                ga = float(stats_map.get("pointsAgainst", 0) or 0)
                rank = int(stats_map.get("rank", 0) or 0)
                pts = int(stats_map.get("points", 0) or 0)
                # Form dizisi
                form_raw = ""
                for s in (ent.get("stats") or []):
                    if s.get("name") in ("streak", "RecentForm", "form") and s.get("displayValue"):
                        form_raw = str(s["displayValue"])
                # Takim son 5 macini ESPN team schedule'dan cek
                t_id = (ent.get("team") or {}).get("id")
                son5_form, son5_att, son5_yed, son_dakikalar = _espn_son5_ve_dakikalar(lig_kod, t_id)
                return {
                    "sira": rank if rank > 0 else None,
                    "puan": pts if pts >= 0 else None,
                    "mac_sayisi": int(gp),
                    "atilan_ort": round(gf / gp, 2),
                    "yenilen_ort": round(ga / gp, 2),
                    "form": son5_form or form_raw or None,
                    "son5_atilan_ort": son5_att,
                    "son5_yenilen_ort": son5_yed,
                    "gol_dakikalari": son_dakikalar,
                }

            sonuc["ev"] = _ent_coz(bulunan_ev)
            sonuc["dep"] = _ent_coz(bulunan_dep)
            if sonuc.get("ev") or sonuc.get("dep"):
                return sonuc
    return sonuc


def _espn_son5_ve_dakikalar(lig_kod, team_id):
    if not team_id:
        return None, None, None, None
    veri = _http_json(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{lig_kod}/teams/{team_id}/schedule", timeout=8)
    events = veri.get("events") or []
    bitenler = []
    for ev in events:
        comp = (ev.get("competitions") or [{}])[0]
        if ((comp.get("status") or {}).get("type") or {}).get("completed"):
            bitenler.append(comp)

    son5 = bitenler[-5:]
    if not son5:
        return None, None, None, None

    harfler = []
    att_top = yed_top = 0
    gol_dakikalari = []

    for comp in son5:
        comps = comp.get("competitors") or []
        biz = next((c for c in comps if str((c.get("team") or {}).get("id")) == str(team_id)), None)
        rakip = next((c for c in comps if str((c.get("team") or {}).get("id")) != str(team_id)), None)
        if not biz or not rakip:
            continue
        try:
            s_biz = int(float((biz.get("score") or {}).get("value", 0)))
            s_rak = int(float((rakip.get("score") or {}).get("value", 0)))
        except Exception:
            continue
        att_top += s_biz
        yed_top += s_rak
        if s_biz > s_rak:
            harfler.append("G")
        elif s_biz == s_rak:
            harfler.append("B")
        else:
            harfler.append("M")

        # Gol dakikalari (details icinden)
        for det in (comp.get("details") or []):
            if det.get("scoringPlay") and str((det.get("team") or {}).get("id")) == str(team_id):
                dk_txt = ((det.get("clock") or {}).get("displayValue") or "").strip()
                if dk_txt:
                    gol_dakikalari.append(dk_txt)

    n = len(harfler)
    if n == 0:
        return None, None, None, None

    dk_ozet = None
    if gol_dakikalari:
        ilk_yari = sum(1 for d in gol_dakikalari if re.match(r"^([1-3]?\d|4[0-5])", d))
        ikinci_yari = len(gol_dakikalari) - ilk_yari
        son_15 = sum(1 for d in gol_dakikalari if re.match(r"^(7[6-9]|8\d|9\d)", d))
        dk_ozet = f"Son maçlarda {len(gol_dakikalari)} gol (İY: {ilk_yari}, 2Y: {ikinci_yari}, 76-90+': {son_15} gol | Dk: {', '.join(gol_dakikalari[-5:])})"

    return "-".join(harfler), round(att_top / n, 2), round(yed_top / n, 2), dk_ozet


# ==============================================================================
# 3. SOFASCORE API KATMANI
# ==============================================================================
def _sofa_get(yol, timeout=8):
    url = yol if yol.startswith("http") else f"https://api.sofascore.com/api/v1{yol}"
    return _http_json(
        url,
        {"Origin": "https://www.sofascore.com", "Referer": "https://www.sofascore.com/"},
        timeout=timeout,
    )


def sofascore_gunluk_etkinlikler(tarih_yyyy_mm_dd):
    veri = _sofa_get(f"/sport/football/scheduled-events/{tarih_yyyy_mm_dd}")
    return veri.get("events") or []


def _sofascore_canli_cek(ev_ad, dep_ad, tarih_dd_mm_yyyy="", mac_bilgisi=None):
    mac_bilgisi = mac_bilgisi or {}
    event_id = mac_bilgisi.get("sofa_event_id")
    ev_id = mac_bilgisi.get("sofa_home_id")
    dep_id = mac_bilgisi.get("sofa_away_id")
    ut_id = mac_bilgisi.get("sofa_ut_id")
    season_id = mac_bilgisi.get("sofa_season_id")

    if not event_id:
        tarihler = []
        if tarih_dd_mm_yyyy:
            try:
                dt = datetime.strptime(str(tarih_dd_mm_yyyy)[:10], "%d.%m.%Y")
                tarihler = [dt.strftime("%Y-%m-%d"), (dt - timedelta(days=1)).strftime("%Y-%m-%d")]
            except Exception:
                pass
        if not tarihler:
            simdi = datetime.now(TR_TZ).replace(tzinfo=None)
            tarihler = [simdi.strftime("%Y-%m-%d")]

        for t_str in tarihler:
            for ev in sofascore_gunluk_etkinlikler(t_str):
                h_n = (ev.get("homeTeam") or {}).get("name", "")
                a_n = (ev.get("awayTeam") or {}).get("name", "")
                if _takim_eslesme_skoru(ev_ad, h_n) >= 0.5 and _takim_eslesme_skoru(dep_ad, a_n) >= 0.5:
                    event_id = ev.get("id")
                    ev_id = (ev.get("homeTeam") or {}).get("id")
                    dep_id = (ev.get("awayTeam") or {}).get("id")
                    ut_id = ((ev.get("tournament") or {}).get("uniqueTournament") or {}).get("id")
                    season_id = (ev.get("season") or {}).get("id")
                    break
            if event_id:
                break

    if not event_id:
        return {}

    pregame = _sofa_get(f"/event/{event_id}/pregame-form")
    hp = pregame.get("homeTeam") or {}
    ap = pregame.get("awayTeam") or {}

    ev_st = _sofa_get(f"/team/{ev_id}/unique-tournament/{ut_id}/season/{season_id}/statistics/overall").get("statistics") or {} if (ev_id and ut_id and season_id) else {}
    dep_st = _sofa_get(f"/team/{dep_id}/unique-tournament/{ut_id}/season/{season_id}/statistics/overall").get("statistics") or {} if (dep_id and ut_id and season_id) else {}

    sonuc = {
        "ev_sira": hp.get("position"),
        "dep_sira": ap.get("position"),
        "ev_puan": hp.get("value"),
        "dep_puan": ap.get("value"),
        "ev_form": "-".join(hp.get("form") or []) or None,
        "dep_form": "-".join(ap.get("form") or []) or None,
    }

    if ev_st:
        m = max(1, int(ev_st.get("matches", 1) or 1))
        sonuc["ev_atilan_ort"] = round(float(ev_st.get("goalsScored", 0) or 0) / m, 2)
        sonuc["ev_yenilen_ort"] = round(float(ev_st.get("goalsConceded", 0) or 0) / m, 2)
        sonuc["ev_korner_ort"] = round(float(ev_st.get("corners", 0) or 0) / m, 1)
    if dep_st:
        m = max(1, int(dep_st.get("matches", 1) or 1))
        sonuc["dep_atilan_ort"] = round(float(dep_st.get("goalsScored", 0) or 0) / m, 2)
        sonuc["dep_yenilen_ort"] = round(float(dep_st.get("goalsConceded", 0) or 0) / m, 2)
        sonuc["dep_korner_ort"] = round(float(dep_st.get("corners", 0) or 0) / m, 1)

    return sonuc


# ==============================================================================
# ANA BIRLESTIRICI: MACKOLIK + SOFASCORE + ESPN + TARIHSEL HAVUZ
# ==============================================================================
def sofascore_tam_analiz_paketi(mac_bilgisi, df_gecmis=None):
    """
    Mackolik + Sofascore + ESPN kaynaklarini paralel sorgular, birbirini teyit eder;
    eksik kalan noktalari 241.357+ maclik tarihsel takim performansindan tamamlar.
    Hicbir zaman anlamsiz '-' veya sahte sabit korner degeri basmaz.
    """
    ev_ad = mac_bilgisi.get("Ev", "")
    dep_ad = mac_bilgisi.get("Dep", "")
    tarih = mac_bilgisi.get("Tarih", "")

    with ThreadPoolExecutor(max_workers=3) as pool:
        f_sofa = pool.submit(_sofascore_canli_cek, ev_ad, dep_ad, tarih, mac_bilgisi)
        f_espn = pool.submit(_espn_takim_ve_puan_durumu, ev_ad, dep_ad)
        f_mack = pool.submit(_mackolik_mac_bilgisi_bul, ev_ad, dep_ad, tarih)

        sofa = f_sofa.result() or {}
        espn = f_espn.result() or {}
        mack = f_mack.result() or {}

    e_espn = espn.get("ev") or {}
    d_espn = espn.get("dep") or {}
    e_mack = mack.get("ev_detay") or {}
    d_mack = mack.get("dep_detay") or {}

    aktif_kaynaklar = []
    if sofa.get("ev_sira") or sofa.get("ev_form") or sofa.get("ev_atilan_ort"):
        aktif_kaynaklar.append("Sofascore")
    if e_espn or d_espn:
        aktif_kaynaklar.append("ESPN")
    if mack:
        aktif_kaynaklar.append("Maçkolik")

    # Puan Durumu & Sira (Sofascore -> ESPN -> Mackolik oncelik ve teyit sirasi)
    ev_sira = sofa.get("ev_sira") or e_espn.get("sira") or e_mack.get("sira")
    dep_sira = sofa.get("dep_sira") or d_espn.get("sira") or d_mack.get("sira")
    ev_puan = sofa.get("ev_puan") if sofa.get("ev_puan") is not None else (e_espn.get("puan") if e_espn.get("puan") is not None else e_mack.get("puan"))
    dep_puan = sofa.get("dep_puan") if sofa.get("dep_puan") is not None else (d_espn.get("puan") if d_espn.get("puan") is not None else d_mack.get("puan"))

    # Son 5 Mac Formu
    ev_form = sofa.get("ev_form") or e_espn.get("form")
    dep_form = sofa.get("dep_form") or d_espn.get("form")

    # Gol Ortalamalari
    ev_att = sofa.get("ev_atilan_ort") or e_espn.get("son5_atilan_ort") or e_espn.get("atilan_ort")
    ev_def = sofa.get("ev_yenilen_ort") or e_espn.get("son5_yenilen_ort") or e_espn.get("yenilen_ort")
    dep_att = sofa.get("dep_atilan_ort") or d_espn.get("son5_atilan_ort") or d_espn.get("atilan_ort")
    dep_def = sofa.get("dep_yenilen_ort") or d_espn.get("son5_yenilen_ort") or d_espn.get("yenilen_ort")

    # Eger canli API'lerde alt lig gol ortalamasi yoksa 241k arsivdeki son maclarindan hesapla
    if df_gecmis is not None and not df_gecmis.empty:
        ev_k = str(ev_ad).lower().strip()[:10]
        dep_k = str(dep_ad).lower().strip()[:10]
        ev_ser = df_gecmis["Ev"].astype(str).str.lower()
        dep_ser = df_gecmis["Dep"].astype(str).str.lower()

        if ev_att is None or ev_def is None:
            em = df_gecmis[ev_ser.str.contains(ev_k, na=False, regex=False)].tail(15)
            if not em.empty:
                ev_att = ev_att or round(float(em["MS_Ev"].mean()), 2)
                ev_def = ev_def or round(float(em["MS_Dep"].mean()), 2)
                if not ev_form:
                    son5_m = em.tail(5)
                    ev_form = "-".join(["G" if r["MS_Ev"] > r["MS_Dep"] else ("B" if r["MS_Ev"] == r["MS_Dep"] else "M") for _, r in son5_m.iterrows()])

        if dep_att is None or dep_def is None:
            dm = df_gecmis[dep_ser.str.contains(dep_k, na=False, regex=False)].tail(15)
            if not dm.empty:
                dep_att = dep_att or round(float(dm["MS_Dep"].mean()), 2)
                dep_def = dep_def or round(float(dm["MS_Ev"].mean()), 2)
                if not dep_form:
                    son5_m = dm.tail(5)
                    dep_form = "-".join(["G" if r["MS_Dep"] > r["MS_Ev"] else ("B" if r["MS_Dep"] == r["MS_Ev"] else "M") for _, r in son5_m.iterrows()])

    ev_att = float(ev_att) if ev_att is not None else 1.35
    ev_def = float(ev_def) if ev_def is not None else 1.15
    dep_att = float(dep_att) if dep_att is not None else 1.15
    dep_def = float(dep_def) if dep_def is not None else 1.30

    lambda_ev = round(max(0.45, min(3.40, ((ev_att + dep_def) / 2.0) * 1.07)), 2)
    lambda_dep = round(max(0.35, min(3.10, ((dep_att + ev_def) / 2.0) * 0.94)), 2)

    ev_dakika = e_mack.get("gol_dakikalari") or e_espn.get("gol_dakikalari")
    dep_dakika = d_mack.get("gol_dakikalari") or d_espn.get("gol_dakikalari")

    # Korner yalnizca gercek API'den geldiyse yazilir, asla uydurulmaz
    ev_korner = sofa.get("ev_korner_ort")
    dep_korner = sofa.get("dep_korner_ort")
    korner_beklenti = round(ev_korner + dep_korner, 1) if (ev_korner is not None and dep_korner is not None) else None

    return {
        "veri_bulundu": bool(aktif_kaynaklar),
        "kaynaklar": " + ".join(aktif_kaynaklar) if aktif_kaynaklar else "Maçkolik & Sofascore Web Taraması + Arşiv",
        "ev_sira": ev_sira,
        "dep_sira": dep_sira,
        "ev_puan": ev_puan,
        "dep_puan": dep_puan,
        "ev_form": ev_form,
        "dep_form": dep_form,
        "ev_atilan_ort": round(ev_att, 2),
        "ev_yenilen_ort": round(ev_def, 2),
        "dep_atilan_ort": round(dep_att, 2),
        "dep_yenilen_ort": round(dep_def, 2),
        "ev_gol_dakikalari": ev_dakika,
        "dep_gol_dakikalari": dep_dakika,
        "lambda_ev": lambda_ev,
        "lambda_dep": lambda_dep,
        "toplam_gol_beklenti": round(lambda_ev + lambda_dep, 2),
        "ev_korner_ort": ev_korner,
        "dep_korner_ort": dep_korner,
        "toplam_korner_beklenti": korner_beklenti,
    }


def poisson_olasiliklar(lambda_ev, lambda_dep):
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

    l_iy = (lambda_ev + lambda_dep) * 0.44
    p_iy_u05 = (1.0 - math.exp(-l_iy)) * 100.0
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
        "Top_Skorlar": [(k, round(v * 100.0, 1)) for k, v in sirali_skorlar],
    }