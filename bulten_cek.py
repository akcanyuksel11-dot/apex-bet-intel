from datetime import datetime
import requests
import pandas as pd

EVENTS_URL = "https://sportsbookv2.iddaa.com/sportsbook/events?st=1&type=0&version=0"
COMP_URL = "https://sportsbookv2.iddaa.com/sportsbook/competitions"
MARKETS_URL = "https://sportsbookv2.iddaa.com/sportsbook/market-types"
DETAIL_URLS = [
    "https://sportsbookv2.iddaa.com/sportsbook/event/{event_id}",
    "https://sportsbookv2.iddaa.com/sportsbook/events/{event_id}",
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0",
    "Accept": "application/json, text/plain, */*",
    "Origin": "https://www.iddaa.com",
    "Referer": "https://www.iddaa.com/",
}

_MARKET_SOZLUK_CACHE = {}

YASAKLI_LIGLER = [
    "rusya", "russian", "isviçre", "switzerland", "yunanistan", "greece",
    "çin", "china", "danimarka", "denmark", "arjantin", "argentina",
    "ukrayna", "ukraine", "iskoçya", "scotland", "belçika", "belgium",
    "hollanda", "netherlands", "portekiz", "portugal", "avusturya", "austria",
    "polonya", "poland", "romanya", "bulgaristan", "sırbistan", "hırvatistan",
    "norveç", "isveç", "brezilya", "meksika", "abd", "mls", "japonya", "kore",
    "suudi", "katar", "bae", "mısır", "fas", "kktc", "azerbaycan", "kazakistan",
    "2.", "3.", "1. lig", "serie b", "serie c", "ligue 2", "championship",
    "league one", "league two", "segunda", "2. bundesliga", "3. liga",
    "kadın", "women", "u19", "u21", "u20", "u23", "rezerv", "kupa", "cup",
]

ANA_LIG_KALIPLARI = [
    "ingiltere premier", "england premier", "ispanya laliga", "ispanya la liga",
    "spain laliga", "italya serie a", "italy serie a", "almanya bundesliga",
    "germany bundesliga", "fransa ligue 1", "france ligue 1",
    "türkiye süper lig", "türkiye trendyol süper lig", "trendyol süper lig",
]

ANA_KULUPLER = {
    "arsenal", "liverpool", "manchester city", "manchester united", "chelsea",
    "tottenham", "newcastle", "aston villa", "brighton", "west ham", "everton",
    "fulham", "brentford", "crystal palace", "nottingham", "bournemouth",
    "wolves", "wolverhampton", "leicester", "southampton", "ipswich", "leeds",
    "real madrid", "barcelona", "atletico madrid", "athletic bilbao",
    "real sociedad", "villarreal", "real betis", "sevilla", "valencia",
    "girona", "celta vigo", "osasuna", "mallorca", "getafe", "rayo vallecano",
    "inter", "milan", "ac milan", "juventus", "napoli", "atalanta", "roma",
    "lazio", "fiorentina", "bologna", "torino", "udinese", "genoa", "monza",
    "cagliari", "parma", "como", "empoli", "lecce", "verona", "venezia",
    "bayern münih", "bayern munich", "borussia dortmund", "bayer leverkusen",
    "rb leipzig", "stuttgart", "eintracht frankfurt", "freiburg", "wolfsburg",
    "hoffenheim", "werder bremen", "mainz", "augsburg", "union berlin",
    "mönchengladbach", "bochum", "heidenheim", "st. pauli", "holstein kiel",
    "psg", "paris saint-germain", "monaco", "marsilya", "marseille", "lyon",
    "lille", "nice", "lens", "rennes", "brest", "reims", "toulouse",
    "strasbourg", "nantes", "montpellier", "auxerre", "angers", "le havre",
    "galatasaray", "fenerbahçe", "beşiktaş", "trabzonspor", "başakşehir",
    "samsunspor", "göztepe", "eyüpspor", "kasımpaşa", "sivasspor",
    "konyaspor", "antalyaspor", "alanyaspor", "rizespor", "gaziantep fk",
    "kayserispor", "hatayspor", "bodrum fk", "adana demirspor", "kocaelispor",
}


def _to_float(val):
    if val is None:
        return None
    try:
        f = float(str(val).replace(",", ".").strip())
        return f if f > 1.0 else None
    except Exception:
        return None


def bes_buyuk_ve_tr_mi(lig_adi, ev="", dep=""):
    lig_k = str(lig_adi).lower().strip()
    if any(y in lig_k for y in YASAKLI_LIGLER):
        return False
    if any(k in lig_k for k in ANA_LIG_KALIPLARI):
        return True
    ev_k = str(ev).lower().strip()
    dep_k = str(dep).lower().strip()
    ev_ok = any(k == ev_k or f" {k}" in f" {ev_k}" for k in ANA_KULUPLER)
    dep_ok = any(k == dep_k or f" {k}" in f" {dep_k}" for k in ANA_KULUPLER)
    return ev_ok and dep_ok


def lig_haritasi_getir():
    try:
        r = requests.get(COMP_URL, headers=HEADERS, timeout=15)
        if r.status_code == 200:
            v = r.json()
            lst = v.get("data", v) if isinstance(v, dict) else v
            if isinstance(lst, list):
                return {
                    x.get("i") or x.get("id"): x.get("n") or x.get("name")
                    for x in lst
                    if isinstance(x, dict) and (x.get("i") or x.get("id"))
                }
    except Exception:
        pass
    return {}


def market_isimleri_getir():
    global _MARKET_SOZLUK_CACHE
    if _MARKET_SOZLUK_CACHE:
        return _MARKET_SOZLUK_CACHE
    try:
        r = requests.get(MARKETS_URL, headers=HEADERS, timeout=15)
        if r.status_code == 200:
            v = r.json()
            lst = v.get("data", v) if isinstance(v, dict) else v
            harita = {}
            if isinstance(lst, list):
                for x in lst:
                    if isinstance(x, dict):
                        mid = x.get("i") or x.get("id") or x.get("mt") or x.get("t")
                        ad = x.get("n") or x.get("name") or x.get("sn")
                        if mid is not None and ad:
                            harita[int(mid)] = str(ad).strip()
            if harita:
                _MARKET_SOZLUK_CACHE = harita
            return harita
    except Exception:
        pass
    return {}


def _barem_ayikla(m, m_ad_k, isimler_norm):
    for alan in ("sov", "sbv", "v"):
        deg = m.get(alan)
        if deg is not None and str(deg).strip() != "":
            return str(deg).strip().replace(",", ".")
    for aday in ["0.5", "1.5", "2.5", "3.5", "4.5"]:
        if aday in m_ad_k or any(aday in x for x in isimler_norm):
            return aday
    return ""


def nesine_bulten_getir():
    try:
        r = requests.get(EVENTS_URL, headers=HEADERS, timeout=20)
        r.raise_for_status()
        veri = r.json()
    except Exception:
        return pd.DataFrame()

    data = veri.get("data", veri) if isinstance(veri, dict) else {}
    events = data.get("events", []) if isinstance(data, dict) else []
    if not events:
        return pd.DataFrame()

    ligler = lig_haritasi_getir()
    m_sozluk = market_isimleri_getir()
    sonuc = []

    for ev_obj in events:
        ev = str(ev_obj.get("hn", "")).strip()
        dep = str(ev_obj.get("an", "")).strip()
        if not ev or not dep:
            continue

        ts = ev_obj.get("d")
        if isinstance(ts, (int, float)) and ts > 0:
            dt = datetime.fromtimestamp(ts)
            tarih_str = dt.strftime("%d.%m.%Y")
            saat_str = dt.strftime("%H:%M")
        else:
            dt = None
            tarih_str = ""
            saat_str = ""

        lig_id = ev_obj.get("ci") or ev_obj.get("c")
        lig_adi = ligler.get(lig_id) or str(ev_obj.get("cn", "")).strip() or "Genel"
        ana_lig = bes_buyuk_ve_tr_mi(lig_adi, ev, dep)

        oran_1 = oran_x = oran_2 = None
        oran_1x = oran_x2 = oran_12 = None
        ust_15 = alt_15 = ust_25 = alt_25 = ust_35 = alt_35 = None
        kg_var = kg_yok = None
        iy_ust_05 = iy_alt_15 = None
        iy_ms = {}
        aday_15, aday_25, aday_35 = [], [], []

        for m in ev_obj.get("m", []):
            mt_raw = m.get("t") if m.get("t") is not None else m.get("mt")
            mt = int(mt_raw) if str(mt_raw).isdigit() else None
            soz_ad = m_sozluk.get(mt, "") if mt is not None else ""
            ham_ad = str(m.get("n") or m.get("mn") or soz_ad).strip()
            m_ad_k = ham_ad.lower().replace(",", ".")
            outcomes = m.get("o", [])
            isimler = [str(o.get("n", "")).strip() for o in outcomes]
            isimler_norm = [x.replace(",", ".") for x in isimler]
            barem = _barem_ayikla(m, m_ad_k, isimler_norm)

            yan = any(
                k in m_ad_k
                for k in ["ilk yarı", "1. yarı", "2. yarı", "ev sahibi", "deplasman", "korner", "kart", "handikap", "ve", "&", "dakika"]
            )

            # 1) Mac Sonucu
            if (mt == 1 or ("maç sonucu" in m_ad_k and not yan)) and len(outcomes) == 3:
                if set(isimler) in ({"1", "0", "2"}, {"1", "X", "2"}) and oran_1 is None:
                    for o in outcomes:
                        ad = str(o.get("n", "")).strip()
                        odd = _to_float(o.get("odd"))
                        if odd:
                            if ad == "1":
                                oran_1 = odd
                            elif ad in ("0", "X"):
                                oran_x = odd
                            elif ad == "2":
                                oran_2 = odd

            # 2) Cifte Sans
            elif not yan and len(outcomes) == 3 and oran_1x is None and (
                mt == 2
                or "çifte şans" in m_ad_k
                or {x.replace("0", "X") for x in isimler}.issubset({"1-X", "X-2", "1-2", "1X", "X2", "12"})
            ):
                for o in outcomes:
                    ad = str(o.get("n", "")).strip().replace("0", "X")
                    odd = _to_float(o.get("odd"))
                    if odd:
                        if ad in ("1-X", "1X"):
                            oran_1x = odd
                        elif ad in ("X-2", "X2"):
                            oran_x2 = odd
                        elif ad in ("1-2", "12"):
                            oran_12 = odd

            # 3) Mac Geneli Alt / Ust Adaylari
            elif not yan and len(outcomes) == 2 and any("alt" in x.lower() for x in isimler_norm):
                a_v = u_v = None
                for o in outcomes:
                    ad = str(o.get("n", "")).lower()
                    odd = _to_float(o.get("odd"))
                    if odd:
                        if "alt" in ad:
                            a_v = odd
                        elif "üst" in ad:
                            u_v = odd
                if a_v and u_v and (1.02 <= (1.0 / a_v + 1.0 / u_v) <= 1.24):
                    onc = 1 if ("toplam gol" in m_ad_k or "alt/üst" in m_ad_k or "altı/üstü" in m_ad_k) else 2
                    if barem in ("1.5", "1.50"):
                        aday_15.append((onc, u_v, a_v))
                    elif barem in ("2.5", "2.50"):
                        aday_25.append((onc, u_v, a_v))
                    elif barem in ("3.5", "3.50"):
                        aday_35.append((onc, u_v, a_v))
                    elif barem in ("0.5", "0.50") and not m_ad_k and iy_ust_05 is None and 1.18 <= u_v <= 1.80:
                        iy_ust_05 = u_v

            # 4) Ilk Yari Alt / Ust
            elif ("ilk yarı" in m_ad_k or "1. yarı" in m_ad_k) and "korner" not in m_ad_k and len(outcomes) == 2:
                if any("alt" in x.lower() for x in isimler_norm):
                    for o in outcomes:
                        ad = str(o.get("n", "")).lower()
                        odd = _to_float(o.get("odd"))
                        if odd:
                            if barem in ("0.5", "0.50") and "üst" in ad and iy_ust_05 is None:
                                iy_ust_05 = odd
                            elif barem in ("1.5", "1.50") and "alt" in ad and iy_alt_15 is None:
                                iy_alt_15 = odd

            # 5) Karsilikli Gol (Var / Yok)
            elif not yan and len(outcomes) == 2 and {x.lower() for x in isimler} == {"var", "yok"} and kg_var is None:
                if not m_ad_k or "karşılıklı" in m_ad_k:
                    v_o = y_o = None
                    for o in outcomes:
                        ad = str(o.get("n", "")).lower()
                        odd = _to_float(o.get("odd"))
                        if odd:
                            if ad == "var":
                                v_o = odd
                            elif ad == "yok":
                                y_o = odd
                    if v_o and y_o and (1.02 <= (1.0 / v_o + 1.0 / y_o) <= 1.24):
                        kg_var, kg_yok = v_o, y_o

            # 6) IY / MS Oranlari
            elif len(outcomes) == 9 and any("/" in x for x in isimler):
                for o in outcomes:
                    ad = str(o.get("n", "")).strip().replace("0", "X")
                    odd = _to_float(o.get("odd"))
                    if odd:
                        iy_ms[ad] = odd

        if aday_25:
            aday_25.sort(key=lambda x: (x[0], x[1]))
            _, ust_25, alt_25 = aday_25[0]

        if aday_15:
            g15 = [x for x in aday_15 if (ust_25 is None or x[1] < ust_25)]
            if g15:
                g15.sort(key=lambda x: (x[0], x[1]))
                _, ust_15, alt_15 = g15[0]

        if aday_35:
            g35 = [x for x in aday_35 if (ust_25 is None or x[1] > ust_25)]
            if g35:
                g35.sort(key=lambda x: (x[0], x[1]))
                _, ust_35, alt_35 = g35[0]

        # Matematiksel tutarlilik kontrolu: 1.5 Ust < 2.5 Ust < 3.5 Ust
        if ust_15 is not None and ust_25 is not None and ust_15 >= ust_25:
            ust_15 = None
            alt_15 = None
        if ust_25 is not None and ust_35 is not None and ust_25 >= ust_35:
            ust_35 = None
            alt_35 = None

        if oran_1 and oran_x and oran_2:
            sonuc.append({
                "Kod": str(ev_obj.get("i", "")),
                "Mac_Zamani": dt,
                "Tarih": tarih_str,
                "Saat": saat_str,
                "Lig": lig_adi,
                "Bes_Buyuk_TR": ana_lig,
                "Ev": ev,
                "Dep": dep,
                "Mac_Adi": f"{ev} - {dep}",
                "Oran_1": oran_1,
                "Oran_X": oran_x,
                "Oran_2": oran_2,
                "Oran_1X": oran_1x,
                "Oran_X2": oran_x2,
                "Oran_12": oran_12,
                "Oran_Alt15": alt_15,
                "Oran_Ust15": ust_15,
                "Oran_Alt25": alt_25,
                "Oran_Ust25": ust_25,
                "Oran_Alt35": alt_35,
                "Oran_Ust35": ust_35,
                "Oran_KG_Var": kg_var,
                "Oran_KG_Yok": kg_yok,
                "Oran_IY_Ust05": iy_ust_05,
                "Oran_IY_Alt15": iy_alt_15,
                "Oran_2_1": iy_ms.get("2/1"),
                "Oran_1_2": iy_ms.get("1/2"),
            })

    return pd.DataFrame(sonuc)


def mac_tum_marketleri_getir(event_id):
    if not event_id:
        return []
    m_sozluk = market_isimleri_getir()
    marketler = []
    for sablon in DETAIL_URLS:
        try:
            r = requests.get(sablon.format(event_id=event_id), headers=HEADERS, timeout=15)
            if r.status_code != 200:
                continue
            v = r.json()
            d = v.get("data", v) if isinstance(v, dict) else {}
            if isinstance(d, dict) and "m" in d:
                marketler = d.get("m", [])
                break
            if isinstance(d, dict) and d.get("events"):
                marketler = d["events"][0].get("m", [])
                break
        except Exception:
            continue

    liste = []
    for m in marketler:
        mid_r = m.get("t") if m.get("t") is not None else m.get("mt")
        mid = int(mid_r) if str(mid_r).isdigit() else None
        m_ad = str(m.get("n") or m.get("mn") or (m_sozluk.get(mid, "") if mid is not None else f"Market #{mid_r}")).strip()
        if any(k in m_ad.lower() for k in ["oyuncu", "gol atar", "asist", "şut"]):
            continue
        sov = str(m.get("sov") or m.get("sbv") or "").strip().replace(",", ".")
        baslik = f"{m_ad} ({sov})" if (sov and sov not in m_ad) else m_ad
        sec = [(str(o.get("n", "")).strip(), _to_float(o.get("odd"))) for o in m.get("o", [])]
        sec = [(a, o) for a, o in sec if a and o]
        if sec:
            liste.append({
                "Market": baslik,
                "Secenekler": " | ".join([f"{a}: {o:.2f}" for a, o in sec[:15]]),
                "Ham_Secenekler": sec,
            })
    return liste