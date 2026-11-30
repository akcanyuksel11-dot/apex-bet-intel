from datetime import datetime, timezone, timedelta
import requests
import pandas as pd
from mackolik_motoru import mackolik_gunluk_maclar, _takim_eslesme_skoru

TR_TZ = timezone(timedelta(hours=3))

KOLONLAR = [
    "Kod", "Iddaa_ID", "Mac_Zamani", "Tarih", "Gun_Adi", "Saat",
    "Lig", "Bes_Buyuk_TR", "Ev", "Dep", "Mac_Adi",
    "Oran_1", "Oran_X", "Oran_2", "Oran_Ust25", "Nesine_Marketler",
    "mackolik_id", "mackolik_ev_id", "mackolik_dep_id",
]

GUN_ISIMLERI = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]

NESINE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
    "Origin": "https://www.nesine.com",
    "Referer": "https://www.nesine.com/iddaa",
}

IDDAA_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Origin": "https://www.iddaa.com",
    "Referer": "https://www.iddaa.com/",
}

GECERLI_IY_MS = {"1/1", "1/0", "1/2", "0/1", "0/0", "0/2", "2/1", "2/0", "2/2"}

ANA_LIG_ANAHTARLARI = [
    "türkiye süper lig", "süper lig",
    "ingiltere premier lig", "premier lig", "premier league",
    "ispanya laliga", "ispanya la liga", "la liga",
    "italya serie a", "serie a",
    "almanya bundesliga", "bundesliga",
    "fransa ligue 1", "ligue 1",
    "şampiyonlar ligi", "avrupa ligi", "konferans ligi",
    "uefa",
]


def simdi_tr():
    return datetime.now(TR_TZ).replace(tzinfo=None)


def _ana_lig_mi(lig_adi):
    l = str(lig_adi).lower()
    if any(k in l for k in ["2.", "3.", "kadın", "women", "u19", "u21", "rezerv", "amatör"]):
        return False
    return any(k in l for k in ANA_LIG_ANAHTARLARI)


def _nesine_tarih_coz(ev):
    ts = ev.get("ESD") or ev.get("TS")
    if ts is not None:
        try:
            val = float(ts)
            if val > 1e12:
                val /= 1000.0
            dt_utc = datetime.fromtimestamp(val, tz=timezone.utc)
            return dt_utc.astimezone(TR_TZ).replace(tzinfo=None)
        except Exception:
            pass

    d_str = str(ev.get("D") or ev.get("DAY") or "").strip()
    t_str = str(ev.get("T") or ev.get("TIME") or "00:00").strip()[:5]
    for fmt in ("%d.%m.%Y %H:%M", "%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M"):
        try:
            return datetime.strptime(f"{d_str} {t_str}", fmt)
        except Exception:
            continue
    return None


def _market_etiket_standartlastir(mtid, mn, sov, n_val):
    """
    Nesine'deki tum 10 ana sekmedeki (Taraf, Alt/Ust, Devre, Oyuncu, Goller,
    Kombo, Takim, Ozel, Skor, Korner/Kart) marketleri standartlastirir.
    """
    mn_l = str(mn or "").lower().strip()
    sov_s = str(sov or "").strip().replace(",", ".")
    n_s = str(n_val or "").strip()

    # 1. TARAF: Mac Sonucu
    if mtid == 1 or mn_l == "maç sonucu":
        if n_s == "1":
            return "MS 1"
        if n_s in ("0", "X"):
            return "MS 0"
        if n_s == "2":
            return "MS 2"
        return None

    # 2. TARAF: Cifte Sans
    if mtid == 2 or "çifte şans" in mn_l:
        if n_s in ("1-0", "1-X", "10", "1X"):
            return "Çifte Şans 1-0"
        if n_s in ("1-2", "12"):
            return "Çifte Şans 1-2"
        if n_s in ("0-2", "X-2", "02", "X2"):
            return "Çifte Şans 0-2"
        return None

    # 3. TARAF: Handikapli Mac Sonucu
    if "handikaplı maç sonucu" in mn_l and n_s in ("1", "0", "X", "2"):
        t = "0" if n_s == "X" else n_s
        return f"Handikaplı MS {t} ({sov_s})" if sov_s else f"Handikaplı MS {t}"

    # 4. ALT/UST: Toplam Gol Alt/Ust
    if "alt/üst" in mn_l and all(x not in mn_l for x in ["1. yarı", "ilk yarı", "2. yarı", "ikinci yarı", "ev", "dep", "takım", "maç sonucu", "korner", "kart"]):
        if sov_s in ("1.5", "2.5", "3.5", "4.5"):
            if n_s == "Alt":
                return f"{sov_s} Gol Alt"
            if n_s == "Üst":
                return f"{sov_s} Gol Üst"
        return None

    # 5. GOLLER: Karsilikli Gol
    if (mtid == 6 or "karşılıklı gol" in mn_l) and all(x not in mn_l for x in ["1. yarı", "2. yarı", "maç sonucu"]):
        if n_s == "Var":
            return "KG Var"
        if n_s == "Yok":
            return "KG Yok"
        return None

    # 6. GOLLER: Toplam Gol Araligi & Tek/Cift & Ilk/Son Gol
    if "toplam gol aralığı" in mn_l and n_s in ("0-1", "2-3", "4-5", "6+"):
        return f"Toplam Gol {n_s}"
    if "tek/çift" in mn_l or "tek / çift" in mn_l:
        if n_s in ("Tek", "Çift"):
            return f"Toplam Gol {n_s}"
    if "ilk gol" in mn_l or "1. golü" in mn_l:
        return f"İlk Gol: {n_s}"

    # 7. DEVRE: Ilk Yari / Ikinci Yari Sonucu & Alt/Ust & IY/MS
    if mtid == 7 or mn_l in ("1. yarı sonucu", "ilk yarı sonucu"):
        if n_s == "1":
            return "İY 1"
        if n_s in ("0", "X"):
            return "İY 0"
        if n_s == "2":
            return "İY 2"
        return None

    if ("1. yarı" in mn_l or "ilk yarı" in mn_l) and "alt/üst" in mn_l:
        if sov_s in ("0.5", "1.5", "2.5") and n_s in ("Alt", "Üst"):
            return f"İY {sov_s} Gol {n_s}"
        return None

    if ("2. yarı" in mn_l or "ikinci yarı" in mn_l) and "alt/üst" in mn_l:
        if sov_s in ("0.5", "1.5", "2.5") and n_s in ("Alt", "Üst"):
            return f"2. Yarı {sov_s} Gol {n_s}"
        return None

    if mtid == 8 or "1. yarı / maç sonucu" in mn_l or "ilk yarı / maç sonucu" in mn_l:
        temiz_iyms = n_s.replace("-", "/").replace("X", "0").replace("x", "0")
        if temiz_iyms in GECERLI_IY_MS:
            return f"İY/MS {temiz_iyms}"
        return None

    if "en çok gol olacak yarı" in mn_l or "hangi yarıda daha fazla gol" in mn_l:
        return f"En Çok Gol Yarı: {n_s}"

    # 8. KOMBO: MS + Alt/Ust ve MS + KG
    if "maç sonucu ve" in mn_l and "alt/üst" in mn_l:
        taraf = "MS 1" if n_s.startswith("1") else ("MS 2" if n_s.startswith("2") else ("MS 0" if n_s.startswith(("0", "X")) else ""))
        yon = "Üst" if "üst" in n_s.lower() else ("Alt" if "alt" in n_s.lower() else "")
        barem = sov_s if sov_s in ("1.5", "2.5", "3.5", "4.5") else ("2.5" if "2.5" in n_s else ("1.5" if "1.5" in n_s else ""))
        if taraf and yon and barem:
            return f"{taraf} ve {barem} {yon}"
        return None

    if "maç sonucu ve karşılıklı gol" in mn_l:
        taraf = "MS 1" if n_s.startswith("1") else ("MS 2" if n_s.startswith("2") else ("MS 0" if n_s.startswith(("0", "X")) else ""))
        kg = "KG Var" if "var" in n_s.lower() else ("KG Yok" if "yok" in n_s.lower() else "")
        if taraf and kg:
            return f"{taraf} ve {kg}"
        return None

    # 9. TAKIM: Ev / Deplasman Takim Alt/Ust & Takim Gol Yemeden Kazanir
    if ("ev sahibi" in mn_l or "1. takım" in mn_l) and "alt/üst" in mn_l and sov_s in ("0.5", "1.5", "2.5"):
        if n_s in ("Alt", "Üst"):
            return f"Ev Sahibi {sov_s} {n_s}"
        return None

    if ("deplasman" in mn_l or "2. takım" in mn_l) and "alt/üst" in mn_l and sov_s in ("0.5", "1.5", "2.5"):
        if n_s in ("Alt", "Üst"):
            return f"Deplasman {sov_s} {n_s}"
        return None

    if "gol yemeden kazanır" in mn_l:
        return f"{mn}: {n_s}"

    # 10. KORNER / KART, OYUNCU, SKOR, OZEL
    if "korner" in mn_l or "kart" in mn_l:
        return f"{mn} ({sov_s}): {n_s}" if sov_s else f"{mn}: {n_s}"

    if "gol atar" in mn_l or "oyuncu" in mn_l:
        return f"Oyuncu ({mn}): {n_s}"

    if "maç skoru" in mn_l:
        return f"Skor: {n_s}"

    if mn and n_s:
        return f"{mn} ({sov_s}): {n_s}" if sov_s else f"{mn}: {n_s}"

    return None


def _nesine_marketleri_coz(ma_listesi):
    o1 = ox = o2 = ou25 = None
    marketler = {}

    if not isinstance(ma_listesi, list):
        return o1, ox, o2, ou25, marketler

    for m in ma_listesi:
        if not isinstance(m, dict):
            continue
        mtid = m.get("MTID")
        mn = str(m.get("MN") or "").strip()
        sov = str(m.get("SOV") or "").strip()
        oca = m.get("OCA") or []

        for oc in oca:
            if not isinstance(oc, dict):
                continue
            n_val = str(oc.get("N") or "").strip()
            try:
                oran = round(float(oc.get("O")), 2)
            except Exception:
                continue
            if oran <= 1.01:
                continue

            etiket = _market_etiket_standartlastir(mtid, mn, sov, n_val)
            if etiket == "MS 1":
                o1 = oran
            elif etiket == "MS 0":
                ox = oran
            elif etiket == "MS 2":
                o2 = oran
            elif etiket == "2.5 Gol Üst":
                ou25 = oran

            if etiket and oran >= 1.25:
                marketler[etiket] = oran

    return o1, ox, o2, ou25, marketler


def _iddaa_merkezi_bulten_cek():
    uc_noktalar = [
        "https://sportsbookv2.iddaa.com/sportsbook/events?st=1&type=0&version=0",
        "https://aping.iddaa.com/sportsbook/events?st=1&type=0&version=0",
    ]
    for url in uc_noktalar:
        try:
            r = requests.get(url, headers=IDDAA_HEADERS, timeout=12)
            if r.status_code != 200:
                continue
            veri = r.json()
            events = ((veri.get("data") or {}).get("events")) or veri.get("events") or []
            if events:
                return events
        except Exception:
            continue
    return []


def _iddaa_event_marketleri_coz(iddaa_ev):
    marketler = {}
    o1 = ox = o2 = None
    for m in (iddaa_ev.get("m") or []):
        mn = str(m.get("n") or m.get("mn") or "").strip()
        sov = str(m.get("h") or m.get("sov") or "").strip()
        for o in (m.get("o") or []):
            n_val = str(o.get("n") or "").strip()
            try:
                oran = round(float(o.get("odd") or o.get("o")), 2)
            except Exception:
                continue
            if oran <= 1.01:
                continue
            etiket = _market_etiket_standartlastir(None, mn, sov, n_val)
            if etiket == "MS 1":
                o1 = oran
            elif etiket == "MS 0":
                ox = oran
            elif etiket == "MS 2":
                o2 = oran
            if etiket and oran >= 1.25:
                marketler[etiket] = oran
    return o1, ox, o2, marketler


def mac_detay_marketleri_getir(mac_bilgisi):
    mevcut = dict(mac_bilgisi.get("Nesine_Marketler") or {})
    kod = str(mac_bilgisi.get("Kod") or "").strip()
    iddaa_id = str(mac_bilgisi.get("Iddaa_ID") or "").strip()

    if kod:
        for url in [
            f"https://bulten.nesine.com/api/bulten/geteventdetail?eventId={kod}",
            f"https://cdnbulten.nesine.com/api/bulten/geteventdetail?eventId={kod}",
        ]:
            try:
                r = requests.get(url, headers=NESINE_HEADERS, timeout=10)
                if r.status_code == 200:
                    v = r.json()
                    ma = (v.get("d") or {}).get("MA") or (v.get("sg") or {}).get("MA") or v.get("MA") or []
                    if ma:
                        _, _, _, _, detay_m = _nesine_marketleri_coz(ma)
                        mevcut.update(detay_m)
                        break
            except Exception:
                continue

    hedef_id = iddaa_id or kod
    if hedef_id:
        for url in [
            f"https://sportsbookv2.iddaa.com/sportsbook/events/{hedef_id}",
            f"https://aping.iddaa.com/sportsbook/events/{hedef_id}",
        ]:
            try:
                r = requests.get(url, headers=IDDAA_HEADERS, timeout=10)
                if r.status_code == 200:
                    v = r.json()
                    ev_obj = v.get("data") or v
                    if isinstance(ev_obj, dict) and ev_obj.get("m"):
                        _, _, _, id_m = _iddaa_event_marketleri_coz(ev_obj)
                        for k, val in id_m.items():
                            if k not in mevcut:
                                mevcut[k] = val
                        break
            except Exception:
                continue

    return {k: round(float(v), 2) for k, v in mevcut.items() if float(v) >= 1.25}


def _nesine_ham_veri_cek():
    uc_noktalar = [
        ("GET", "https://cdnbulten.nesine.com/api/bulten/getprebultenfull"),
        ("GET", "https://bulten.nesine.com/api/bulten/getprebultenfull"),
        ("POST", "https://bulten.nesine.com/api/bulten/getprebultenfull"),
        ("GET", "https://bulten.nesine.com/api/bulten/getprebulten?sportType=1"),
    ]
    for metod, url in uc_noktalar:
        try:
            if metod == "GET":
                r = requests.get(url, headers=NESINE_HEADERS, timeout=14)
            else:
                r = requests.post(url, json={"sportType": 1}, headers=NESINE_HEADERS, timeout=14)
            if r.status_code != 200:
                continue
            veri = r.json()
            if isinstance(veri, dict):
                ea = (
                    (veri.get("sg") or {}).get("EA")
                    or ((veri.get("d") or {}).get("sg") or {}).get("EA")
                    or veri.get("EA")
                )
                if isinstance(ea, list) and len(ea) > 0:
                    return ea
        except Exception:
            continue
    return []


def nesine_bulten_getir():
    simdi = simdi_tr()
    bugun_baslangic = simdi.replace(hour=0, minute=0, second=0, microsecond=0)
    bitis_tr = bugun_baslangic + timedelta(days=7)

    mackolik_havuz = {}
    for i in range(7):
        g_str = (bugun_baslangic + timedelta(days=i)).strftime("%d.%m.%Y")
        mackolik_havuz[g_str] = mackolik_gunluk_maclar(g_str)

    ea_listesi = _nesine_ham_veri_cek()
    iddaa_listesi = _iddaa_merkezi_bulten_cek()

    maclar = []
    for ev in ea_listesi:
        if not isinstance(ev, dict):
            continue
        spor_tipi = str(ev.get("TYPE") or ev.get("GT") or "1").strip()
        if spor_tipi != "1":
            continue

        dt_tr = _nesine_tarih_coz(ev)
        if dt_tr is None or dt_tr < simdi or dt_tr >= bitis_tr:
            continue

        ev_takim = str(ev.get("HN") or "").strip()
        dep_takim = str(ev.get("AN") or "").strip()
        if not ev_takim or not dep_takim:
            continue

        tarih_str = dt_tr.strftime("%d.%m.%Y")
        lig_adi = str(ev.get("LN") or ev.get("LC") or "Genel").strip()
        kod = str(ev.get("C") or ev.get("CODE") or ev.get("EID") or "")
        o1, ox, o2, ou25, marketler = _nesine_marketleri_coz(ev.get("MA") or [])

        iddaa_id = ""
        for iev in iddaa_listesi:
            if _takim_eslesme_skoru(ev_takim, iev.get("hn", "")) >= 0.5 and _takim_eslesme_skoru(dep_takim, iev.get("an", "")) >= 0.5:
                iddaa_id = str(iev.get("i") or "")
                io1, iox, io2, imark = _iddaa_event_marketleri_coz(iev)
                o1 = o1 or io1
                ox = ox or iox
                o2 = o2 or io2
                for k, val in imark.items():
                    if k not in marketler:
                        marketler[k] = val
                break

        m_id = m_ev_id = m_dep_id = None
        for m_row in mackolik_havuz.get(tarih_str, []):
            if isinstance(m_row, list) and len(m_row) >= 6:
                if _takim_eslesme_skoru(ev_takim, m_row[2]) >= 0.5 and _takim_eslesme_skoru(dep_takim, m_row[4]) >= 0.5:
                    m_id = m_row[0]
                    m_ev_id = m_row[1]
                    m_dep_id = m_row[3]
                    break

        maclar.append({
            "Kod": kod,
            "Iddaa_ID": iddaa_id,
            "Mac_Zamani": dt_tr,
            "Tarih": tarih_str,
            "Gun_Adi": GUN_ISIMLERI[dt_tr.weekday()],
            "Saat": dt_tr.strftime("%H:%M"),
            "Lig": lig_adi,
            "Bes_Buyuk_TR": _ana_lig_mi(lig_adi),
            "Ev": ev_takim,
            "Dep": dep_takim,
            "Mac_Adi": f"{ev_takim} - {dep_takim}",
            "Oran_1": o1,
            "Oran_X": ox,
            "Oran_2": o2,
            "Oran_Ust25": ou25,
            "Nesine_Marketler": marketler,
            "mackolik_id": m_id,
            "mackolik_ev_id": m_ev_id,
            "mackolik_dep_id": m_dep_id,
        })

    if not maclar:
        return pd.DataFrame(columns=KOLONLAR)

    df = pd.DataFrame(maclar)
    df = df.drop_duplicates(subset=["Tarih", "Ev", "Dep"]).sort_values("Mac_Zamani", ascending=True).reset_index(drop=True)
    return df