from datetime import datetime, timezone, timedelta
import requests
import pandas as pd

TR_TZ = timezone(timedelta(hours=3))

KOLONLAR = [
    "Kod", "Mac_Zamani", "Tarih", "Gun_Adi", "Saat",
    "Lig", "Bes_Buyuk_TR", "Ev", "Dep", "Mac_Adi",
    "Oran_1", "Oran_X", "Oran_2", "Oran_Ust25", "Nesine_Marketler",
]

GUN_ISIMLERI = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]

NESINE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
    "Origin": "https://www.nesine.com",
    "Referer": "https://www.nesine.com/iddaa",
}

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


def _nesine_marketleri_coz(ma_listesi):
    """
    Nesine MA (Market Array) listesinden gercek oranlari cikarir.
    Oran_1, Oran_X, Oran_2 benzerlik motoru icin saklanir;
    Nesine_Marketler sozlugune yalnizca orani >= 1.25 olan marketler alinir.
    """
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

            etiket = None
            if mtid == 1 or mn.lower() == "maç sonucu":
                if n_val == "1":
                    o1 = oran
                    etiket = "MS 1"
                elif n_val in ("0", "X"):
                    ox = oran
                    etiket = "MS 0"
                elif n_val == "2":
                    o2 = oran
                    etiket = "MS 2"
            elif mtid == 2 or "çifte şans" in mn.lower():
                if n_val in ("1-0", "1-X"):
                    etiket = "Çifte Şans 1-0"
                elif n_val == "1-2":
                    etiket = "Çifte Şans 1-2"
                elif n_val in ("0-2", "X-2"):
                    etiket = "Çifte Şans 0-2"
            elif mtid in (3, 101) or ("alt/üst" in mn.lower() and sov == "2.5"):
                if n_val == "Alt":
                    etiket = "2.5 Gol Alt"
                elif n_val == "Üst":
                    ou25 = oran
                    etiket = "2.5 Gol Üst"
            elif mtid == 4 or ("alt/üst" in mn.lower() and sov == "1.5"):
                if n_val == "Alt":
                    etiket = "1.5 Gol Alt"
                elif n_val == "Üst":
                    etiket = "1.5 Gol Üst"
            elif mtid == 5 or ("alt/üst" in mn.lower() and sov == "3.5"):
                if n_val == "Alt":
                    etiket = "3.5 Gol Alt"
                elif n_val == "Üst":
                    etiket = "3.5 Gol Üst"
            elif mtid == 6 or "karşılıklı gol" in mn.lower():
                if n_val == "Var":
                    etiket = "KG Var"
                elif n_val == "Yok":
                    etiket = "KG Yok"
            elif mtid == 7 or "1. yarı sonucu" in mn.lower() or "ilk yarı sonucu" in mn.lower():
                if n_val == "1":
                    etiket = "İY 1"
                elif n_val in ("0", "X"):
                    etiket = "İY 0"
                elif n_val == "2":
                    etiket = "İY 2"
            elif mtid == 8 or "1. yarı / maç sonucu" in mn.lower():
                etiket = f"İY/MS {n_val}"
            elif mtid == 12 or ("1. yarı" in mn.lower() and sov == "0.5"):
                if n_val == "Alt":
                    etiket = "İY 0.5 Gol Alt"
                elif n_val == "Üst":
                    etiket = "İY 0.5 Gol Üst"
            elif mtid == 13 or ("1. yarı" in mn.lower() and sov == "1.5"):
                if n_val == "Alt":
                    etiket = "İY 1.5 Gol Alt"
                elif n_val == "Üst":
                    etiket = "İY 1.5 Gol Üst"
            elif mn:
                etiket = f"{mn} ({sov}): {n_val}" if sov else f"{mn}: {n_val}"

            if etiket and oran >= 1.25:
                marketler[etiket] = oran

    return o1, ox, o2, ou25, marketler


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
    """
    Dogrudan Nesine.com canli bulteninden tum futbol maclarini ve
    gercek oranlarini Turkiye saatine (TSI / UTC+3) gore ceker.
    """
    simdi = simdi_tr()
    bugun_baslangic = simdi.replace(hour=0, minute=0, second=0, microsecond=0)
    bitis_tr = bugun_baslangic + timedelta(days=7)

    ea_listesi = _nesine_ham_veri_cek()
    if not ea_listesi:
        return pd.DataFrame(columns=KOLONLAR)

    maclar = []
    for ev in ea_listesi:
        if not isinstance(ev, dict):
            continue

        # Yalnizca Futbol maclari (Nesine sport type = 1)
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

        lig_adi = str(ev.get("LN") or ev.get("LC") or "Genel").strip()
        kod = str(ev.get("C") or ev.get("CODE") or ev.get("EID") or "")
        o1, ox, o2, ou25, marketler = _nesine_marketleri_coz(ev.get("MA") or [])

        maclar.append({
            "Kod": kod,
            "Mac_Zamani": dt_tr,
            "Tarih": dt_tr.strftime("%d.%m.%Y"),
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
        })

    if not maclar:
        return pd.DataFrame(columns=KOLONLAR)

    df = pd.DataFrame(maclar)
    df = df.drop_duplicates(subset=["Tarih", "Ev", "Dep"]).sort_values("Mac_Zamani", ascending=True).reset_index(drop=True)
    return df