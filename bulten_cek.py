from datetime import datetime, timezone, timedelta
import requests
import pandas as pd
from istatistik_motoru import takim_normalize, takim_eslesme_skoru

TR_TZ = timezone(timedelta(hours=3))

KOLONLAR = [
    "Kod", "Iddaa_ID", "Mac_Zamani", "Tarih", "Gun_Adi", "Saat",
    "Lig", "Bes_Buyuk_TR", "Ev", "Dep", "Mac_Adi",
    "Oran_1", "Oran_X", "Oran_2", "Oran_Ust25", "Oran_Acik", "Nesine_Marketler",
]

GUN_ISIMLERI = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]

IDDAA_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
    "Origin": "https://www.iddaa.com",
    "Referer": "https://www.iddaa.com/",
}

NESINE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
    "Origin": "https://www.nesine.com",
    "Referer": "https://www.nesine.com/iddaa",
}

GECERLI_IY_MS = {"1/1", "1/0", "1/2", "0/1", "0/0", "0/2", "2/1", "2/0", "2/2"}

ANA_LIG_ANAHTARLARI = [
    "türkiye süper lig", "süper lig",
    "ingiltere premier", "premier lig", "premier league",
    "ispanya laliga", "la liga",
    "italya serie a", "serie a",
    "almanya bundesliga", "bundesliga",
    "fransa ligue 1", "ligue 1",
    "şampiyonlar ligi", "avrupa ligi", "konferans ligi", "uefa",
]

VARSAYILAN_IDDAA_MT = {
    1: "Maç Sonucu",
    2: "Çifte Şans",
    3: "Handikaplı Maç Sonucu",
    6: "Karşılıklı Gol",
    7: "1. Yarı Sonucu",
    8: "1. Yarı / Maç Sonucu",
    11: "Toplam Gol Aralığı",
    12: "Tek/Çift",
    13: "Maç Sonucu ve Alt/Üst",
    14: "Alt/Üst",
    15: "Maç Sonucu ve Karşılıklı Gol",
    21: "Alt/Üst",
    22: "1. Yarı Alt/Üst",
    23: "2. Yarı Alt/Üst",
    24: "Ev Sahibi Alt/Üst",
    25: "Deplasman Alt/Üst",
    71: "1. Yarı Alt/Üst",
    72: "2. Yarı Alt/Üst",
    81: "Ev Sahibi Alt/Üst",
    82: "Deplasman Alt/Üst",
    101: "Alt/Üst",
}

_MARKET_TIPLERI_SOZLUK = {}
_SOZLUK_SON_DENEME = 0.0
_NESINE_CACHE = {"ts": 0.0, "ea": []}
_NESINE_HATA_TS = 0.0
_DETAY_CACHE = {}


def simdi_tr():
    return datetime.now(TR_TZ).replace(tzinfo=None)


def _ana_lig_mi(lig_adi):
    l = str(lig_adi).lower()
    if any(k in l for k in ["2.", "3.", "kadın", "women", "u19", "u21", "rezerv", "amatör"]):
        return False
    return any(k in l for k in ANA_LIG_ANAHTARLARI)


def _iddaa_market_sozlugu_yukle():
    global _MARKET_TIPLERI_SOZLUK, _SOZLUK_SON_DENEME
    if len(_MARKET_TIPLERI_SOZLUK) > len(VARSAYILAN_IDDAA_MT):
        return _MARKET_TIPLERI_SOZLUK

    _MARKET_TIPLERI_SOZLUK.update(VARSAYILAN_IDDAA_MT)
    simdi_ts = datetime.now().timestamp()
    if simdi_ts - _SOZLUK_SON_DENEME < 600:
        return _MARKET_TIPLERI_SOZLUK

    _SOZLUK_SON_DENEME = simdi_ts
    for url in [
        "https://sportsbookv2.iddaa.com/sportsbook/market-types",
        "https://aping.iddaa.com/sportsbook/market-types",
    ]:
        try:
            r = requests.get(url, headers=IDDAA_HEADERS, timeout=(2.5, 4.0))
            if r.status_code == 200:
                v = r.json()
                data_obj = v.get("data") if isinstance(v, dict) else v
                ham = None
                if isinstance(data_obj, dict):
                    ham = data_obj.get("marketTypes") or data_obj
                elif isinstance(data_obj, list):
                    ham = data_obj
                elif isinstance(v, dict):
                    ham = v.get("marketTypes")

                if isinstance(ham, list):
                    for item in ham:
                        if not isinstance(item, dict):
                            continue
                        mid = item.get("i") if item.get("i") is not None else item.get("id")
                        mad = item.get("n") or item.get("name")
                        if mid is not None and mad:
                            _MARKET_TIPLERI_SOZLUK[int(mid)] = str(mad).strip()
                elif isinstance(ham, dict):
                    for k, item in ham.items():
                        try:
                            mid = int(k)
                        except Exception:
                            continue
                        mad = item.get("n") or item.get("name") if isinstance(item, dict) else str(item)
                        if mad:
                            _MARKET_TIPLERI_SOZLUK[mid] = str(mad).strip()

                if len(_MARKET_TIPLERI_SOZLUK) > len(VARSAYILAN_IDDAA_MT):
                    return _MARKET_TIPLERI_SOZLUK
        except Exception:
            continue
    return _MARKET_TIPLERI_SOZLUK


def _sov_temizle(sov):
    s = str(sov or "").strip().replace(",", ".")
    if not s:
        return ""
    try:
        f = float(s)
        return str(int(f)) if f.is_integer() else f"{f:g}"
    except Exception:
        return s


def _market_etiket_standartlastir(mtid, mn, sov, n_val):
    mt_int = None
    if mtid is not None and str(mtid).strip() != "":
        try:
            mt_int = int(mtid)
        except Exception:
            mt_int = None

    if not mn and mt_int is not None:
        mn = _iddaa_market_sozlugu_yukle().get(mt_int, "")

    mn_l = str(mn or "").lower().strip()
    sov_s = _sov_temizle(sov)
    n_s = str(n_val or "").strip()
    n_l = n_s.lower()

    if mt_int == 1 or mn_l == "maç sonucu":
        if n_s == "1":
            return "MS 1"
        if n_s in ("0", "X", "x"):
            return "MS 0"
        if n_s == "2":
            return "MS 2"
        return None

    if mt_int == 2 or "çifte şans" in mn_l:
        if n_s in ("1-0", "1-X", "10", "1X", "1x"):
            return "Çifte Şans 1-0"
        if n_s in ("1-2", "12"):
            return "Çifte Şans 1-2"
        if n_s in ("0-2", "X-2", "02", "X2", "x2"):
            return "Çifte Şans 0-2"
        return None

    if "handikaplı maç sonucu" in mn_l and n_s in ("1", "0", "X", "2"):
        t = "0" if n_s == "X" else n_s
        return f"Handikaplı MS {t} ({sov_s})" if sov_s else f"Handikaplı MS {t}"

    if ("alt/üst" in mn_l or "toplam gol alt/üst" in mn_l) and all(
        x not in mn_l
        for x in [
            "1. yarı", "ilk yarı", "2. yarı", "ikinci yarı",
            "ev", "dep", "takım", "maç sonucu", "korner", "kart",
        ]
    ):
        if sov_s in ("1.5", "2.5", "3.5", "4.5"):
            if "alt" in n_l:
                return f"{sov_s} Gol Alt"
            if "üst" in n_l:
                return f"{sov_s} Gol Üst"
        return None

    if (mt_int == 6 or "karşılıklı gol" in mn_l) and all(
        x not in mn_l for x in ["1. yarı", "2. yarı", "maç sonucu"]
    ):
        if n_l == "var":
            return "KG Var"
        if n_l == "yok":
            return "KG Yok"
        return None

    if "toplam gol aralığı" in mn_l and n_s in ("0-1", "2-3", "4-5", "6+"):
        return f"Toplam Gol {n_s}"
    if "tek/çift" in mn_l or "tek / çift" in mn_l:
        if n_l == "tek":
            return "Toplam Gol Tek"
        if n_l == "çift":
            return "Toplam Gol Çift"
    if "ilk gol" in mn_l or "1. golü" in mn_l:
        return f"İlk Gol: {n_s}"

    if mt_int == 7 or mn_l in ("1. yarı sonucu", "ilk yarı sonucu"):
        if n_s == "1":
            return "İY 1"
        if n_s in ("0", "X", "x"):
            return "İY 0"
        if n_s == "2":
            return "İY 2"
        return None

    if ("1. yarı" in mn_l or "ilk yarı" in mn_l) and "alt/üst" in mn_l:
        if sov_s in ("0.5", "1.5", "2.5"):
            if "alt" in n_l:
                return f"İY {sov_s} Gol Alt"
            if "üst" in n_l:
                return f"İY {sov_s} Gol Üst"
        return None

    if ("2. yarı" in mn_l or "ikinci yarı" in mn_l) and "alt/üst" in mn_l:
        if sov_s in ("0.5", "1.5", "2.5"):
            if "alt" in n_l:
                return f"2. Yarı {sov_s} Gol Alt"
            if "üst" in n_l:
                return f"2. Yarı {sov_s} Gol Üst"
        return None

    if mt_int == 8 or "1. yarı / maç sonucu" in mn_l or "ilk yarı / maç sonucu" in mn_l:
        temiz_iyms = n_s.replace("-", "/").replace("X", "0").replace("x", "0")
        if temiz_iyms in GECERLI_IY_MS:
            return f"İY/MS {temiz_iyms}"
        return None

    if "en çok gol olacak yarı" in mn_l or "hangi yarıda daha fazla gol" in mn_l:
        return f"En Çok Gol Yarı: {n_s}"

    if "maç sonucu ve" in mn_l and "alt/üst" in mn_l:
        taraf = (
            "MS 1" if n_s.startswith("1")
            else ("MS 2" if n_s.startswith("2") else ("MS 0" if n_s.startswith(("0", "X")) else ""))
        )
        yon = "Üst" if "üst" in n_l else ("Alt" if "alt" in n_l else "")
        barem = (
            sov_s if sov_s in ("1.5", "2.5", "3.5", "4.5")
            else ("2.5" if "2.5" in n_s else ("1.5" if "1.5" in n_s else ""))
        )
        if taraf and yon and barem:
            return f"{taraf} ve {barem} {yon}"
        return None

    if "maç sonucu ve karşılıklı gol" in mn_l:
        taraf = (
            "MS 1" if n_s.startswith("1")
            else ("MS 2" if n_s.startswith("2") else ("MS 0" if n_s.startswith(("0", "X")) else ""))
        )
        kg = "KG Var" if "var" in n_l else ("KG Yok" if "yok" in n_l else "")
        if taraf and kg:
            return f"{taraf} ve {kg}"
        return None

    if ("ev sahibi" in mn_l or "1. takım" in mn_l) and "alt/üst" in mn_l and sov_s in ("0.5", "1.5", "2.5"):
        if "alt" in n_l:
            return f"Ev Sahibi {sov_s} Alt"
        if "üst" in n_l:
            return f"Ev Sahibi {sov_s} Üst"
        return None

    if ("deplasman" in mn_l or "2. takım" in mn_l) and "alt/üst" in mn_l and sov_s in ("0.5", "1.5", "2.5"):
        if "alt" in n_l:
            return f"Deplasman {sov_s} Alt"
        if "üst" in n_l:
            return f"Deplasman {sov_s} Üst"
        return None

    if "gol yemeden kazanır" in mn_l:
        return f"{mn}: {n_s}"

    if "korner" in mn_l or "kart" in mn_l:
        return f"{mn} ({sov_s}): {n_s}" if sov_s else f"{mn}: {n_s}"

    if "gol atar" in mn_l or "oyuncu" in mn_l:
        return f"Oyuncu ({mn}): {n_s}"

    if "maç skoru" in mn_l:
        return f"Skor: {n_s}"

    if mn and n_s:
        return f"{mn} ({sov_s}): {n_s}" if sov_s else f"{mn}: {n_s}"

    return None


def _iddaa_event_marketleri_coz(iddaa_ev):
    marketler = {}
    o1 = ox = o2 = ou25 = None
    for m in (iddaa_ev.get("m") or []):
        if not isinstance(m, dict):
            continue
        mtid = m.get("mt") if m.get("mt") is not None else m.get("mtid")
        mn = str(m.get("n") or m.get("mn") or "").strip()
        sov = m.get("h") if m.get("h") is not None else m.get("sov")
        for o in (m.get("o") or []):
            if not isinstance(o, dict):
                continue
            n_val = str(o.get("n") or "").strip()
            ham_oran = o.get("odd") if o.get("odd") is not None else (o.get("o") if o.get("o") is not None else o.get("w"))
            try:
                oran = round(float(ham_oran), 2)
            except Exception:
                continue
            if oran < 1.25:
                continue
            etiket = _market_etiket_standartlastir(mtid, mn, sov, n_val)
            if not etiket:
                continue
            if etiket == "MS 1":
                o1 = oran
            elif etiket == "MS 0":
                ox = oran
            elif etiket == "MS 2":
                o2 = oran
            elif etiket == "2.5 Gol Üst":
                ou25 = oran
            marketler[etiket] = oran
    return o1, ox, o2, ou25, marketler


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
        sov = m.get("SOV")
        for oc in (m.get("OCA") or []):
            if not isinstance(oc, dict):
                continue
            n_val = str(oc.get("N") or "").strip()
            try:
                oran = round(float(oc.get("O")), 2)
            except Exception:
                continue
            if oran < 1.25:
                continue
            etiket = _market_etiket_standartlastir(mtid, mn, sov, n_val)
            if not etiket:
                continue
            if etiket == "MS 1":
                o1 = oran
            elif etiket == "MS 0":
                ox = oran
            elif etiket == "MS 2":
                o2 = oran
            elif etiket == "2.5 Gol Üst":
                ou25 = oran
            marketler[etiket] = oran
    return o1, ox, o2, ou25, marketler


def _iddaa_merkezi_cek():
    for url in [
        "https://sportsbookv2.iddaa.com/sportsbook/events?st=1&type=0&version=0",
        "https://aping.iddaa.com/sportsbook/events?st=1&type=0&version=0",
    ]:
        try:
            r = requests.get(url, headers=IDDAA_HEADERS, timeout=(3.0, 6.0))
            if r.status_code == 200:
                v = r.json()
                events = ((v.get("data") or {}).get("events")) or v.get("events") or []
                if events:
                    return events
        except Exception:
            continue
    return []


def _nesine_yedek_cek():
    global _NESINE_HATA_TS
    simdi_ts = datetime.now().timestamp()
    if _NESINE_CACHE["ea"] and (simdi_ts - _NESINE_CACHE["ts"] < 600):
        return _NESINE_CACHE["ea"]
    if simdi_ts - _NESINE_HATA_TS < 600:
        return []

    for url in [
        "https://cdnbulten.nesine.com/api/bulten/getprebultenfull",
        "https://bulten.nesine.com/api/bulten/getprebultenfull",
    ]:
        try:
            r = requests.get(url, headers=NESINE_HEADERS, timeout=(2.5, 4.5))
            if r.status_code == 200:
                v = r.json()
                ea = ((v.get("sg") or {}).get("EA")) or (((v.get("d") or {}).get("sg") or {}).get("EA")) or []
                if ea:
                    _NESINE_CACHE["ts"] = simdi_ts
                    _NESINE_CACHE["ea"] = ea
                    return ea
        except Exception:
            continue

    _NESINE_HATA_TS = simdi_ts
    return []


def _nesine_event_id_bul(kod="", ev_ad="", dep_ad=""):
    ea_list = _nesine_yedek_cek()
    if not ea_list:
        return "", []

    kod_s = str(kod or "").strip()
    ev_n = takim_normalize(ev_ad)
    dep_n = takim_normalize(dep_ad)

    for ev in ea_list:
        if not isinstance(ev, dict):
            continue
        if str(ev.get("TYPE") or ev.get("GT") or "1").strip() != "1":
            continue
        c_val = str(ev.get("C") or ev.get("CODE") or "").strip()
        if kod_s and c_val == kod_s:
            nes_id = str(ev.get("EV") or ev.get("ID") or c_val).strip()
            return nes_id, (ev.get("MA") or [])

    if ev_n and dep_n:
        for ev in ea_list:
            if not isinstance(ev, dict):
                continue
            if str(ev.get("TYPE") or ev.get("GT") or "1").strip() != "1":
                continue
            hn = str(ev.get("HN") or "").strip()
            an = str(ev.get("AN") or "").strip()
            if takim_eslesme_skoru(ev_n, hn) >= 0.70 and takim_eslesme_skoru(dep_n, an) >= 0.70:
                nes_id = str(ev.get("EV") or ev.get("ID") or ev.get("C") or "").strip()
                return nes_id, (ev.get("MA") or [])

    return "", []


def mac_detay_marketleri_getir(mac_bilgisi):
    if not isinstance(mac_bilgisi, dict):
        return {}

    iddaa_id = str(mac_bilgisi.get("Iddaa_ID") or "").strip()
    kod = str(mac_bilgisi.get("Kod") or "").strip()
    ev_ad = str(mac_bilgisi.get("Ev") or "").strip()
    dep_ad = str(mac_bilgisi.get("Dep") or "").strip()
    cache_key = iddaa_id or kod or f"{ev_ad}_{dep_ad}"

    simdi_ts = datetime.now().timestamp()
    if cache_key in _DETAY_CACHE and (simdi_ts - _DETAY_CACHE[cache_key]["ts"] < 600):
        return dict(_DETAY_CACHE[cache_key]["veri"])

    _iddaa_market_sozlugu_yukle()
    mevcut = {}
    ham_mevcut = mac_bilgisi.get("Nesine_Marketler")
    if isinstance(ham_mevcut, dict):
        for k, v in ham_mevcut.items():
            try:
                fv = round(float(v), 2)
                if fv >= 1.25:
                    mevcut[str(k)] = fv
            except Exception:
                continue

    if iddaa_id:
        for url in [
            f"https://sportsbookv2.iddaa.com/sportsbook/events/{iddaa_id}",
            f"https://aping.iddaa.com/sportsbook/events/{iddaa_id}",
        ]:
            try:
                r = requests.get(url, headers=IDDAA_HEADERS, timeout=(2.5, 4.0))
                if r.status_code == 200:
                    v = r.json()
                    ev_obj = v.get("data") or v
                    if isinstance(ev_obj, dict) and ev_obj.get("m"):
                        _, _, _, _, id_m = _iddaa_event_marketleri_coz(ev_obj)
                        mevcut.update(id_m)
                        break
            except Exception:
                continue

    if len(mevcut) < 12 and (simdi_ts - _NESINE_HATA_TS >= 600):
        nes_id, pre_ma = _nesine_event_id_bul(kod=kod, ev_ad=ev_ad, dep_ad=dep_ad)
        if pre_ma:
            _, _, _, _, pre_m = _nesine_marketleri_coz(pre_ma)
            for k, val in pre_m.items():
                if k not in mevcut and val >= 1.25:
                    mevcut[k] = val

        hedef_id = nes_id or kod
        if hedef_id and len(mevcut) < 12:
            for url in [
                f"https://bulten.nesine.com/api/bulten/geteventdetail?eventId={hedef_id}",
                f"https://cdnbulten.nesine.com/api/bulten/geteventdetail?eventId={hedef_id}",
            ]:
                try:
                    r = requests.get(url, headers=NESINE_HEADERS, timeout=(2.5, 4.0))
                    if r.status_code == 200:
                        v = r.json()
                        ma = (v.get("d") or {}).get("MA") or (v.get("sg") or {}).get("MA") or v.get("MA") or []
                        if ma:
                            _, _, _, _, nes_m = _nesine_marketleri_coz(ma)
                            for k, val in nes_m.items():
                                if k not in mevcut and val >= 1.25:
                                    mevcut[k] = val
                            break
                except Exception:
                    continue

    sonuc = {k: round(float(v), 2) for k, v in mevcut.items() if float(v) >= 1.25}
    _DETAY_CACHE[cache_key] = {"ts": simdi_ts, "veri": sonuc}
    return sonuc


def iddaa_bulten_getir():
    simdi = simdi_tr()
    bugun_baslangic = simdi.replace(hour=0, minute=0, second=0, microsecond=0)
    bitis_tr = bugun_baslangic + timedelta(days=7)

    _iddaa_market_sozlugu_yukle()
    iddaa_events = _iddaa_merkezi_cek()
    maclar = []

    if iddaa_events:
        for ev in iddaa_events:
            if not isinstance(ev, dict):
                continue
            ts = ev.get("d") or ev.get("ed")
            if ts is None:
                continue
            try:
                val = float(ts)
                if val > 1e12:
                    val /= 1000.0
                dt_tr = datetime.fromtimestamp(val, tz=timezone.utc).astimezone(TR_TZ).replace(tzinfo=None)
            except Exception:
                continue

            if dt_tr < simdi or dt_tr >= bitis_tr:
                continue

            ev_takim = str(ev.get("hn") or "").strip()
            dep_takim = str(ev.get("an") or "").strip()
            if not ev_takim or not dep_takim:
                continue

            lig_adi = str(ev.get("cn") or ev.get("ln") or "Genel").strip()
            iddaa_id = str(ev.get("i") or "")
            kod = str(ev.get("c") or iddaa_id)
            o1, ox, o2, ou25, marketler = _iddaa_event_marketleri_coz(ev)

            maclar.append({
                "Kod": kod,
                "Iddaa_ID": iddaa_id,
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
                "Oran_Acik": len(marketler) > 0,
                "Nesine_Marketler": marketler,
            })

    if not maclar:
        for ev in _nesine_yedek_cek():
            if not isinstance(ev, dict):
                continue
            if str(ev.get("TYPE") or ev.get("GT") or "1").strip() != "1":
                continue
            ts = ev.get("ESD") or ev.get("TS")
            if ts is None:
                continue
            try:
                val = float(ts)
                if val > 1e12:
                    val /= 1000.0
                dt_tr = datetime.fromtimestamp(val, tz=timezone.utc).astimezone(TR_TZ).replace(tzinfo=None)
            except Exception:
                continue
            if dt_tr < simdi or dt_tr >= bitis_tr:
                continue
            ev_takim = str(ev.get("HN") or "").strip()
            dep_takim = str(ev.get("AN") or "").strip()
            if not ev_takim or not dep_takim:
                continue
            lig_adi = str(ev.get("LN") or ev.get("LC") or "Genel").strip()
            kod = str(ev.get("C") or ev.get("CODE") or "")
            o1, ox, o2, ou25, marketler = _nesine_marketleri_coz(ev.get("MA") or [])
            maclar.append({
                "Kod": kod,
                "Iddaa_ID": "",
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
                "Oran_Acik": len(marketler) > 0,
                "Nesine_Marketler": marketler,
            })

    if not maclar:
        return pd.DataFrame(columns=KOLONLAR)

    df = pd.DataFrame(maclar)
    df = df.drop_duplicates(subset=["Tarih", "Ev", "Dep"]).sort_values("Mac_Zamani", ascending=True).reset_index(drop=True)
    return df


nesine_bulten_getir = iddaa_bulten_getir
