from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
import requests
import pandas as pd

TR_TZ = timezone(timedelta(hours=3))

ESPN_LIGLER = [
    # 5 Buyuk Lig + Turkiye Super Lig + UEFA Kupalari
    ("eng.1", "İngiltere Premier Lig", True),
    ("esp.1", "İspanya La Liga", True),
    ("ita.1", "İtalya Serie A", True),
    ("ger.1", "Almanya Bundesliga", True),
    ("fra.1", "Fransa Ligue 1", True),
    ("tur.1", "Türkiye Süper Lig", True),
    ("uefa.champions", "UEFA Şampiyonlar Ligi", True),
    ("uefa.europa", "UEFA Avrupa Ligi", True),
    ("uefa.europa.conf", "UEFA Konferans Ligi", True),
    # Diger Avrupa & Dunya Ligleri
    ("ned.1", "Hollanda Eredivisie", False),
    ("por.1", "Portekiz Primeira Liga", False),
    ("bel.1", "Belçika Pro League", False),
    ("sco.1", "İskoçya Premiership", False),
    ("eng.2", "İngiltere Championship", False),
    ("esp.2", "İspanya LaLiga 2", False),
    ("ita.2", "İtalya Serie B", False),
    ("ger.2", "Almanya 2. Bundesliga", False),
    ("fra.2", "Fransa Ligue 2", False),
    ("gre.1", "Yunanistan Süper Lig", False),
    ("aut.1", "Avusturya Bundesliga", False),
    ("sui.1", "İsviçre Süper Lig", False),
    ("den.1", "Danimarka Superliga", False),
    ("nor.1", "Norveç Eliteserien", False),
    ("swe.1", "İsveç Allsvenskan", False),
    ("rus.1", "Rusya Premier Lig", False),
    ("bra.1", "Brezilya Serie A", False),
    ("arg.1", "Arjantin Liga Profesional", False),
    ("usa.1", "ABD MLS", False),
    ("mex.1", "Meksika Liga MX", False),
    ("sau.1", "Suudi Pro Lig", False),
    ("jpn.1", "Japonya J1 League", False),
    ("aus.1", "Avustralya A-League", False),
]

GUN_ISIMLERI = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0"}


def simdi_tr():
    return datetime.now(TR_TZ).replace(tzinfo=None)


def _american_to_decimal(val):
    if val is None:
        return None
    try:
        ml = float(val)
        if ml == 0:
            return None
        dec = 1.0 + (ml / 100.0) if ml > 0 else 1.0 + (100.0 / abs(ml))
        return round(dec, 2) if dec > 1.01 else None
    except Exception:
        return None


def _iso_to_tr(iso_str):
    if not iso_str:
        return None
    try:
        dt_utc = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        return dt_utc.astimezone(TR_TZ).replace(tzinfo=None)
    except Exception:
        return None


def _espn_tek_lig_cek(slug, lig_adi, ana_lig, tarih_araligi, baslangic_tr, bitis_tr):
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={tarih_araligi}&limit=200"
    maclar = []
    try:
        r = requests.get(url, headers=HEADERS, timeout=12)
        if r.status_code != 200:
            return maclar
        veri = r.json()
    except Exception:
        return maclar

    for ev in veri.get("events", []):
        dt_tr = _iso_to_tr(ev.get("date"))
        if dt_tr is None or dt_tr < baslangic_tr or dt_tr >= bitis_tr:
            continue

        comps = ev.get("competitions", [])
        if not comps:
            continue
        comp = comps[0]

        durum = comp.get("status", {}).get("type", {}).get("state", "pre")
        if durum != "pre":
            continue

        ev_takim = dep_takim = ""
        for c in comp.get("competitors", []):
            takim_ad = c.get("team", {}).get("displayName") or c.get("team", {}).get("name") or ""
            if c.get("homeAway") == "home":
                ev_takim = str(takim_ad).strip()
            elif c.get("homeAway") == "away":
                dep_takim = str(takim_ad).strip()

        if not ev_takim or not dep_takim:
            continue

        # Arka plan piyasa kalibrasyonu icin gizli veri (arayuzde gosterilmez)
        o1 = ox = o2 = ou = None
        odds_list = comp.get("odds", [])
        if odds_list and isinstance(odds_list[0], dict):
            od = odds_list[0]
            o1 = _american_to_decimal((od.get("homeTeamOdds") or {}).get("moneyLine"))
            o2 = _american_to_decimal((od.get("awayTeamOdds") or {}).get("moneyLine"))
            ox = _american_to_decimal((od.get("drawOdds") or {}).get("moneyLine"))
            try:
                ou_val = float(od.get("overUnder")) if od.get("overUnder") is not None else None
                if ou_val == 2.5:
                    ou = 1.85
            except Exception:
                pass

        maclar.append({
            "Kod": str(ev.get("id", "")),
            "Mac_Zamani": dt_tr,
            "Tarih": dt_tr.strftime("%d.%m.%Y"),
            "Gun_Adi": GUN_ISIMLERI[dt_tr.weekday()],
            "Saat": dt_tr.strftime("%H:%M"),
            "Lig": lig_adi,
            "Bes_Buyuk_TR": ana_lig,
            "Ev": ev_takim,
            "Dep": dep_takim,
            "Mac_Adi": f"{ev_takim} - {dep_takim}",
            "Oran_1": o1,
            "Oran_X": ox,
            "Oran_2": o2,
            "Oran_Ust25": ou,
        })

    return maclar


def _sportsdb_yedek_cek(baslangic_tr, bitis_tr):
    maclar = []
    for gun_offset in range(7):
        hedef_gun = (baslangic_tr + timedelta(days=gun_offset)).strftime("%Y-%m-%d")
        url = f"