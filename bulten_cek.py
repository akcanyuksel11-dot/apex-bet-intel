from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
import requests
import pandas as pd

TR_TZ = timezone(timedelta(hours=3))

KOLONLAR = [
    "Kod", "Mac_Zamani", "Tarih", "Gun_Adi", "Saat",
    "Lig", "Bes_Buyuk_TR", "Ev", "Dep", "Mac_Adi",
    "Oran_1", "Oran_X", "Oran_2", "Oran_Ust25",
]

ESPN_LIGLER = [
    ("eng.1", "İngiltere Premier Lig", True),
    ("esp.1", "İspanya La Liga", True),
    ("ita.1", "İtalya Serie A", True),
    ("ger.1", "Almanya Bundesliga", True),
    ("fra.1", "Fransa Ligue 1", True),
    ("tur.1", "Türkiye Süper Lig", True),
    ("uefa.champions", "UEFA Şampiyonlar Ligi", True),
    ("uefa.europa", "UEFA Avrupa Ligi", True),
    ("uefa.europa.conf", "UEFA Konferans Ligi", True),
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
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
}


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


def _espn_url_cek(url, lig_adi, ana_lig, baslangic_tr, bitis_tr):
    maclar = []
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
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
        if durum == "post":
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
        url = f"https://www.thesportsdb.com/api/v1/json/3/eventsday.php?d={hedef_gun}&s=Soccer"
        try:
            r = requests.get(url, headers=HEADERS, timeout=10)
            if r.status_code != 200:
                continue
            events = r.json().get("events") or []
            for ev in events:
                ts = ev.get("strTimestamp")
                dt_tr = _iso_to_tr(ts) if ts else None
                if dt_tr is None:
                    d_s = ev.get("dateEvent", "")
                    t_s = (ev.get("strTime") or "00:00:00")[:5]
                    try:
                        dt_utc = datetime.strptime(f"{d_s} {t_s}", "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
                        dt_tr = dt_utc.astimezone(TR_TZ).replace(tzinfo=None)
                    except Exception:
                        continue
                if dt_tr < baslangic_tr or dt_tr >= bitis_tr:
                    continue
                ev_t = str(ev.get("strHomeTeam", "")).strip()
                dep_t = str(ev.get("strAwayTeam", "")).strip()
                lig_t = str(ev.get("strLeague", "Genel")).strip()
                if not ev_t or not dep_t:
                    continue
                ana = any(
                    k in lig_t.lower()
                    for k in ["premier league", "la liga", "serie a", "bundesliga", "ligue 1", "super lig", "süper lig", "champions league", "europa league"]
                )
                maclar.append({
                    "Kod": str(ev.get("idEvent", "")),
                    "Mac_Zamani": dt_tr,
                    "Tarih": dt_tr.strftime("%d.%m.%Y"),
                    "Gun_Adi": GUN_ISIMLERI[dt_tr.weekday()],
                    "Saat": dt_tr.strftime("%H:%M"),
                    "Lig": lig_t,
                    "Bes_Buyuk_TR": ana,
                    "Ev": ev_t,
                    "Dep": dep_t,
                    "Mac_Adi": f"{ev_t} - {dep_t}",
                    "Oran_1": None,
                    "Oran_X": None,
                    "Oran_2": None,
                    "Oran_Ust25": None,
                })
        except Exception:
            continue
    return maclar


def _openfootball_gelecek_cek(baslangic_tr, bitis_tr):
    dosyalar = [
        ("2026-27/en.1.json", "İngiltere Premier Lig"),
        ("2026-27/es.1.json", "İspanya La Liga"),
        ("2026-27/it.1.json", "İtalya Serie A"),
        ("2026-27/de.1.json", "Almanya Bundesliga"),
        ("2026-27/fr.1.json", "Fransa Ligue 1"),
    ]
    maclar = []
    for yol, lig_adi in dosyalar:
        url = f"https://raw.githubusercontent.com/openfootball/football.json/master/{yol}"
        try:
            r = requests.get(url, headers=HEADERS, timeout=10)
            if r.status_code != 200:
                continue
            for idx, m in enumerate(r.json().get("matches", [])):
                d_str = str(m.get("date", "")).strip()
                t_str = str(m.get("time") or "20:00").strip()[:5]
                try:
                    dt_utc = datetime.strptime(f"{d_str} {t_str}", "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
                    dt_tr = dt_utc.astimezone(TR_TZ).replace(tzinfo=None)
                except Exception:
                    continue
                if dt_tr < baslangic_tr or dt_tr >= bitis_tr:
                    continue
                ev_t = str(m.get("team1", "")).strip()
                dep_t = str(m.get("team2", "")).strip()
                if not ev_t or not dep_t:
                    continue
                maclar.append({
                    "Kod": f"of_{idx}_{d_str}",
                    "Mac_Zamani": dt_tr,
                    "Tarih": dt_tr.strftime("%d.%m.%Y"),
                    "Gun_Adi": GUN_ISIMLERI[dt_tr.weekday()],
                    "Saat": dt_tr.strftime("%H:%M"),
                    "Lig": lig_adi,
                    "Bes_Buyuk_TR": True,
                    "Ev": ev_t,
                    "Dep": dep_t,
                    "Mac_Adi": f"{ev_t} - {dep_t}",
                    "Oran_1": None,
                    "Oran_X": None,
                    "Oran_2": None,
                    "Oran_Ust25": None,
                })
        except Exception:
            continue
    return maclar


def nesine_bulten_getir():
    """
    Turkiye saatine (UTC+3) gore tam 7 gunluk haftalik mac programini ceker.
    """
    simdi = simdi_tr()
    bugun_baslangic = simdi.replace(hour=0, minute=0, second=0, microsecond=0)
    bitis_tr = bugun_baslangic + timedelta(days=7)

    gun_kodlari = [(bugun_baslangic + timedelta(days=i)).strftime("%Y%m%d") for i in range(7)]

    sorgu_gorevleri = []
    for slug, lig_adi, ana_lig in ESPN_LIGLER:
        sorgu_gorevleri.append((f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard", lig_adi, ana_lig))
        if ana_lig:
            for gk in gun_kodlari:
                sorgu_gorevleri.append((f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={gk}", lig_adi, ana_lig))

    tum_maclar = []
    with ThreadPoolExecutor(max_workers=20) as pool:
        isler = [
            pool.submit(_espn_url_cek, url, lig_adi, ana_lig, simdi, bitis_tr)
            for url, lig_adi, ana_lig in sorgu_gorevleri
        ]
        for islem in as_completed(isler):
            try:
                tum_maclar.extend(islem.result())
            except Exception:
                pass

    if len(tum_maclar) < 5:
        tum_maclar.extend(_sportsdb_yedek_cek(simdi, bitis_tr))
    if len(tum_maclar) < 5:
        tum_maclar.extend(_openfootball_gelecek_cek(simdi, bitis_tr))

    if not tum_maclar:
        return pd.DataFrame(columns=KOLONLAR)

    df = pd.DataFrame(tum_maclar)
    df = df.drop_duplicates(subset=["Tarih", "Ev", "Dep"]).sort_values("Mac_Zamani", ascending=True).reset_index(drop=True)
    return df