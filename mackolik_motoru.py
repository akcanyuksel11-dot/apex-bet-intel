import math
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import requests

try:
    import cloudscraper
    _SCRAPER = cloudscraper.create_scraper(browser={"browser": "chrome", "platform": "windows", "mobile": False})
except Exception:
    _SCRAPER = None

TR_TZ = timezone(timedelta(hours=3))

MACKOLIK_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/json,text/plain,*/*",
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
    "Referer": "https://www.mackolik.com/",
    "Origin": "https://www.mackolik.com",
}

_MACK_CACHE = {}


def _mack_get_json(url, timeout=10):
    if url in _MACK_CACHE:
        return _MACK_CACHE[url]
    for istemci in ([requests, _SCRAPER] if _SCRAPER else [requests]):
        try:
            r = istemci.get(url, headers=MACKOLIK_HEADERS, timeout=timeout)
            if r.status_code == 200:
                veri = r.json()
                _MACK_CACHE[url] = veri
                return veri
        except Exception:
            continue
    return {}


def _mack_get_html(url, timeout=10):
    key = f"HTML::{url}"
    if key in _MACK_CACHE:
        return _MACK_CACHE[key]
    for istemci in ([requests, _SCRAPER] if _SCRAPER else [requests]):
        try:
            r = istemci.get(url, headers=MACKOLIK_HEADERS, timeout=timeout)
            if r.status_code == 200 and r.text:
                r.encoding = r.apparent_encoding or "utf-8"
                _MACK_CACHE[key] = r.text
                return r.text
        except Exception:
            continue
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


def mackolik_gunluk_maclar(tarih_dd_mm_yyyy=""):
    """
    Mackolik canli veri servisinden o gune ait mac listesini ve takim ID'lerini ceker.
    """
    if not tarih_dd_mm_yyyy:
        t_str = datetime.now(TR_TZ).strftime("%d/%m/%Y")
    else:
        t_str = str(tarih_dd_mm_yyyy).replace(".", "/")

    veri = _mack_get_json(f"https://vd.mackolik.com/livedata?date={requests.utils.quote(t_str)}", timeout=10)
    return veri.get("m") or []


def _mackolik_takim_sayfasi_coz(team_id, takim_adi=""):
    """
    Sadece Mackolik takim arsiv sayfalarindan:
    - Puan durumu sirasi ve puani
    - Son 5 mac formu ve mac basi gol ortalamalari
    - Gol atilan/yenilen dakika araliklari
    - Formda golcu oyunculari ceker.
    """
    if not team_id:
        return {}

    html = _mack_get_html(f"https://arsiv.mackolik.com/Team/Default.aspx?id={team_id}", timeout=10)
    if not html:
        html = _mack_get_html(f"https://arsiv.mackolik.com/Takim/{team_id}/", timeout=10)
    if not html:
        return {}

    duz_metin = re.sub(r"<[^>]+>", " ", html)
    duz_metin = " ".join(duz_metin.split())
    sonuc = {}

    # 1. Puan Durumu Satiri (Takim ID linki iceren tablo satirindan Sira, O, G, B, M, A, Y, P)
    satir_desen = re.compile(
        rf"<tr[^>]*>.*?Team/Default\.aspx\?id={team_id}['\"][^>]*>.*?</tr>",
        re.I | re.S,
    )
    m_satir = satir_desen.search(html)
    if m_satir:
        hucreler = re.findall(r"<td[^>]*>(.*?)</td>", m_satir.group(0), re.I | re.S)
        temiz_h = [re.sub(r"<[^>]+>", "", h).strip() for h in hucreler]
        sayilar = [x for x in temiz_h if re.fullmatch(r"-?\d+", x)]
        # Tipik Mackolik puan durumu sayilari: [Sira, O, G, B, M, A, Y, AV, P]
        if len(sayilar) >= 8:
            sonuc["sira"] = int(sayilar[0])
            o_mac = max(1, int(sayilar[1]))
            sonuc["atilan_ort"] = round(int(sayilar[5]) / o_mac, 2)
            sonuc["yenilen_ort"] = round(int(sayilar[6]) / o_mac, 2)
            sonuc["puan"] = int(sayilar[-1])

    # 2. Son Maclar ve Form Dizisi (G-B-M)
    mac_satirlari = re.findall(
        r"<tr[^>]*>.*?Match/Default\.aspx\?id=\d+[^>]*>.*?(\d+)\s*-\s*(\d+).*?</tr>",
        html,
        re.I | re.S,
    )
    if mac_satirlari:
        form_harfler = []
        att_list = []
        yed_list = []
        t_norm = _takim_normalize(takim_adi)
        for ms_blok in re.finditer(
            r"<tr[^>]*>(.*?Match/Default\.aspx\?id=\d+.*?)</tr>",
            html,
            re.I | re.S,
        ):
            blok = ms_blok.group(1)
            skor_m = re.search(r"(\d+)\s*-\s*(\d+)", re.sub(r"<[^>]+>", " ", blok))
            if not skor_m:
                continue
            g1, g2 = int(skor_m.group(1)), int(skor_m.group(2))
            takim_linkleri = re.findall(r"Team/Default\.aspx\?id=(\d+)['\"][^>]*>(.*?)</a>", blok, re.I | re.S)
            if len(takim_linkleri) >= 2:
                ev_id_satir = takim_linkleri[0][0]
                dep_id_satir = takim_linkleri[1][0]
                if str(ev_id_satir) == str(team_id):
                    biz_g, rak_g = g1, g2
                elif str(dep_id_satir) == str(team_id):
                    biz_g, rak_g = g2, g1
                else:
                    continue
                att_list.append(biz_g)
                yed_list.append(rak_g)
                if biz_g > rak_g:
                    form_harfler.append("G")
                elif biz_g == rak_g:
                    form_harfler.append("B")
                else:
                    form_harfler.append("M")
            elif t_norm:
                # Fallback isim kontrolu
                temiz_b = _takim_normalize(re.sub(r"<[^>]+>", " ", blok))
                if t_norm in temiz_b:
                    att_list.append(g1)
                    yed_list.append(g2)

        if form_harfler:
            son5 = form_harfler[-5:]
            sonuc["form"] = "-".join(son5)
            sonuc["son5_atilan_ort"] = round(sum(att_list[-5:]) / len(att_list[-5:]), 2)
            sonuc["son5_yenilen_ort"] = round(sum(yed_list[-5:]) / len(yed_list[-5:]), 2)
            if "atilan_ort" not in sonuc:
                sonuc["atilan_ort"] = sonuc["son5_atilan_ort"]
                sonuc["yenilen_ort"] = sonuc["son5_yenilen_ort"]

    # 3. Gol Dakikalari (0-15, 16-30, 31-45, 46-60, 61-75, 76-90)
    dakika_eslesmeler = re.findall(r"(0-15|16-30|31-45|46-60|61-75|76-90)\D{1,35}(\d+)", html)
    if dakika_eslesmeler:
        dolu = [f"{dk}' ({adet} gol)" for dk, adet in dakika_eslesmeler[:6] if int(adet) > 0]
        if dolu:
            sonuc["gol_dakikalari"] = ", ".join(dolu[:4])

    # 4. Takimin En Golcu Oyunculari
    oyuncu_eslesmeler = re.findall(
        r"Player/Default\.aspx\?id=\d+['\"][^>]*>([^<]+)</a>.*?(?:<td[^>]*>\s*(\d+)\s*</td>){1,4}",
        html,
        re.I | re.S,
    )
    if oyuncu_eslesmeler:
        golculer = []
        for ad_o, g_sayi in oyuncu_eslesmeler:
            temiz_ad = " ".join(ad_o.split()).strip()
            if temiz_ad and int(g_sayi) > 0 and len(golculer) < 3:
                golculer.append(f"{temiz_ad} ({g_sayi} gol)")
        if golculer:
            sonuc["golculer"] = golculer

    return sonuc


def mackolik_tam_analiz_paketi(mac_bilgisi, df_gecmis=None):
    """
    SADECE Mackolik verilerini (ve Mackolik'te alt lig detayi yoksa 241k arsiv takim ortalamalarini)
    kullanarak takim karnesini ve Poisson gol beklentilerini uretir.
    """
    ev_ad = mac_bilgisi.get("Ev", "")
    dep_ad = mac_bilgisi.get("Dep", "")
    tarih = mac_bilgisi.get("Tarih", "")

    ev_id = mac_bilgisi.get("mackolik_ev_id")
    dep_id = mac_bilgisi.get("mackolik_dep_id")
    mack_id = mac_bilgisi.get("mackolik_id")

    if not (ev_id and dep_id):
        for m in mackolik_gunluk_maclar(tarih):
            if not isinstance(m, list) or len(m) < 6:
                continue
            if _takim_eslesme_skoru(ev_ad, m[2]) >= 0.5 and _takim_eslesme_skoru(dep_ad, m[4]) >= 0.5:
                mack_id = m[0]
                ev_id = m[1]
                dep_id = m[3]
                break

    ev_det = {}
    dep_det = {}
    if ev_id or dep_id:
        with ThreadPoolExecutor(max_workers=2) as pool:
            fe = pool.submit(_mackolik_takim_sayfasi_coz, ev_id, ev_ad)
            fd = pool.submit(_mackolik_takim_sayfasi_coz, dep_id, dep_ad)
            ev_det = fe.result() or {}
            dep_det = fd.result() or {}

    ev_sira = ev_det.get("sira")
    dep_sira = dep_det.get("sira")
    ev_puan = ev_det.get("puan")
    dep_puan = dep_det.get("puan")
    ev_form = ev_det.get("form")
    dep_form = dep_det.get("form")

    ev_att = ev_det.get("son5_atilan_ort") or ev_det.get("atilan_ort")
    ev_def = ev_det.get("son5_yenilen_ort") or ev_det.get("yenilen_ort")
    dep_att = dep_det.get("son5_atilan_ort") or dep_det.get("atilan_ort")
    dep_def = dep_det.get("son5_yenilen_ort") or dep_det.get("yenilen_ort")

    # Mackolik HTML sayfasinda alt lig gol ortalamasi veya son 5 form cikmadiysa 241k arsivden tamamla
    if df_gecmis is not None and not df_gecmis.empty:
        ev_k = str(ev_ad).lower().strip()[:10]
        dep_k = str(dep_ad).lower().strip()[:10]
        ev_ser = df_gecmis["Ev"].astype(str).str.lower()
        dep_ser = df_gecmis["Dep"].astype(str).str.lower()

        if ev_att is None or ev_def is None or not ev_form:
            em = df_gecmis[ev_ser.str.contains(ev_k, na=False, regex=False)].tail(15)
            if not em.empty:
                ev_att = ev_att or round(float(em["MS_Ev"].mean()), 2)
                ev_def = ev_def or round(float(em["MS_Dep"].mean()), 2)
                if not ev_form:
                    s5 = em.tail(5)
                    ev_form = "-".join(["G" if r["MS_Ev"] > r["MS_Dep"] else ("B" if r["MS_Ev"] == r["MS_Dep"] else "M") for _, r in s5.iterrows()])

        if dep_att is None or dep_def is None or not dep_form:
            dm = df_gecmis[dep_ser.str.contains(dep_k, na=False, regex=False)].tail(15)
            if not dm.empty:
                dep_att = dep_att or round(float(dm["MS_Dep"].mean()), 2)
                dep_def = dep_def or round(float(dm["MS_Ev"].mean()), 2)
                if not dep_form:
                    s5 = dm.tail(5)
                    dep_form = "-".join(["G" if r["MS_Dep"] > r["MS_Ev"] else ("B" if r["MS_Dep"] == r["MS_Ev"] else "M") for _, r in s5.iterrows()])

    ev_att = float(ev_att) if ev_att is not None else 1.35
    ev_def = float(ev_def) if ev_def is not None else 1.15
    dep_att = float(dep_att) if dep_att is not None else 1.15
    dep_def = float(dep_def) if dep_def is not None else 1.30

    lambda_ev = round(max(0.45, min(3.40, ((ev_att + dep_def) / 2.0) * 1.07)), 2)
    lambda_dep = round(max(0.35, min(3.10, ((dep_att + ev_def) / 2.0) * 0.94)), 2)

    return {
        "mackolik_id": mack_id,
        "kaynak": "Maçkolik Canlı Veri & Arşiv",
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
        "ev_gol_dakikalari": ev_det.get("gol_dakikalari"),
        "dep_gol_dakikalari": dep_det.get("gol_dakikalari"),
        "ev_golculer": ev_det.get("golculer") or [],
        "dep_golculer": dep_det.get("golculer") or [],
        "lambda_ev": lambda_ev,
        "lambda_dep": lambda_dep,
        "toplam_gol_beklenti": round(lambda_ev + lambda_dep, 2),
    }


def poisson_olasiliklar(lambda_ev, lambda_dep):
    max_g = 7
    p_ev = [math.exp(-lambda_ev) * (lambda_ev ** k) / math.factorial(k) for k in range(max_g + 1)]
    p_dep = [math.exp(-lambda_dep) * (lambda_dep ** k) / math.factorial(k) for k in range(max_g + 1)]

    p1 = px = p2 = 0.0
    p_u15 = p_u25 = p_a25 = p_a35 = p_gol_2_3 = 0.0
    p_kg_var = p_ev_15u = p_dep_15u = p_ev_05u = p_dep_05u = 0.0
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
            if i >= 1:
                p_ev_05u += prob
            if j >= 1:
                p_dep_05u += prob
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
        "Ev_05U_%": p_ev_05u * 100.0,
        "Dep_05U_%": p_dep_05u * 100.0,
        "Ev_15U_%": p_ev_15u * 100.0,
        "Dep_15U_%": p_dep_15u * 100.0,
        "MS1_15U_%": p_ms1_u15 * 100.0,
        "MS2_15U_%": p_ms2_u15 * 100.0,
        "MS1_KGV_%": p_ms1_kg * 100.0,
        "MS2_KGV_%": p_ms2_kg * 100.0,
        "IY_05U_%": p_iy_u05,
        "Top_Skorlar": [(k, round(v * 100.0, 1)) for k, v in sirali_skorlar],
    }