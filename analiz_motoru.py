import random
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
from google import genai
from google.genai import types
from istatistik_motoru import espn_ve_arsiv_tam_analiz, poisson_olasiliklar, takim_normalize
from bulten_cek import mac_detay_marketleri_getir

MIN_ORNEKLEM = 500
BENZERLIK_YARICAP = 0.12


def veritabani_yukle(dosya_yolu="mac_veritabani.parquet"):
    return pd.read_parquet(dosya_yolu)


def _en_benzer_indeksleri_bul(dist_arr):
    yakin_idx = np.where(dist_arr <= BENZERLIK_YARICAP)[0]
    if len(yakin_idx) >= MIN_ORNEKLEM:
        return yakin_idx[np.argsort(dist_arr[yakin_idx])]
    k = min(MIN_ORNEKLEM, len(dist_arr))
    top_idx = np.argpartition(dist_arr, k - 1)[:k]
    return top_idx[np.argsort(dist_arr[top_idx])]


def skor_tercihi_tutar_mi(ev_g, dep_g, tercih_adi):
    """
    Verilen (ev_g - dep_g) skorunun secilen iddaa tercihini kazandirip kazandirmadigini kontrol eder.
    """
    t = str(tercih_adi or "").strip()
    tot = ev_g + dep_g

    if t == "MS 1":
        return ev_g > dep_g
    if t == "MS 0":
        return ev_g == dep_g
    if t == "MS 2":
        return dep_g > ev_g
    if t == "Çifte Şans 1-0":
        return ev_g >= dep_g
    if t == "Çifte Şans 0-2":
        return dep_g >= ev_g
    if t == "Çifte Şans 1-2":
        return ev_g != dep_g
    if t == "1.5 Gol Üst":
        return tot >= 2
    if t == "2.5 Gol Üst":
        return tot >= 3
    if t == "2.5 Gol Alt":
        return tot <= 2
    if t == "3.5 Gol Alt":
        return tot <= 3
    if t == "KG Var":
        return ev_g >= 1 and dep_g >= 1
    if t == "KG Yok":
        return ev_g == 0 or dep_g == 0
    if t == "Toplam Gol 2-3":
        return 2 <= tot <= 3
    if t == "Ev Sahibi 0.5 Üst":
        return ev_g >= 1
    if t == "Deplasman 0.5 Üst":
        return dep_g >= 1
    if t == "Ev Sahibi 1.5 Üst":
        return ev_g >= 2
    if t == "Deplasman 1.5 Üst":
        return dep_g >= 2
    if t == "MS 1 ve 1.5 Üst":
        return ev_g > dep_g and tot >= 2
    if t == "MS 2 ve 1.5 Üst":
        return dep_g > ev_g and tot >= 2
    if t == "MS 1 ve KG Var":
        return ev_g > dep_g and ev_g >= 1 and dep_g >= 1
    if t == "MS 2 ve KG Var":
        return dep_g > ev_g and ev_g >= 1 and dep_g >= 1
    if t in ("İY 1", "İY/MS 1/1"):
        return ev_g > dep_g
    if t in ("İY 2", "İY/MS 2/2"):
        return dep_g > ev_g
    return True


def tercihler_uyumlu_mu(t1, t2):
    """
    Iki banko tercihinin birbirini destekleyip desteklemedigini ve mantiken celismedigini dogrular.
    """
    if t1 == t2:
        return False

    celiskiler = [
        ({"MS 1", "İY 1", "İY/MS 1/1", "MS 1 ve 1.5 Üst", "MS 1 ve KG Var"}, {"MS 2", "MS 0", "Çifte Şans 0-2", "İY 2", "İY/MS 2/2", "MS 2 ve 1.5 Üst", "MS 2 ve KG Var"}),
        ({"2.5 Gol Alt"}, {"2.5 Gol Üst", "MS 1 ve KG Var", "MS 2 ve KG Var"}),
        ({"KG Yok"}, {"KG Var", "MS 1 ve KG Var", "MS 2 ve KG Var"}),
        ({"Çifte Şans 1-0"}, {"MS 2", "MS 2 ve 1.5 Üst", "MS 2 ve KG Var"}),
        ({"Çifte Şans 0-2"}, {"MS 1", "MS 1 ve 1.5 Üst", "MS 1 ve KG Var"}),
    ]
    for grup_a, grup_b in celiskiler:
        if (t1 in grup_a and t2 in grup_b) or (t2 in grup_a and t1 in grup_b):
            return False

    uyumlu_skor_sayisi = 0
    for i in range(6):
        for j in range(6):
            if skor_tercihi_tutar_mi(i, j, t1) and skor_tercihi_tutar_mi(i, j, t2):
                uyumlu_skor_sayisi += 1
    return uyumlu_skor_sayisi >= 2


def mantikli_banko_ve_skor_sec(olasilik_haritasi, acik_marketler, top_skorlar):
    """
    1.25 - 2.15 bandinda pozitif Edge'li (degerli) 1. Banko, ona tam uyumlu 2. Banko
    ve her iki bankoyu da matematiksel olarak tutturan En Olasi 2 Skoru kilitler.
    """
    adaylar = []
    for m_adi, oran_v in acik_marketler.items():
        if m_adi not in olasilik_haritasi:
            continue
        oran = float(oran_v)
        if oran < 1.25 or oran > 2.15:
            continue
        model_p, kat = olasilik_haritasi[m_adi]
        if model_p < 58.0 or model_p > 94.0:
            continue
        edge = round(((model_p / 100.0) * oran - 1.0) * 100.0, 1)
        if edge < -4.0:
            continue
        puan = model_p * 0.72 + max(-4.0, min(25.0, edge)) * 1.15
        adaylar.append({
            "tercih": m_adi,
            "oran": round(oran, 2),
            "ihtimal": round(model_p, 1),
            "edge": edge,
            "kategori": kat,
            "puan": puan,
        })

    adaylar.sort(key=lambda x: x["puan"], reverse=True)

    b1 = adaylar[0] if adaylar else None
    b2 = None
    if b1:
        for aday in adaylar[1:]:
            if tercihler_uyumlu_mu(b1["tercih"], aday["tercih"]):
                b2 = aday
                break

    uyumlu_skorlar = []
    for sk_str, sk_p in top_skorlar:
        try:
            ev_g, dep_g = [int(x) for x in sk_str.split("-")]
        except Exception:
            continue
        tutar_1 = skor_tercihi_tutar_mi(ev_g, dep_g, b1["tercih"]) if b1 else True
        tutar_2 = skor_tercihi_tutar_mi(ev_g, dep_g, b2["tercih"]) if b2 else True
        if tutar_1 and tutar_2:
            uyumlu_skorlar.append((sk_str, sk_p))
        if len(uyumlu_skorlar) == 2:
            break

    if len(uyumlu_skorlar) < 2:
        for i in range(5):
            for j in range(5):
                sk = f"{i}-{j}"
                if any(x[0] == sk for x in uyumlu_skorlar):
                    continue
                tutar_1 = skor_tercihi_tutar_mi(i, j, b1["tercih"]) if b1 else True
                tutar_2 = skor_tercihi_tutar_mi(i, j, b2["tercih"]) if b2 else True
                if tutar_1 and tutar_2:
                    uyumlu_skorlar.append((sk, 6.5))
                if len(uyumlu_skorlar) == 2:
                    break
            if len(uyumlu_skorlar) == 2:
                break

    return b1, b2, uyumlu_skorlar[:2]


def takim_gecmisi_ve_oran_tahmini(df_gecmis, ev, dep, o1=None, ox=None, o2=None, analiz_paket=None):
    ev_norm = takim_normalize(ev)
    dep_norm = takim_normalize(dep)

    ev_ser = df_gecmis["Ev"].astype(str).apply(takim_normalize)
    dep_ser = df_gecmis["Dep"].astype(str).apply(takim_normalize)

    ev_maclar = df_gecmis[ev_ser == ev_norm].tail(30)
    dep_maclar = df_gecmis[dep_ser == dep_norm].tail(30)

    ev_gol_ort = round(float(ev_maclar["MS_Ev"].mean()), 2) if not ev_maclar.empty else 1.40
    dep_gol_ort = round(float(dep_maclar["MS_Dep"].mean()), 2) if not dep_maclar.empty else 1.15

    if o1 is None or ox is None or o2 is None or pd.isna(o1) or pd.isna(ox) or pd.isna(o2):
        if analiz_paket:
            pois = poisson_olasiliklar(analiz_paket["lambda_ev"], analiz_paket["lambda_dep"])
            p1 = np.clip(pois["MS1_%"] / 100.0, 0.14, 0.78)
            px = np.clip(pois["MSX_%"] / 100.0, 0.16, 0.36)
            p2 = np.clip(pois["MS2_%"] / 100.0, 0.12, 0.75)
        else:
            p1, px, p2 = 0.44, 0.27, 0.29
        top = p1 + px + p2
        p1, px, p2 = p1 / top, px / top, p2 / top
        o1 = round(1.0 / (p1 * 1.05), 2)
        ox = round(1.0 / (px * 1.05), 2)
        o2 = round(1.0 / (p2 * 1.05), 2)

    ozet_metin = f"Ev ({ev}) İç Saha Ort: {ev_gol_ort} ({len(ev_maclar)} maç) | Dep ({dep}) Dış Saha Ort: {dep_gol_ort} ({len(dep_maclar)} maç)"
    return float(o1), float(ox), float(o2), ozet_metin


def _olasilik_haritasi_uret(pois, ms_sub, iy_sub, kg_sub, gol_sub, iy_sub_gol, ms_e, ms_d, korn_gecerli, nesine_m):
    def b(s_v, h_v):
        return round(0.55 * s_v + 0.40 * h_v + 0.05 * ((s_v + h_v) / 2.0), 1)

    harita = {
        "MS 1": (b(pois["MS1_%"], float((ms_sub == "H").mean() * 100)), "Taraf"),
        "MS 2": (b(pois["MS2_%"], float((ms_sub == "A").mean() * 100)), "Taraf"),
        "Çifte Şans 1-0": (b(pois["MS1_%"] + pois["MSX_%"], float((ms_sub != "A").mean() * 100)), "Taraf"),
        "Çifte Şans 0-2": (b(pois["MSX_%"] + pois["MS2_%"], float((ms_sub != "H").mean() * 100)), "Taraf"),
        "1.5 Gol Üst": (b(pois["U15_%"], float((gol_sub >= 2).mean() * 100)), "Alt/Üst"),
        "2.5 Gol Üst": (b(pois["U25_%"], float((gol_sub >= 3).mean() * 100)), "Alt/Üst"),
        "2.5 Gol Alt": (b(pois["A25_%"], float((gol_sub <= 2).mean() * 100)), "Alt/Üst"),
        "3.5 Gol Alt": (b(pois["A35_%"], float((gol_sub <= 3).mean() * 100)), "Alt/Üst"),
        "KG Var": (b(pois["KG_Var_%"], float(kg_sub.mean() * 100)), "Goller"),
        "KG Yok": (b(pois["KG_Yok_%"], float((~kg_sub).mean() * 100)), "Goller"),
        "Toplam Gol 2-3": (b(pois["Gol_2_3_%"], float(((gol_sub >= 2) & (gol_sub <= 3)).mean() * 100)), "Goller"),
        "İY 0.5 Gol Üst": (b(pois["IY_05U_%"], float((iy_sub_gol >= 1).mean() * 100)), "Devre"),
        "İY 1": (b(pois["MS1_%"] * 0.72, float((iy_sub == "H").mean() * 100)), "Devre"),
        "İY 2": (b(pois["MS2_%"] * 0.72, float((iy_sub == "A").mean() * 100)), "Devre"),
        "İY/MS 1/1": (b(pois["MS1_%"] * 0.68, float(((iy_sub == "H") & (ms_sub == "H")).mean() * 100)), "Devre"),
        "İY/MS 2/2": (b(pois["MS2_%"] * 0.68, float(((iy_sub == "A") & (ms_sub == "A")).mean() * 100)), "Devre"),
        "Ev Sahibi 0.5 Üst": (b(pois["Ev_05U_%"], float((ms_e >= 1).mean() * 100)), "Takım"),
        "Deplasman 0.5 Üst": (b(pois["Dep_05U_%"], float((ms_d >= 1).mean() * 100)), "Takım"),
        "Ev Sahibi 1.5 Üst": (b(pois["Ev_15U_%"], float((ms_e >= 2).mean() * 100)), "Takım"),
        "Deplasman 1.5 Üst": (b(pois["Dep_15U_%"], float((ms_d >= 2).mean() * 100)), "Takım"),
        "MS 1 ve 1.5 Üst": (b(pois["MS1_15U_%"], float(((ms_sub == "H") & (gol_sub >= 2)).mean() * 100)), "Kombo"),
        "MS 2 ve 1.5 Üst": (b(pois["MS2_15U_%"], float(((ms_sub == "A") & (gol_sub >= 2)).mean() * 100)), "Kombo"),
        "MS 1 ve KG Var": (b(pois["MS1_KGV_%"], float(((ms_sub == "H") & kg_sub).mean() * 100)), "Kombo"),
        "MS 2 ve KG Var": (b(pois["MS2_KGV_%"], float(((ms_sub == "A") & kg_sub).mean() * 100)), "Kombo"),
    }

    if len(korn_gecerli) >= 100 and isinstance(nesine_m, dict):
        p_k85 = round(float((korn_gecerli >= 9).mean() * 100), 1)
        p_k95 = round(float((korn_gecerli >= 10).mean() * 100), 1)
        for mk_k in nesine_m:
            if "korner" in mk_k.lower() and "8.5" in mk_k and "üst" in mk_k.lower():
                harita[mk_k] = (p_k85, "Korner/Kart")
            elif "korner" in mk_k.lower() and "9.5" in mk_k and "üst" in mk_k.lower():
                harita[mk_k] = (p_k95, "Korner/Kart")

    return harita


def benzer_maclari_analiz_et(df, oran_1, oran_x, oran_2, ekstra_oranlar=None):
    ekstra_oranlar = ekstra_oranlar or {}
    ev = ekstra_oranlar.get("Ev", "")
    dep = ekstra_oranlar.get("Dep", "")

    analiz_p = espn_ve_arsiv_tam_analiz(ekstra_oranlar, df_gecmis=df)
    pois = poisson_olasiliklar(analiz_p["lambda_ev"], analiz_p["lambda_dep"])

    ref_1, ref_x, ref_2, takim_ozet = takim_gecmisi_ve_oran_tahmini(df, ev, dep, oran_1, oran_x, oran_2, analiz_paket=analiz_p)

    valid = df[(df["Oran_1"] > 1.01) & (df["Oran_X"] > 1.01) & (df["Oran_2"] > 1.01)].copy()
    d1 = np.log(valid["Oran_1"].values) - np.log(ref_1)
    dx = np.log(valid["Oran_X"].values) - np.log(ref_x)
    d2 = np.log(valid["Oran_2"].values) - np.log(ref_2)

    dist_arr = np.sqrt(d1**2 + dx**2 + d2**2)
    secilen_idx = _en_benzer_indeksleri_bul(dist_arr)
    benzerler = valid.iloc[secilen_idx].copy()
    n = len(benzerler)

    ms_sub = benzerler["MS_Sonuc"].values
    iy_sub = benzerler["IY_Sonuc"].fillna("?").values
    kg_sub = benzerler["KG_Var"].values
    gol_sub = benzerler["Toplam_Gol"].values
    iy_sub_gol = benzerler["IY_Toplam_Gol"].values
    ms_e = benzerler["MS_Ev"].values
    ms_d = benzerler["MS_Dep"].values
    korn_gecerli = benzerler["Toplam_Korner"].dropna().values if "Toplam_Korner" in benzerler.columns else np.array([])

    canli_marketler = mac_detay_marketleri_getir(ekstra_oranlar)
    if not canli_marketler and isinstance(ekstra_oranlar.get("Nesine_Marketler"), dict):
        canli_marketler = {k: float(v) for k, v in ekstra_oranlar["Nesine_Marketler"].items() if float(v) >= 1.25}

    olasilik_h = _olasilik_haritasi_uret(pois, ms_sub, iy_sub, kg_sub, gol_sub, iy_sub_gol, ms_e, ms_d, korn_gecerli, canli_marketler)

    skorlar_ser = benzerler["MS_Ev"].astype(int).astype(str) + "-" + benzerler["MS_Dep"].astype(int).astype(str)
    arsiv_skor_map = {k: (v / n) * 100.0 for k, v in skorlar_ser.value_counts().items()}
    birlesik_skorlar = {}
    for sk, sp in pois["Top_Skorlar"]:
        birlesik_skorlar[sk] = round(0.60 * sp + 0.40 * arsiv_skor_map.get(sk, sp * 0.7), 1)
    top_skor_sirali = sorted(birlesik_skorlar.items(), key=lambda x: x[1], reverse=True)

    b1_kilit, b2_kilit, uyumlu_2_skor = mantikli_banko_ve_skor_sec(olasilik_h, canli_marketler, top_skor_sirali)

    ozet = {
        "Toplam_Havuz": len(df),
        "Orneklem_Sayisi": n,
        "Takim_Ozet": takim_ozet,
        "Mackolik": analiz_p,
        "Acik_Marketler": canli_marketler,
        "Kilitli_Banko_1": b1_kilit,
        "Kilitli_Banko_2": b2_kilit,
        "Kilitli_Skorlar": uyumlu_2_skor,
        "Nesine_Oran_1": oran_1 if oran_1 else "-",
        "Nesine_Oran_X": oran_x if oran_x else "-",
        "Nesine_Oran_2": oran_2 if oran_2 else "-",
        "En_Sik_2_Skor": uyumlu_2_skor if uyumlu_2_skor else top_skor_sirali[:2],
        "MS": {
            "Gercek_1_%": olasilik_h["MS 1"][0],
            "Gercek_X_%": round(0.55 * pois["MSX_%"] + 0.45 * float((ms_sub == "D").mean() * 100), 1),
            "Gercek_2_%": olasilik_h["MS 2"][0],
        },
        "Gol": {
            "Ort_Toplam_Gol": round(0.55 * analiz_p["toplam_gol_beklenti"] + 0.45 * float(gol_sub.mean()), 2),
            "MS_15_Ust_%": olasilik_h["1.5 Gol Üst"][0],
            "MS_25_Ust_%": olasilik_h["2.5 Gol Üst"][0],
            "MS_25_Alt_%": olasilik_h["2.5 Gol Alt"][0],
            "Gol_2_3_%": olasilik_h["Toplam Gol 2-3"][0],
        },
        "IY_Gol": {
            "IY_05_Ust_%": olasilik_h["İY 0.5 Gol Üst"][0],
        },
        "KG": {
            "KG_Var_%": olasilik_h["KG Var"][0],
            "KG_Yok_%": olasilik_h["KG Yok"][0],
        },
    }

    gosterim_sutunlari = ["Tarih", "Lig", "Ev", "Dep", "IY_Ev", "IY_Dep", "MS_Ev", "MS_Dep", "Toplam_Korner", "Toplam_Kart"]
    mevcut_sutunlar = [s for s in gosterim_sutunlari if s in benzerler.columns]
    return ozet, benzerler[mevcut_sutunlar]


def gunun_bankolarini_tara(df_gecmis, df_hedef_bulten, min_yuzde=68.0):
    if df_hedef_bulten.empty:
        return pd.DataFrame()

    analiz_harita = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        isler = {pool.submit(espn_ve_arsiv_tam_analiz, row.to_dict(), df_gecmis): idx for idx, row in df_hedef_bulten.iterrows()}
        for f in as_completed(isler):
            idx = isler[f]
            try:
                analiz_harita[idx] = f.result()
            except Exception:
                analiz_harita[idx] = {"lambda_ev": 1.35, "lambda_dep": 1.15, "toplam_gol_beklenti": 2.50}

    valid = df_gecmis[(df_gecmis["Oran_1"] > 1.01) & (df_gecmis["Oran_X"] > 1.01) & (df_gecmis["Oran_2"] > 1.01)].copy()
    o1_arr = valid["Oran_1"].values
    ox_arr = valid["Oran_X"].values
    o2_arr = valid["Oran_2"].values
    ms_arr = valid["MS_Sonuc"].values
    iy_arr = valid["IY_Sonuc"].fillna("?").values
    kg_arr = valid["KG_Var"].values
    gol_arr = valid["Toplam_Gol"].values
    iy_gol_arr = valid["IY_Toplam_Gol"].values
    ms_ev_arr = valid["MS_Ev"].values
    ms_dep_arr = valid["MS_Dep"].values
    korner_arr = valid["Toplam_Korner"].fillna(-1).values if "Toplam_Korner" in valid.columns else np.full(len(valid), -1)

    banko_listesi = []
    tercih_sayac = {}

    for idx_row, row in df_hedef_bulten.iterrows():
        nesine_m = row.get("Nesine_Marketler") if isinstance(row.get("Nesine_Marketler"), dict) else {}
        if not nesine_m:
            continue

        ap = analiz_harita.get(idx_row) or {"lambda_ev": 1.35, "lambda_dep": 1.15, "toplam_gol_beklenti": 2.50}
        pois = poisson_olasiliklar(ap["lambda_ev"], ap["lambda_dep"])

        r1, rx, r2, _ = takim_gecmisi_ve_oran_tahmini(
            df_gecmis, row["Ev"], row["Dep"], row.get("Oran_1"), row.get("Oran_X"), row.get("Oran_2"), analiz_paket=ap
        )
        dist = np.sqrt(
            (np.log(o1_arr) - np.log(r1)) ** 2
            + (np.log(ox_arr) - np.log(rx)) ** 2
            + (np.log(o2_arr) - np.log(r2)) ** 2
        )
        top_idx = _en_benzer_indeksleri_bul(dist)

        korn_sub = korner_arr[top_idx]
        olasilik_h = _olasilik_haritasi_uret(
            pois,
            ms_arr[top_idx],
            iy_arr[top_idx],
            kg_arr[top_idx],
            gol_arr[top_idx],
            iy_gol_arr[top_idx],
            ms_ev_arr[top_idx],
            ms_dep_arr[top_idx],
            korn_sub[korn_sub >= 0],
            nesine_m,
        )

        uygun = []
        for market_adi, gercek_oran in nesine_m.items():
            if market_adi not in olasilik_h:
                continue
            oran_val = float(gercek_oran)
            if oran_val < 1.25 or oran_val > 2.15:
                continue
            model_p, kat = olasilik_h[market_adi]
            edge = round(((model_p / 100.0) * oran_val - 1.0) * 100.0, 1)

            if min_yuzde <= model_p <= 94.0 and edge >= -3.0:
                tekrar_cezasi = tercih_sayac.get(market_adi, 0) * 4.5
                skor = model_p * 0.72 + max(-3.0, min(25.0, edge)) * 1.15 - tekrar_cezasi
                form_ozet = f"Form: {ap.get('ev_form') or 'Arşiv'} vs {ap.get('dep_form') or 'Arşiv'} | Edge: {edge:+.1f}% | Havuz: {len(top_idx):,}"
                uygun.append({
                    "Row_Index": idx_row,
                    "Saat": row["Saat"],
                    "Tarih": row["Tarih"],
                    "Lig": row["Lig"],
                    "Mac_Adi": row["Mac_Adi"],
                    "Kategori": kat,
                    "Banko_Tercih": market_adi,
                    "Oran": round(oran_val, 2),
                    "Ihtimal_%": model_p,
                    "Edge_%": edge,
                    "Mackolik_Ozet": form_ozet,
                    "_skor": skor,
                })

        if uygun:
            uygun.sort(key=lambda x: x["_skor"], reverse=True)
            secilen = uygun[0]
            tercih_sayac[secilen["Banko_Tercih"]] = tercih_sayac.get(secilen["Banko_Tercih"], 0) + 1
            secilen.pop("_skor", None)
            banko_listesi.append(secilen)

    if not banko_listesi:
        return pd.DataFrame()

    return pd.DataFrame(banko_listesi).sort_values(by=["Edge_%", "Ihtimal_%"], ascending=[False, False]).reset_index(drop=True)


def gunun_geri_donus_radari(df_gecmis, df_gunluk):
    if df_gunluk.empty:
        return pd.DataFrame()

    valid = df_gecmis[(df_gecmis["Oran_1"] > 1.01) & (df_gecmis["Oran_X"] > 1.01) & (df_gecmis["Oran_2"] > 1.01)].copy()
    o1_arr = valid["Oran_1"].values
    ox_arr = valid["Oran_X"].values
    o2_arr = valid["Oran_2"].values
    ms_arr = valid["MS_Sonuc"].values
    iy_arr = valid["IY_Sonuc"].fillna("?").values

    liste = []
    for idx_row, row in df_gunluk.head(35).iterrows():
        r1, rx, r2, _ = takim_gecmisi_ve_oran_tahmini(
            df_gecmis, row["Ev"], row["Dep"], row.get("Oran_1"), row.get("Oran_X"), row.get("Oran_2")
        )
        dist = np.sqrt(
            (np.log(o1_arr) - np.log(r1)) ** 2
            + (np.log(ox_arr) - np.log(rx)) ** 2
            + (np.log(o2_arr) - np.log(r2)) ** 2
        )
        top_idx = _en_benzer_indeksleri_bul(dist)
        ms_sub = ms_arr[top_idx]
        iy_sub = iy_arr[top_idx]

        p_2_1 = round(float(((iy_sub == "A") & (ms_sub == "H")).mean() * 100), 1)
        p_1_2 = round(float(((iy_sub == "H") & (ms_sub == "A")).mean() * 100), 1)

        if p_2_1 >= p_1_2:
            tercih, en_yuksek = "İY/MS 2/1", p_2_1
        else:
            tercih, en_yuksek = "İY/MS 1/2", p_1_2

        liste.append({
            "Row_Index": idx_row,
            "Saat": row["Saat"],
            "Lig": row["Lig"],
            "Mac_Adi": row["Mac_Adi"],
            "Tercih": tercih,
            "Ihtimal_%": en_yuksek,
            "2/1_%": p_2_1,
            "1/2_%": p_1_2,
        })

    return pd.DataFrame(liste).sort_values("Ihtimal_%", ascending=False).head(10).reset_index(drop=True)


def aktif_modelleri_bul(client):
    oncelikli = ["gemini-3.0-flash", "gemini-3-flash", "gemini-3-flash-preview", "gemini-3.1-pro-preview"]
    try:
        for m in client.models.list():
            ad = getattr(m, "name", "").replace("models/", "")
            if "gemini" in ad and "flash" in ad and ad not in oncelikli:
                oncelikli.append(ad)
    except Exception:
        pass
    return oncelikli


def _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.50, gorsel_baytlari=None):
    client = genai.Client(api_key=api_key.strip())
    aday_modeller = aktif_modelleri_bul(client)
    son_hata = ""

    icerik = [prompt]
    if gorsel_baytlari:
        for mime_t, b_data in gorsel_baytlari:
            icerik.append(types.Part.from_bytes(data=b_data, mime_type=mime_t))

    for model_adi in aday_modeller:
        if web_arama:
            try:
                response = client.models.generate_content(
                    model=model_adi,
                    contents=icerik,
                    config=types.GenerateContentConfig(
                        tools=[types.Tool(google_search=types.GoogleSearch())],
                        temperature=sicaklik,
                    ),
                )
                return response.text
            except Exception as e1:
                son_hata = str(e1)

        try:
            response = client.models.generate_content(
                model=model_adi,
                contents=icerik,
                config=types.GenerateContentConfig(temperature=sicaklik),
            )
            return response.text
        except Exception as e2:
            son_hata = str(e2)
            continue

    return f"HATA: Gemini API yanıt vermedi.\nDetay: {son_hata}"


def gemini_mac_analizi(api_key, mac_bilgisi, istatistikler, gorsel_baytlari=None, kullanici_notu=""):
    ev = mac_bilgisi.get("Ev", "")
    dep = mac_bilgisi.get("Dep", "")
    tarih = mac_bilgisi.get("Tarih", "")
    saat = mac_bilgisi.get("Saat", "")
    lig = mac_bilgisi.get("Lig", "")
    ap = istatistikler.get("Mackolik") or {}
    orneklem = istatistikler.get("Orneklem_Sayisi", 0)
    toplam_havuz = istatistikler.get("Toplam_Havuz", 241357)
    canli_marketler = istatistikler.get("Acik_Marketler") or {}

    b1 = istatistikler.get("Kilitli_Banko_1")
    b2 = istatistikler.get("Kilitli_Banko_2")
    kilit_skorlar = istatistikler.get("Kilitli_Skorlar") or []

    kilit_metni = ""
    if b1 and b2 and len(kilit_skorlar) >= 2:
        kilit_metni = f"""
### PYTHON TARAFINDAN MATEMATİKSEL OLARAK KİLİTLENEN BANKO & SKORLAR (BUNLARI BİREBİR KULLAN, DEĞİŞTİRME!):
- Kilitli 1. Banko: ***{b1['tercih']}*** — Resmi Oran: **{b1['oran']:.2f}** (İhtimal: %{b1['ihtimal']} | Edge: {b1['edge']:+.1f}%)
- Kilitli 2. Banko: ***{b2['tercih']}*** — Resmi Oran: **{b2['oran']:.2f}** (İhtimal: %{b2['ihtimal']} | Edge: {b2['edge']:+.1f}%)
- Kilitli Uyumlu 2 Skor: ***{kilit_skorlar[0][0]}*** (%{kilit_skorlar[0][1]}) ve ***{kilit_skorlar[1][0]}*** (%{kilit_skorlar[1][1]})
"""

    acik_market_satirlari = (
        "\n".join([f"  * {k} -> Resmi Oran: {v:.2f}" for k, v in sorted(canli_marketler.items(), key=lambda x: x[1])])
        if canli_marketler
        else "  * (Yüklenen görseldeki veya İddaa/Nesine resmi oranlarını kullan.)"
    )

    prompt = f"""
Sen elit bir futbol analisti ve veri bilimcisisin.

### KESİN KURALLAR:
1. **ORAN UYDURMA YASAK:** Yalnızca aşağıdaki açık İddaa/Nesine marketlerini (veya kullanıcının yüklediği görseldeki marketleri) birebir resmi oranlarıyla kullan.
2. **BANKO & SKOR TUTARLILIĞI:** Banko tercihleri `1.25 - 2.15` bandındadır; 1. ve 2. Banko birbirini destekler; 2 skor tahmini bu iki bankoyu matematiksel olarak tutturur.
{kilit_metni}
3. **ANALİZ AĞIRLIK SİSTEMİ:** %55 ESPN Canlı + İç/Dış Saha Ayrımı + Yorgunluk | %40 Tam Havuz ({toplam_havuz:,} maçtan en benzer {orneklem:,} maç) | %5 Saha Dışı & Sosyal Medya Nabzı.
4. Nihai tercihleri ***kalın ve italik*** yaz.

### MAÇ BİLGİLERİ & VERİLER
- Maç: {ev} vs {dep} | Lig: {lig} | Tarih/Saat (TSİ): {tarih} {saat}
- İddaa 1/0/2: MS 1: {istatistikler.get('Nesine_Oran_1')} | MS 0: {istatistikler.get('Nesine_Oran_X')} | MS 2: {istatistikler.get('Nesine_Oran_2')}
- ESPN & İç/Dış Saha Karnesi: Ev Sıra {ap.get('ev_sira') or '-'} ({ap.get('ev_puan') or '-'}p, Form: {ap.get('ev_form') or '-'}, İç Saha Ort: {ap.get('ev_atilan_ort')} attı / {ap.get('ev_yenilen_ort')} yedi, xG: {ap.get('lambda_ev')}) | Dep Sıra {ap.get('dep_sira') or '-'} ({ap.get('dep_puan') or '-'}p, Form: {ap.get('dep_form') or '-'}, Dış Saha Ort: {ap.get('dep_atilan_ort')} attı / {ap.get('dep_yenilen_ort')} yedi, xG: {ap.get('lambda_dep')})
- Fikstür Yorgunluğu: {ap.get('yorgunluk_notu')}
- Tam Havuz ({toplam_havuz:,} -> {orneklem:,} benzer maç): MS1 %{istatistikler['MS']['Gercek_1_%']} | MSX %{istatistikler['MS']['Gercek_X_%']} | MS2 %{istatistikler['MS']['Gercek_2_%']} | 1.5Ü %{istatistikler['Gol']['MS_15_Ust_%']} | 2.5Ü %{istatistikler['Gol']['MS_25_Ust_%']} | 2.5A %{istatistikler['Gol']['MS_25_Alt_%']} | KG Var %{istatistikler['KG']['KG_Var_%']}
- Kullanıcı Özel Notu: {kullanici_notu if kullanici_notu else "Yok"}

### DOĞRULANMIŞ AÇIK İDDAA / NESİNE MARKETLERİ (1.25+):
{acik_market_satirlari}

Google Arama ile son dakika sakat/cezalıları ve maç kadro haberlerini doğrula (`"{ev}" "{dep}" {tarih} sakat cezalı kadro`).

### ÇIKTI FORMATI (TAM OLARAK BU 10 BAŞLIĞI KULLAN)

### 📖 MAÇ HİKAYESİ & DETAYLI GEREKÇELENDİRME
- **ESPN & İç/Dış Saha Karnesi (%55 Etki):** İki takımın puan durumu, formu, iç/dış saha gol performansı ve fikstür yorgunluğu etkisini anlat.
- **Tam Havuz Taraması — En Benzer {orneklem:,} Maç (%40 Etki):** {toplam_havuz:,} maçlık arşivden eşleşen {orneklem:,} maçın istatistiksel eğilimini açıkla.
- **Saha Dışı Olaylar & Kadro Nabzı (%5 Etki — Olay Şiddeti):** Güncel sakat/cezalıları ve maç atmosferini etki şiddetiyle yorumla.

### 🛡️ BANKO TERCİHLER
- 1. Banko (Ana Güvenli Tercih | 1.25–2.15): ***Tercih*** — Resmi Oran: **X.XX** (İhtimal: %XX)
- 2. Banko (Uyumlu Tamamlayıcı Tercih | 1.25–2.15): ***Tercih*** — Resmi Oran: **X.XX** (İhtimal: %XX)
Bu iki tercihin birbirini nasıl desteklediğini ve değer (Edge) avantajını 2 net cümleyle açıkla.

### 💣 BEKLENEN TAKTİK SÜRPRİZ
Sürpriz Senaryo: ***Açık Marketlerden Yüksek Oranlı Taktik Sürpriz*** — Resmi Oran: **X.XX** (İhtimal: %XX)
Maçın kırılma anında bu sürprizin nasıl gerçekleşeceğini anlat.

### 🎯 BEKLENEN EN YÜKSEK İHTİMALLİ 2 SKOR
- 1. En Olası Skor: ***X - Y*** (İhtimal: %XX)
- 2. En Olası Skor: ***A - B*** (İhtimal: %XX)
Bu 2 skorun yukarıdaki banko tercihlerle tam matematiksel uyumunu 1 cümleyle açıkla.

### 🏆 TARAF & HANDİKAP YORUMU
Nihai Tercih: ***Açık Marketlerden Taraf / Handikap Tercihi (>= 1.25)*** — Resmi Oran: **X.XX** (İhtimal: %XX)

### ⚽ ALT/ÜST, GOLLER, TAKIM & KOMBO YORUMU
Nihai Tercih: ***Açık Marketlerden Alt/Üst / Takım Gol / Kombo Tercihi (>= 1.25)*** — Resmi Oran: **X.XX** (İhtimal: %XX)

### ⏱️ DEVRE (İY / 2Y) & İY/MS YORUMU
Nihai Tercih: ***Açık Marketlerden Devre Tercihi (>= 1.25)*** — Resmi Oran: **X.XX** (İhtimal: %XX)

### 🤝 KARŞILIKLI GOL & ÖZEL MARKET YORUMU
Nihai Tercih: ***Açık Marketlerden KG / Özel Tercihi (>= 1.25)*** — Resmi Oran: **X.XX** (İhtimal: %XX)

### 🚩 KORNER / KART & OYUN BASKISI YORUMU
Nihai Tercih: ***Açık Marketlerden Korner / Kart Tercihi (>= 1.25)*** — Resmi Oran: **X.XX** (İhtimal: %XX)

### 🟨 OYUNCU PERFORMANSI & GOLCÜ YORUMU
Öne Çıkan Golcü & Oyuncu Bahsi: ***Formda Golcü Oyuncu veya Açık Oyuncu Marketi***
"""
    return _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.48, gorsel_baytlari=gorsel_baytlari)


def sansli_mac_oner(api_key, df_gecmis, df_ana_ligler):
    if df_ana_ligler.empty:
        return None, "Seçili havuzda şu an aktif maç bulunamadı."

    aday_havuz = df_ana_ligler.head(25)
    secilen_row = aday_havuz.iloc[random.randint(0, len(aday_havuz) - 1)].to_dict()
    ozet, _ = benzer_maclari_analiz_et(df_gecmis, secilen_row.get("Oran_1"), secilen_row.get("Oran_X"), secilen_row.get("Oran_2"), ekstra_oranlar=secilen_row)
    canli_m = ozet.get("Acik_Marketler") or {}
    nesine_txt = "\n".join([f"  * {k} -> Resmi Oran: {v:.2f}" for k, v in list(canli_m.items())[:25]])

    prompt = f"""
Maç: {secilen_row['Mac_Adi']} ({secilen_row['Lig']} — {secilen_row['Tarih']} {secilen_row['Saat']} TSİ)
Açık İddaa Marketleri (1.25+):
{nesine_txt}

SADECE yukarıdaki listeden bir tercih seç, birebir resmi oranını yaz ve nedenini 3 net cümleyle açıkla:
- Şanslı İddaa Tercihi: ***Seçilen Açık Market*** — Resmi Oran: **X.XX**
- Tutma İhtimali: %XX
- Neden Bu Seçim?: Gerekçe
"""
    yorum = _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.52)
    return secilen_row, yorum


def bolgesel_kuponlar_uret(api_key, df_gecmis, df_hedef_bulten, bolge_adi="5 Büyük Lig + Süper Lig & UEFA"):
    if df_hedef_bulten.empty:
        return "Bu kategori için şu an aktif maç bulunamadı."

    aday_maclar = df_hedef_bulten.head(35).copy()
    ozet_adaylar = []
    for _, row in aday_maclar.iterrows():
        nesine_m = row.get("Nesine_Marketler") if isinstance(row.get("Nesine_Marketler"), dict) else {}
        m_125 = {k: float(v) for k, v in nesine_m.items() if float(v) >= 1.25}
        if not m_125:
            continue
        m_str = " | ".join([f"{k}: {v:.2f}" for k, v in list(m_125.items())[:14]])
        ozet_adaylar.append({
            "Tarih": row["Tarih"],
            "Saat": row["Saat"],
            "Lig": row["Lig"],
            "Mac": row["Mac_Adi"],
            "Acik_Iddaa_Marketleri_125+": m_str,
        })

    if not ozet_adaylar:
        return "Seçili havuzda 1.25+ resmi oranlı açık market bulunamadı."

    aday_df = pd.DataFrame(ozet_adaylar)
    prompt = f"""
BÖLGE HAVUZU: {bolge_adi}
KESİN KURALLAR:
1. Her maç için SADECE `Acik_Iddaa_Marketleri_125+` sütunundaki açık marketleri ve birebir resmi oranlarını kullan.
2. İdeal Kuponda yalnızca `1.25 - 2.15` aralığındaki banko tercihleri kullan.
3. Her maç tercihini ***kalın ve italik*** yaz (`***Tercih*** — Resmi Oran: **X.XX**`) ve her kuponun sonunda Toplam Oranı doğru çarparak yaz.

Maçlar (TSİ):
{aday_df.to_string(index=False)}

### 1️⃣ İDEAL KUPON (1.25–2.15 Banko Bandı — 3 Maç)
### 2️⃣ KOMBİNE / VALUE KUPON (Orta Risk & Yüksek Edge — 3-4 Maç)
### 3️⃣ BOMBA / SÜRPRİZ KUPON (2/1, 1/2, Handikap & Yüksek Değer — 3 Maç)
"""
    return _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.52)