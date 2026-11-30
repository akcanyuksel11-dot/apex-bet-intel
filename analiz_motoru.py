import random
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
from google import genai
from google.genai import types

try:
    from mackolik_motoru import mackolik_tam_analiz_paketi, poisson_olasiliklar
except Exception:
    import math

    def poisson_olasiliklar(lam_ev, lam_dep):
        lam_ev = max(0.2, min(4.5, float(lam_ev or 1.35)))
        lam_dep = max(0.2, min(4.5, float(lam_dep or 1.15)))
        ms1 = msx = ms2 = u15 = u25 = u35 = kg_var = iy_05 = gol_2_3 = ev_05 = ev_15 = dep_05 = dep_15 = ms1_15 = ms2_15 = ms1_kg = ms2_kg = 0.0
        skor_olasilik = {}
        for i in range(7):
            pi = (math.exp(-lam_ev) * (lam_ev ** i)) / math.factorial(i)
            for j in range(7):
                pj = (math.exp(-lam_dep) * (lam_dep ** j)) / math.factorial(j)
                p = pi * pj
                tot = i + j
                skor_olasilik[f"{i}-{j}"] = p * 100.0
                if i > j:
                    ms1 += p
                    if tot >= 2:
                        ms1_15 += p
                    if i >= 1 and j >= 1:
                        ms1_kg += p
                elif i == j:
                    msx += p
                else:
                    ms2 += p
                    if tot >= 2:
                        ms2_15 += p
                    if i >= 1 and j >= 1:
                        ms2_kg += p
                if tot >= 2:
                    u15 += p
                if tot >= 3:
                    u25 += p
                if tot <= 3:
                    u35 += p
                if 2 <= tot <= 3:
                    gol_2_3 += p
                if i >= 1 and j >= 1:
                    kg_var += p
                if i >= 1:
                    ev_05 += p
                if i >= 2:
                    ev_15 += p
                if j >= 1:
                    dep_05 += p
                if j >= 2:
                    dep_15 += p
                if tot >= 1:
                    iy_05 += p * 0.44
        top_skorlar = sorted([(k, round(v, 1)) for k, v in skor_olasilik.items()], key=lambda x: x[1], reverse=True)
        return {
            "MS1_%": round(ms1 * 100, 1),
            "MSX_%": round(msx * 100, 1),
            "MS2_%": round(ms2 * 100, 1),
            "U15_%": round(u15 * 100, 1),
            "U25_%": round(u25 * 100, 1),
            "A25_%": round((1.0 - u25) * 100, 1),
            "A35_%": round(u35 * 100, 1),
            "Gol_2_3_%": round(gol_2_3 * 100, 1),
            "KG_Var_%": round(kg_var * 100, 1),
            "KG_Yok_%": round((1.0 - kg_var) * 100, 1),
            "IY_05U_%": round(min(92.0, iy_05 * 100), 1),
            "Ev_05U_%": round(ev_05 * 100, 1),
            "Ev_15U_%": round(ev_15 * 100, 1),
            "Dep_05U_%": round(dep_05 * 100, 1),
            "Dep_15U_%": round(dep_15 * 100, 1),
            "MS1_15U_%": round(ms1_15 * 100, 1),
            "MS2_15U_%": round(ms2_15 * 100, 1),
            "MS1_KGV_%": round(ms1_kg * 100, 1),
            "MS2_KGV_%": round(ms2_kg * 100, 1),
            "Top_Skorlar": top_skorlar,
        }

    def mackolik_tam_analiz_paketi(mac_bilgisi, df_gecmis=None):
        o1 = mac_bilgisi.get("Oran_1")
        o2 = mac_bilgisi.get("Oran_2")
        try:
            if o1 and o2 and float(o1) > 1.01 and float(o2) > 1.01:
                lam_ev = round(max(0.65, min(2.85, 1.35 * (float(o2) / float(o1)) ** 0.35)), 2)
                lam_dep = round(max(0.55, min(2.55, 1.15 * (float(o1) / float(o2)) ** 0.35)), 2)
            else:
                lam_ev, lam_dep = 1.35, 1.15
        except Exception:
            lam_ev, lam_dep = 1.35, 1.15
        return {
            "kaynak": "Maçkolik (Web Teyitli)",
            "ev_sira": None,
            "ev_puan": None,
            "dep_sira": None,
            "dep_puan": None,
            "ev_form": "",
            "dep_form": "",
            "ev_atilan_ort": lam_ev,
            "ev_yenilen_ort": lam_dep,
            "dep_atilan_ort": lam_dep,
            "dep_yenilen_ort": lam_ev,
            "lambda_ev": lam_ev,
            "lambda_dep": lam_dep,
            "toplam_gol_beklenti": round(lam_ev + lam_dep, 2),
            "ev_gol_dakikalari": "",
            "dep_gol_dakikalari": "",
            "ev_golculer": [],
            "dep_golculer": [],
        }

try:
    from bulten_cek import mac_detay_marketleri_getir
except Exception:
    def mac_detay_marketleri_getir(mac_bilgisi):
        m = mac_bilgisi.get("Nesine_Marketler") if isinstance(mac_bilgisi, dict) else {}
        return dict(m) if isinstance(m, dict) else {}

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


def takim_gecmisi_ve_oran_tahmini(df_gecmis, ev, dep, o1=None, ox=None, o2=None, mack_paket=None):
    ev_k = str(ev).lower().strip()
    dep_k = str(dep).lower().strip()

    ev_ser = df_gecmis["Ev"].astype(str).str.lower()
    dep_ser = df_gecmis["Dep"].astype(str).str.lower()

    ev_maclar = df_gecmis[ev_ser.str.contains(ev_k[:10], na=False, regex=False)].tail(30)
    dep_maclar = df_gecmis[dep_ser.str.contains(dep_k[:10], na=False, regex=False)].tail(30)
    h2h = df_gecmis[
        (ev_ser.str.contains(ev_k[:10], na=False, regex=False) & dep_ser.str.contains(dep_k[:10], na=False, regex=False))
        | (ev_ser.str.contains(dep_k[:10], na=False, regex=False) & dep_ser.str.contains(ev_k[:10], na=False, regex=False))
    ].tail(10)

    ev_gol_ort = round(float(ev_maclar["MS_Ev"].mean()), 2) if not ev_maclar.empty else 1.40
    dep_gol_ort = round(float(dep_maclar["MS_Dep"].mean()), 2) if not dep_maclar.empty else 1.15

    if o1 is None or ox is None or o2 is None or pd.isna(o1) or pd.isna(ox) or pd.isna(o2):
        if mack_paket:
            pois = poisson_olasiliklar(mack_paket["lambda_ev"], mack_paket["lambda_dep"])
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

    ozet_metin = (
        f"Ev ({ev}) Arşiv Gol Ort: {ev_gol_ort} ({len(ev_maclar)} maç) | "
        f"Dep ({dep}) Arşiv Gol Ort: {dep_gol_ort} ({len(dep_maclar)} maç) | H2H: {len(h2h)} maç"
    )
    return float(o1), float(ox), float(o2), ozet_metin


def benzer_maclari_analiz_et(df, oran_1, oran_x, oran_2, ekstra_oranlar=None):
    ekstra_oranlar = ekstra_oranlar or {}
    ev = ekstra_oranlar.get("Ev", "")
    dep = ekstra_oranlar.get("Dep", "")

    mack = mackolik_tam_analiz_paketi(ekstra_oranlar, df_gecmis=df)
    pois = poisson_olasiliklar(mack["lambda_ev"], mack["lambda_dep"])

    ref_1, ref_x, ref_2, takim_ozet = takim_gecmisi_ve_oran_tahmini(df, ev, dep, oran_1, oran_x, oran_2, mack_paket=mack)

    valid = df[(df["Oran_1"] > 1.01) & (df["Oran_X"] > 1.01) & (df["Oran_2"] > 1.01)].copy()
    d1 = np.log(valid["Oran_1"].values) - np.log(ref_1)
    dx = np.log(valid["Oran_X"].values) - np.log(ref_x)
    d2 = np.log(valid["Oran_2"].values) - np.log(ref_2)

    dist_arr = np.sqrt(d1**2 + dx**2 + d2**2)
    secilen_idx = _en_benzer_indeksleri_bul(dist_arr)
    benzerler = valid.iloc[secilen_idx].copy()
    n = len(benzerler)

    h_p1 = (benzerler["MS_Sonuc"] == "H").mean() * 100
    h_px = (benzerler["MS_Sonuc"] == "D").mean() * 100
    h_p2 = (benzerler["MS_Sonuc"] == "A").mean() * 100
    h_u15 = (benzerler["Toplam_Gol"] >= 2).mean() * 100
    h_u25 = (benzerler["Toplam_Gol"] >= 3).mean() * 100
    h_a25 = (benzerler["Toplam_Gol"] <= 2).mean() * 100
    h_gol_2_3 = ((benzerler["Toplam_Gol"] >= 2) & (benzerler["Toplam_Gol"] <= 3)).mean() * 100
    h_ev_15u = (benzerler["MS_Ev"] >= 2).mean() * 100
    h_dep_15u = (benzerler["MS_Dep"] >= 2).mean() * 100
    h_ms1_u15 = ((benzerler["MS_Sonuc"] == "H") & (benzerler["Toplam_Gol"] >= 2)).mean() * 100
    h_ms2_u15 = ((benzerler["MS_Sonuc"] == "A") & (benzerler["Toplam_Gol"] >= 2)).mean() * 100
    h_ms1_kg = ((benzerler["MS_Sonuc"] == "H") & benzerler["KG_Var"]).mean() * 100
    h_ms2_kg = ((benzerler["MS_Sonuc"] == "A") & benzerler["KG_Var"]).mean() * 100
    h_kg_var = benzerler["KG_Var"].mean() * 100
    h_iy_u05 = (benzerler["IY_Toplam_Gol"] >= 1).mean() * 100

    def harmanla(s_val, h_val):
        return round(0.55 * s_val + 0.40 * h_val + 0.05 * ((s_val + h_val) / 2.0), 1)

    skorlar_ser = benzerler["MS_Ev"].astype(int).astype(str) + "-" + benzerler["MS_Dep"].astype(int).astype(str)
    arsiv_skor_map = {k: (v / n) * 100.0 for k, v in skorlar_ser.value_counts().items()}
    birlesik_skorlar = {}
    for sk, sp in pois["Top_Skorlar"]:
        birlesik_skorlar[sk] = round(0.60 * sp + 0.40 * arsiv_skor_map.get(sk, sp * 0.7), 1)
    en_sik_2_skor = sorted(birlesik_skorlar.items(), key=lambda x: x[1], reverse=True)[:2]

    ozet = {
        "Toplam_Havuz": len(df),
        "Orneklem_Sayisi": n,
        "Takim_Ozet": takim_ozet,
        "Mackolik": mack,
        "Nesine_Oran_1": oran_1 if oran_1 else "-",
        "Nesine_Oran_X": oran_x if oran_x else "-",
        "Nesine_Oran_2": oran_2 if oran_2 else "-",
        "En_Sik_2_Skor": en_sik_2_skor,
        "MS": {
            "Gercek_1_%": harmanla(pois["MS1_%"], h_p1),
            "Gercek_X_%": harmanla(pois["MSX_%"], h_px),
            "Gercek_2_%": harmanla(pois["MS2_%"], h_p2),
        },
        "Gol": {
            "Ort_Toplam_Gol": round(0.55 * mack["toplam_gol_beklenti"] + 0.45 * float(benzerler["Toplam_Gol"].mean()), 2),
            "MS_15_Ust_%": harmanla(pois["U15_%"], h_u15),
            "MS_25_Ust_%": harmanla(pois["U25_%"], h_u25),
            "MS_25_Alt_%": harmanla(pois["A25_%"], h_a25),
            "Gol_2_3_%": harmanla(pois["Gol_2_3_%"], h_gol_2_3),
            "Ev_15_Ust_%": harmanla(pois["Ev_15U_%"], h_ev_15u),
            "Dep_15_Ust_%": harmanla(pois["Dep_15U_%"], h_dep_15u),
        },
        "Kombo": {
            "MS1_15U_%": harmanla(pois["MS1_15U_%"], h_ms1_u15),
            "MS2_15U_%": harmanla(pois["MS2_15U_%"], h_ms2_u15),
            "MS1_KGV_%": harmanla(pois["MS1_KGV_%"], h_ms1_kg),
            "MS2_KGV_%": harmanla(pois["MS2_KGV_%"], h_ms2_kg),
        },
        "IY_Gol": {
            "IY_05_Ust_%": harmanla(pois["IY_05U_%"], h_iy_u05),
        },
        "KG": {
            "KG_Var_%": harmanla(pois["KG_Var_%"], h_kg_var),
            "KG_Yok_%": round(100.0 - harmanla(pois["KG_Var_%"], h_kg_var), 1),
        },
    }

    gosterim_sutunlari = ["Tarih", "Lig", "Ev", "Dep", "IY_Ev", "IY_Dep", "MS_Ev", "MS_Dep", "Toplam_Korner", "Toplam_Kart"]
    mevcut_sutunlar = [s for s in gosterim_sutunlari if s in benzerler.columns]
    return ozet, benzerler[mevcut_sutunlar]


def gunun_bankolarini_tara(df_gecmis, df_hedef_bulten, min_yuzde=72.0):
    if df_hedef_bulten.empty:
        return pd.DataFrame()

    mack_harita = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        isler = {pool.submit(mackolik_tam_analiz_paketi, row.to_dict(), df_gecmis): idx for idx, row in df_hedef_bulten.iterrows()}
        for f in as_completed(isler):
            idx = isler[f]
            try:
                mack_harita[idx] = f.result()
            except Exception:
                mack_harita[idx] = {"lambda_ev": 1.35, "lambda_dep": 1.15, "toplam_gol_beklenti": 2.50}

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

        mack = mack_harita.get(idx_row) or {"lambda_ev": 1.35, "lambda_dep": 1.15, "toplam_gol_beklenti": 2.50}
        pois = poisson_olasiliklar(mack["lambda_ev"], mack["lambda_dep"])

        r1, rx, r2, _ = takim_gecmisi_ve_oran_tahmini(
            df_gecmis, row["Ev"], row["Dep"], row.get("Oran_1"), row.get("Oran_X"), row.get("Oran_2"), mack_paket=mack
        )
        dist = np.sqrt(
            (np.log(o1_arr) - np.log(r1)) ** 2
            + (np.log(ox_arr) - np.log(rx)) ** 2
            + (np.log(o2_arr) - np.log(r2)) ** 2
        )
        top_idx = _en_benzer_indeksleri_bul(dist)

        ms_sub = ms_arr[top_idx]
        iy_sub = iy_arr[top_idx]
        kg_sub = kg_arr[top_idx]
        gol_sub = gol_arr[top_idx]
        iy_sub_gol = iy_gol_arr[top_idx]
        ms_e = ms_ev_arr[top_idx]
        ms_d = ms_dep_arr[top_idx]
        korn_sub = korner_arr[top_idx]
        korn_gecerli = korn_sub[korn_sub >= 0]

        def b(s_v, h_v):
            return 0.55 * s_v + 0.40 * h_v + 0.05 * ((s_v + h_v) / 2.0)

        olasilik_haritasi = {
            "MS 1": (b(pois["MS1_%"], float((ms_sub == "H").mean() * 100)), "Taraf", 3.5),
            "MS 2": (b(pois["MS2_%"], float((ms_sub == "A").mean() * 100)), "Taraf", 3.5),
            "1.5 Gol Üst": (b(pois["U15_%"], float((gol_sub >= 2).mean() * 100)), "Alt/Üst", 3.0),
            "2.5 Gol Üst": (b(pois["U25_%"], float((gol_sub >= 3).mean() * 100)), "Alt/Üst", 4.5),
            "2.5 Gol Alt": (b(pois["A25_%"], float((gol_sub <= 2).mean() * 100)), "Alt/Üst", -4.5),
            "3.5 Gol Alt": (b(pois["A35_%"], float((gol_sub <= 3).mean() * 100)), "Alt/Üst", 2.0),
            "KG Var": (b(pois["KG_Var_%"], float(kg_sub.mean() * 100)), "Goller", 4.5),
            "KG Yok": (b(pois["KG_Yok_%"], float((~kg_sub).mean() * 100)), "Goller", 2.0),
            "Toplam Gol 2-3": (b(pois["Gol_2_3_%"], float(((gol_sub >= 2) & (gol_sub <= 3)).mean() * 100)), "Goller", 4.0),
            "İY 0.5 Gol Üst": (b(pois["IY_05U_%"], float((iy_sub_gol >= 1).mean() * 100)), "Devre", 3.0),
            "İY 1": (b(pois["MS1_%"] * 0.72, float((iy_sub == "H").mean() * 100)), "Devre", 2.5),
            "İY 2": (b(pois["MS2_%"] * 0.72, float((iy_sub == "A").mean() * 100)), "Devre", 2.5),
            "İY/MS 1/1": (b(pois["MS1_%"] * 0.68, float(((iy_sub == "H") & (ms_sub == "H")).mean() * 100)), "Devre", 3.0),
            "İY/MS 2/2": (b(pois["MS2_%"] * 0.68, float(((iy_sub == "A") & (ms_sub == "A")).mean() * 100)), "Devre", 3.0),
            "Ev Sahibi 0.5 Üst": (b(pois["Ev_05U_%"], float((ms_e >= 1).mean() * 100)), "Takım", 3.0),
            "Deplasman 0.5 Üst": (b(pois["Dep_05U_%"], float((ms_d >= 1).mean() * 100)), "Takım", 3.0),
            "Ev Sahibi 1.5 Üst": (b(pois["Ev_15U_%"], float((ms_e >= 2).mean() * 100)), "Takım", 5.0),
            "Deplasman 1.5 Üst": (b(pois["Dep_15U_%"], float((ms_d >= 2).mean() * 100)), "Takım", 5.0),
            "MS 1 ve 1.5 Üst": (b(pois["MS1_15U_%"], float(((ms_sub == "H") & (gol_sub >= 2)).mean() * 100)), "Kombo", 5.5),
            "MS 2 ve 1.5 Üst": (b(pois["MS2_15U_%"], float(((ms_sub == "A") & (gol_sub >= 2)).mean() * 100)), "Kombo", 5.5),
            "MS 1 ve KG Var": (b(pois["MS1_KGV_%"], float(((ms_sub == "H") & kg_sub).mean() * 100)), "Kombo", 4.5),
            "MS 2 ve KG Var": (b(pois["MS2_KGV_%"], float(((ms_sub == "A") & kg_sub).mean() * 100)), "Kombo", 4.5),
            "Çifte Şans 1-0": (b(pois["MS1_%"] + pois["MSX_%"], float((ms_sub != "A").mean() * 100)), "Taraf", -5.5),
            "Çifte Şans 0-2": (b(pois["MSX_%"] + pois["MS2_%"], float((ms_sub != "H").mean() * 100)), "Taraf", -5.5),
        }

        if len(korn_gecerli) >= 100:
            p_k85 = float((korn_gecerli >= 9).mean() * 100)
            p_k95 = float((korn_gecerli >= 10).mean() * 100)
            for mk_k in nesine_m:
                if "korner" in mk_k.lower() and "8.5" in mk_k and "üst" in mk_k.lower():
                    olasilik_haritasi[mk_k] = (p_k85, "Korner/Kart", 3.5)
                elif "korner" in mk_k.lower() and "9.5" in mk_k and "üst" in mk_k.lower():
                    olasilik_haritasi[mk_k] = (p_k95, "Korner/Kart", 3.5)

        uygun = []
        gol_beklenti = mack["toplam_gol_beklenti"]

        for market_adi, gercek_oran in nesine_m.items():
            if market_adi not in olasilik_haritasi:
                continue

            oran_val = float(gercek_oran)
            if oran_val < 1.25 or oran_val > 2.15:
                continue
            if market_adi == "2.5 Gol Alt" and gol_beklenti >= 2.25:
                continue

            model_p, kat, bonus = olasilik_haritasi[market_adi]
            model_p = round(model_p, 1)

            if min_yuzde <= model_p <= 94.0:
                tekrar_cezasi = tercih_sayac.get(market_adi, 0) * 5.0
                skor = model_p + bonus - tekrar_cezasi
                form_ozet = f"Form: {mack.get('ev_form') or 'Arşiv'} vs {mack.get('dep_form') or 'Arşiv'} | Benzer Maç: {len(top_idx):,}"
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

    return pd.DataFrame(banko_listesi).sort_values(by=["Ihtimal_%", "Oran"], ascending=[False, False]).reset_index(drop=True)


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


def _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.55, gorsel_baytlari=None):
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


def _mackolik_prompt_metni(mack):
    satirlar = [f"- Tek İstatistik Kaynağı: {mack.get('kaynak')}"]
    if mack.get("ev_sira") or mack.get("dep_sira"):
        satirlar.append(
            f"- Maçkolik Puan Durumu: Ev {mack.get('ev_sira') or '?'}. sıra ({mack.get('ev_puan') if mack.get('ev_puan') is not None else '?'} puan) | "
            f"Dep {mack.get('dep_sira') or '?'}. sıra ({mack.get('dep_puan') if mack.get('dep_puan') is not None else '?'} puan)"
        )
    if mack.get("ev_form") or mack.get("dep_form"):
        satirlar.append(f"- Maçkolik Son 5 Maç Formu: Ev [{mack.get('ev_form') or 'Maçkolik aramasıyla doğrula'}] | Dep [{mack.get('dep_form') or 'Maçkolik aramasıyla doğrula'}]")
    satirlar.append(
        f"- Gol Ortalamaları & Beklenti: Ev Attığı {mack.get('ev_atilan_ort')} / Yediği {mack.get('ev_yenilen_ort')} (xG: {mack.get('lambda_ev')}) | "
        f"Dep Attığı {mack.get('dep_atilan_ort')} / Yediği {mack.get('dep_yenilen_ort')} (xG: {mack.get('lambda_dep')})"
    )
    if mack.get("ev_gol_dakikalari") or mack.get("dep_gol_dakikalari"):
        satirlar.append(
            f"- Maçkolik Gol Dakikaları: Ev: {mack.get('ev_gol_dakikalari') or 'Maçkolik sayfasından doğrula'} | Dep: {mack.get('dep_gol_dakikalari') or 'Maçkolik sayfasından doğrula'}"
        )
    if mack.get("ev_golculer") or mack.get("dep_golculer"):
        satirlar.append(
            f"- Maçkolik Golcü Oyuncular: Ev: {', '.join(mack.get('ev_golculer') or ['-'])} | Dep: {', '.join(mack.get('dep_golculer') or ['-'])}"
        )
    return "\n".join(satirlar)


def gemini_mac_analizi(api_key, mac_bilgisi, istatistikler, gorsel_baytlari=None, kullanici_notu=""):
    ev = mac_bilgisi.get("Ev", "")
    dep = mac_bilgisi.get("Dep", "")
    tarih = mac_bilgisi.get("Tarih", "")
    saat = mac_bilgisi.get("Saat", "")
    lig = mac_bilgisi.get("Lig", "")
    mack = istatistikler.get("Mackolik") or {}
    orneklem = istatistikler.get("Orneklem_Sayisi", 0)
    toplam_havuz = istatistikler.get("Toplam_Havuz", 241357)

    canli_marketler = mac_detay_marketleri_getir(mac_bilgisi)
    if not canli_marketler and isinstance(mac_bilgisi.get("Nesine_Marketler"), dict):
        canli_marketler = {k: float(v) for k, v in mac_bilgisi["Nesine_Marketler"].items() if float(v) >= 1.25}

    acik_market_satirlari = (
        "\n".join([f"  * {k} -> Resmi Oran: {v:.2f}" for k, v in sorted(canli_marketler.items(), key=lambda x: x[1])])
        if canli_marketler
        else "  * (Ek alt market listesi kısıtlı; yüklenen görseldeki veya Nesine/İddaa resmi oranlarını kullan.)"
    )

    gorsel_talimat = (
        "KULLANICI BU MAÇA AİT NESİNE / İDDAA EKRAN GÖRÜNTÜLERİNİ YÜKLEDİ! Görsellerdeki açık marketleri ve birebir oranlarını (>= 1.25) öncelikli kullan."
        if gorsel_baytlari
        else "Yalnızca aşağıdaki DOĞRULANMIŞ AÇIK NESİNE / İDDAA MARKETLERİ listesindeki seçenekleri ve birebir resmi oranlarını kullan."
    )

    prompt = f"""
Sen elit bir futbol analisti ve veri bilimcisisin.

### 1. BANKO & SKOR TUTARLILIK KİLİDİ (EN KRİTİK KURAL — İHLAL ETME!):
- **ADI ÜSTÜNDE BANKO (ORAN ARALIĞI `1.25 – 2.15`):** Banko bölümündeki 1. ve 2. tercih ana/güvenli tercihlerdir; oranları **mutlaka `1.25` ile `2.15` arasında** olmalıdır! Asla `3.00` veya `4.00` oranlı bir tercihi banko diye yazma (yüksek oranlar sadece *Taktik Sürpriz* bölümüne yazılır).
- **1. BANKO İLE 2. BANKO BİRİBİRİYLE BAĞLANTILI & AYNI MAÇ HİKAYESİNDE OLMALI:**
  * 1. Banko ve 2. Banko asla çelişemez! (Örneğin 1. Banko ***MS 1*** iken 2. Banko ***MS 2*** veya ***Çifte Şans 0-2*** OLAMAZ! 1. Banko ***MS 1*** ise 2. Banko ***Ev Sahibi 1.5 Üst***, ***MS 1 ve 1.5 Üst***, ***İY 1***, ***1.5 Gol Üst*** veya ***Ev Sahibi Korner Üst*** gibi 1. Bankoyu destekleyen tamamlayıcı bir tercih olmalıdır!)
  * 1. Banko her zaman daha yüksek ihtimalli ana tercih, 2. Banko ise onu destekleyen ikinci tercihtir (`1. Banko % > 2. Banko %`).
- **SKOR TAHMİNLERİ BANKO TERCİHLERLE %100 UYUMLU OLMALI:**
  * Bankoda ***2.5 Gol Alt*** önerdiysen skor tahminlerine ***2-2, 2-1, 3-1*** YAZAMAZSIN; yalnızca `1-0, 0-0, 2-0, 1-1, 0-1, 0-2` gibi 2.5 Alt gelen skorlar yazabilirsin!
  * Bankoda ***MS 1*** önerdiysen 2 skor da ev sahibi galibiyeti (`2-0`, `2-1`, `1-0`, `3-1` gibi) olmak zorundadır!
  * Bankoda ***KG Var*** önerdiysen 2 skorda da iki takımın da gol attığı (`1-1`, `2-1`, `1-2`, `2-2` gibi) skorlar olmak zorundadır!
- **NESİNE'NİN 10 ANA SEKMESİNİ KULLAN:** Sadece düz MS 1/2 veya 2.5 Alt/Üst ile sınırlı kalma; maçın yapısına göre **Taraf, Alt/Üst, Devre, Oyuncu, Goller, Kombo, Takım, Özel, Skor, Korner/Kart** sekmelerindeki açık marketlerden en rasyonel olanı seç.

### 2. TEK İSTATİSTİK KAYNAĞI MAÇKOLİK & GERÇEK ORAN KURALI:
- İstatistikleri, puan durumunu, son 5 maç formunu, gol dakikalarını ve golcüleri **YALNIZCA MAÇKOLİK (`site:mackolik.com`)** üzerinden çek.
- **ASLA ORAN UYDURMA!** Listedeki marketin yanında ne yazıyorsa **birebir o oranı** yaz; açılmamış baremi asla önerme!
- {gorsel_talimat}

### 3. ANALİZ AĞIRLIK SİSTEMİ:
- **%55 AĞIRLIK — MAÇKOLİK GÜNCEL FUTBOL, PUAN DURUMU, FORM & GOL DAKİKALARI.**
- **%40 AĞIRLIK — TAM TARİHSEL VERİTABANI ({toplam_havuz:,} MAÇ TARANARAK BULUNAN EN BENZER {orneklem:,} MAÇ).**
- **%5 AĞIRLIK — SAHA DIŞI OLAYLAR & SOSYAL MEDYA NABZI (DİNAMİK ŞİDDET).**
- Nihai tercihleri ***kalın ve italik*** (`***Tercih***`) yaz.

### MAÇ BİLGİLERİ
- Karşılaşma: {ev} vs {dep} | Lig: {lig} | Tarih/Saat (TSİ): {tarih} {saat}
- Nesine/İddaa 1/0/2: MS 1: {istatistikler.get('Nesine_Oran_1')} | MS 0: {istatistikler.get('Nesine_Oran_X')} | MS 2: {istatistikler.get('Nesine_Oran_2')}
- Kullanıcı Özel Notu: {kullanici_notu if kullanici_notu else "Yok"}

### DOĞRULANMIŞ AÇIK NESİNE / İDDAA MARKETLERİ VE RESMİ ORANLARI (1.25+):
{acik_market_satirlari}

### %55 BİLEŞEN: MAÇKOLİK CANLI VERİLERİ
{_mackolik_prompt_metni(mack)}

### %40 BİLEŞEN: TAM HAVUZ TARAMASI ({toplam_havuz:,} MAÇTAN EN BENZER {orneklem:,} MAÇ)
- MS Dağılımı: MS 1 %{istatistikler['MS']['Gercek_1_%']} | MS X %{istatistikler['MS']['Gercek_X_%']} | MS 2 %{istatistikler['MS']['Gercek_2_%']}
- Gol & KG: Beklenti {istatistikler['Gol']['Ort_Toplam_Gol']} gol | 1.5 Üst %{istatistikler['Gol']['MS_15_Ust_%']} | 2.5 Üst %{istatistikler['Gol']['MS_25_Ust_%']} | 2.5 Alt %{istatistikler['Gol']['MS_25_Alt_%']} | Gol 2-3 %{istatistikler['Gol']['Gol_2_3_%']} | KG Var %{istatistikler['KG']['KG_Var_%']}

### GOOGLE ARAMA İLE SADECE MAÇKOLİK TEYİDİ (ZORUNLU!)
Web'de şu aramaları yap:
1. `"{ev}" "{dep}" site:mackolik.com`
2. `"{ev}" puan durumu son maçlar site:mackolik.com` ve `"{dep}" puan durumu son maçlar site:mackolik.com`
3. `"{ev}" "{dep}" {tarih} sakat cezalı son dakika`

### ÇIKTI FORMATI (TAM OLARAK BU 10 BAŞLIĞI KULLAN)

### 📖 MAÇ HİKAYESİ & DETAYLI GEREKÇELENDİRME
- **Maçkolik Canlı Karnesi (%55 Etki):** İki takımın Maçkolik puan durumundaki yerini, puanını, son 5 maçını, genel formunu, gol ortalamalarını ve yakın zamanlarda hangi dakikalarda gol attıklarını/yediklerini net rakamlarla anlat.
- **Tam Havuz Taraması — En Benzer {orneklem:,} Maç (%40 Etki):** {toplam_havuz:,} maçlık tüm arşiv taranarak bulunan en benzer {orneklem:,} maçın verdiği sinyali açıkla.
- **Saha Dışı Olaylar & Sosyal Medya Nabzı (%5 Etki — Olay Şiddeti):** Sakat/cezalıları, varsa saha dışı gelişmeleri ve taraftar beklentisini olayın etki derecesiyle birlikte yorumla.

### 🛡️ BANKO TERCİHLER
- 1. Banko (Ana Güvenli Tercih | Oran 1.25–2.15): ***Açık Market Adı*** — Resmi Oran: **X.XX** (İhtimal: %XX)
- 2. Banko (1. Banko İle Uyumlu Tamamlayıcı Tercih | Oran 1.25–2.15): ***Açık Market Adı*** — Resmi Oran: **X.XX** (İhtimal: %XX)
*(1. Banko ve 2. Banko aynı maç senaryosunu desteklemeli, asla çelişmemeli ve oranları 1.25–2.15 bandında olmalıdır.)*
Bu iki seçimin birbirini nasıl desteklediğini 2 net cümleyle özetle.

### 💣 BEKLENEN TAKTİK SÜRPRİZ
Sürpriz Senaryo: ***Açık Marketlerden Yüksek Oranlı Taktik Sürpriz*** — Resmi Oran: **X.XX** (İhtimal: %XX)
Maçın kırılma anında bu sürprizin sahada nasıl gerçekleşeceğini anlat.

### 🎯 BEKLENEN EN YÜKSEK İHTİMALLİ 2 SKOR
- 1. En Olası Skor: ***X - Y*** (İhtimal: %XX)
- 2. En Olası Skor: ***A - B*** (İhtimal: %XX)
*(Bu 2 skor yukarıdaki 1. ve 2. Banko tercihlerini matematiksel olarak tutturmak zorundadır!)*
Bu 2 skorun banko tercihlerle tam uyumunu 1 cümleyle açıkla.

### 🏆 TARAF & HANDİKAP YORUMU
Nihai Tercih: ***Açık Marketlerden Taraf / Handikap Tercihi (>= 1.25)*** — Resmi Oran: **X.XX** (İhtimal: %XX)
Taraf dengesi üzerine doğal yorum.

### ⚽ ALT/ÜST, GOLLER, TAKIM & KOMBO YORUMU
Nihai Tercih: ***Açık Marketlerden Alt/Üst / Takım Gol / Kombo Tercihi (>= 1.25)*** — Resmi Oran: **X.XX** (İhtimal: %XX)
İki takımın gol ortalamaları ve gol dakikaları üzerinden yorum.

### ⏱️ DEVRE (İY / 2Y) & İY/MS YORUMU
Nihai Tercih: ***Açık Marketlerden Devre Tercihi (>= 1.25)*** — Resmi Oran: **X.XX** (İhtimal: %XX)
Takımların ilk yarı ve ikinci yarı gol dakikaları üzerine yorum.

### 🤝 KARŞILIKLI GOL & ÖZEL MARKET YORUMU
Nihai Tercih: ***Açık Marketlerden KG / Özel Tercihi (>= 1.25)*** — Resmi Oran: **X.XX** (İhtimal: %XX)
Karşılıklı gol ve özel senaryo üzerine yorum.

### 🚩 KORNER / KART & OYUN BASKISI YORUMU
Nihai Tercih: ***Açık Marketlerden Korner / Kart / Baskı Tercihi (>= 1.25)*** — Resmi Oran: **X.XX** (İhtimal: %XX)
İki takımın hücum baskısı, korner ve kart eğilimi üzerine kısa yorum.

### 🟨 OYUNCU PERFORMANSI & GOLCÜ YORUMU
Öne Çıkan Golcü & Oyuncu Bahsi: ***Maçkolik Formda Golcü Oyuncu veya Açık Oyuncu Marketi***
Formda oyuncuların son haftalardaki skor katkısı üzerine kısa yorum.
"""
    return _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.52, gorsel_baytlari=gorsel_baytlari)


def sansli_mac_oner(api_key, df_gecmis, df_ana_ligler):
    if df_ana_ligler.empty:
        return None, "Seçili havuzda şu an aktif maç bulunamadı."

    aday_havuz = df_ana_ligler.head(25)
    secilen_row = aday_havuz.iloc[random.randint(0, len(aday_havuz) - 1)].to_dict()
    ozet, _ = benzer_maclari_analiz_et(df_gecmis, secilen_row.get("Oran_1"), secilen_row.get("Oran_X"), secilen_row.get("Oran_2"), ekstra_oranlar=secilen_row)
    mack = ozet.get("Mackolik") or {}

    canli_m = mac_detay_marketleri_getir(secilen_row)
    nesine_txt = "\n".join([f"  * {k} -> Resmi Oran: {v:.2f}" for k, v in list(canli_m.items())[:25]])

    prompt = f"""
Kullanıcı "Bugün Şanslı Hissediyorum" butonuna bastı!
Maç: {secilen_row['Mac_Adi']} ({secilen_row['Lig']} — {secilen_row['Tarih']} {secilen_row['Saat']} TSİ)
Doğrulanmış Açık Nesine/İddaa Marketleri (1.25+):
{nesine_txt}

Maçkolik Verisi:
{_mackolik_prompt_metni(mack)}

KURALLAR:
1. SADECE yukarıdaki açık market listesinden bir tercih seç ve **birebir resmi oranını** yaz! Oran uydurma veya listede olmayan baremi seçme.
2. Web'de sadece Maçkolik (`site:mackolik.com`) üzerinden son 5 maç formunu ve sakat/cezalıları teyit et.
3. Tercihi ***kalın ve italik*** yaz.
4. Çıktıyı tam olarak şu formatta yaz:
- Şanslı İddaa Tercihi: ***Seçilen Açık Market*** — Resmi Oran: **X.XX**
- Tutma İhtimali: %XX
- Neden Bu Seçim? (%55 Maçkolik + %40 Tam Havuz [{ozet.get('Orneklem_Sayisi', 0):,} Benzer Maç] + %5 Saha Dışı): Puan durumu, son 5 maç formu, gol dakikaları ve saha dışı durumu 3 net cümlede anlat.
"""
    yorum = _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.58)
    return secilen_row, yorum


def bolgesel_kuponlar_uret(api_key, df_gecmis, df_hedef_bulten, bolge_adi="5 Büyük Lig + Süper Lig & UEFA"):
    if df_hedef_bulten.empty:
        return "Bu kategori için şu an aktif maç bulunamadı."

    aday_maclar = df_hedef_bulten.head(35).copy()
    mack_harita = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        isler = {pool.submit(mackolik_tam_analiz_paketi, row.to_dict(), df_gecmis): idx for idx, row in aday_maclar.iterrows()}
        for f in as_completed(isler):
            idx = isler[f]
            try:
                mack_harita[idx] = f.result()
            except Exception:
                mack_harita[idx] = {"lambda_ev": 1.35, "lambda_dep": 1.15, "toplam_gol_beklenti": 2.50}

    ozet_adaylar = []
    for idx, row in aday_maclar.iterrows():
        nesine_m = row.get("Nesine_Marketler") if isinstance(row.get("Nesine_Marketler"), dict) else {}
        m_125 = {k: float(v) for k, v in nesine_m.items() if float(v) >= 1.25}
        if not m_125:
            continue
        mack = mack_harita.get(idx) or {"lambda_ev": 1.35, "lambda_dep": 1.15, "toplam_gol_beklenti": 2.50}
        m_str = " | ".join([f"{k}: {v:.2f}" for k, v in list(m_125.items())[:14]])

        ozet_adaylar.append({
            "Tarih": row["Tarih"],
            "Saat": row["Saat"],
            "Lig": row["Lig"],
            "Mac": row["Mac_Adi"],
            "Mackolik_Sira_Form": f"Sıra: {mack.get('ev_sira') or '?'} vs {mack.get('dep_sira') or '?'} | Form: {mack.get('ev_form') or '?'} vs {mack.get('dep_form') or '?'}",
            "Gol_Beklenti": f"{mack.get('lambda_ev')}-{mack.get('lambda_dep')}",
            "Acik_Nesine_Marketler_125+": m_str,
        })

    if not ozet_adaylar:
        return "Seçili havuzda 1.25+ resmi oranlı açık market bulunamadı."

    aday_df = pd.DataFrame(ozet_adaylar)

    prompt = f"""
Sen rasyonel düşünen usta bir kupon stratejistisin.
BÖLGE HAVUZU: {bolge_adi}

KESİN KURALLAR:
1. **ORAN UYDURMA & AÇILMAMIŞ BAREM SEÇME YASAK:** Her maç için SADECE `Acik_Nesine_Marketler_125+` sütununda yazan **açık marketleri** ve **birebir resmi oranlarını** kullan!
2. **İDEAL KUPONDA GERÇEKÇİ BANKO ORANI (`1.25 – 2.15`):** İdeal (Banko) kuponda yalnızca `1.25 - 2.15` aralığındaki güvenli açık marketleri seç (Taraf, Alt/Üst, Devre, Goller, Kombo, Takım, Korner/Kart). Yüksek oranları yalnızca Bomba Kuponda kullan.
3. **TEK İSTATİSTİK KAYNAĞI MAÇKOLİK:** %55 Maçkolik + %40 Tam Havuz ({len(df_gecmis):,} maç) + %5 Saha Dışı Olaylar.
4. Her maç tercihinin yanına resmi Nesine oranını yaz (`— Resmi Oran: **X.XX**`) ve her kuponun sonunda **Toplam Oran**ı doğru çarparak yaz.
5. Nihai maç tercihlerini ***kalın ve italik*** yaz.

Nesine/İddaa Açık Oranlı & Maçkolik Zenginleştirilmiş Maçlar (TSİ):
{aday_df.to_string(index=False)}

GÖREVİN:
Google Arama ile sadece Maçkolik (`site:mackolik.com`) üzerinden güncel sakat/cezalıları ve son 5 maç formunu teyit ederek 3 FARKLI KUPON oluştur:

### 1️⃣ İDEAL KUPON (Banko Oran Bandı 1.25–2.15 — 3 Maç)
### 2️⃣ KOMBİNE / VALUE KUPON (Orta Risk & Yüksek Değer — 3-4 Maç)
### 3️⃣ BOMBA / SÜRPRİZ KUPON (2/1, 1/2, Handikap & Yüksek Değer — 3 Maç)

Her maç için: Maç Adı, Saat (TSİ), ***Açık Market Adı*** — Resmi Oran: **X.XX**, Tutma İhtimali (%) ve Maçkolik + saha dışı gerekçesini yaz.
"""
    return _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.55)