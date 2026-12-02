import random
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
from google import genai
from google.genai import types
from istatistik_motoru import (
    takim_normalize,
    takim_eslesme_skoru,
    espn_lig_ozeti_getir,
    poisson_olasiliklar,
    espn_ve_arsiv_tam_analiz,
)

try:
    from bulten_cek import mac_detay_marketleri_getir
except Exception:
    def mac_detay_marketleri_getir(mac_bilgisi):
        m = mac_bilgisi.get("Nesine_Marketler") if isinstance(mac_bilgisi, dict) else {}
        return dict(m) if isinstance(m, dict) else {}

MIN_ORNEKLEM = 500
BENZERLIK_YARICAP = 0.12
GEMINI_MODELLERI = ["gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]


def veritabani_yukle(dosya_yolu="mac_veritabani.parquet"):
    return pd.read_parquet(dosya_yolu)


def _gemini_icerik_uret(api_key, icerik_parcalari, sicaklik=0.35):
    if not api_key or not str(api_key).strip():
        return "⚠️ Gemini API anahtarı girilmemiş."

    client = genai.Client(api_key=str(api_key).strip())
    denenenler = set()
    son_hata = ""

    def _model_dene(model_adi):
        nonlocal son_hata
        temiz_ad = model_adi.replace("models/", "").strip()
        if not temiz_ad or temiz_ad in denenler:
            return None
        denenenler.add(temiz_ad)

        ayarlar = []
        if "lite" not in temiz_ad:
            try:
                ayarlar.append(
                    types.GenerateContentConfig(
                        thinking_config=types.ThinkingConfig(thinking_level="minimal")
                    )
                )
            except Exception:
                pass
        ayarlar.append(types.GenerateContentConfig())

        for cfg in ayarlar:
            try:
                yanit = client.models.generate_content(
                    model=temiz_ad,
                    contents=icerik_parcalari,
                    config=cfg,
                )
                if yanit and getattr(yanit, "text", None):
                    return yanit.text.strip()
            except Exception as e:
                son_hata = str(e)
                if "404" in son_hata or "NOT_FOUND" in son_hata:
                    break
        return None

    for m_ad in GEMINI_MODELLERI:
        sonuc = _model_dene(m_ad)
        if sonuc:
            return sonuc

    try:
        for m in client.models.list():
            m_name = getattr(m, "name", "") or ""
            actions = getattr(m, "supported_actions", None) or []
            if "generateContent" in actions and "flash" in m_name.lower():
                if not any(x in m_name.lower() for x in ["tts", "image", "live", "audio", "2.0", "2.5"]):
                    sonuc = _model_dene(m_name)
                    if sonuc:
                        return sonuc
    except Exception:
        pass

    return f"Analiz sırasında beklenmeyen bir teknik aksaklık oluştu: {son_hata}"


def _en_benzer_indeksleri_bul(dist_arr):
    yakin_idx = np.where(dist_arr <= BENZERLIK_YARICAP)[0]
    if len(yakin_idx) >= MIN_ORNEKLEM:
        return yakin_idx[np.argsort(dist_arr[yakin_idx])]
    k = min(MIN_ORNEKLEM, len(dist_arr))
    top_idx = np.argpartition(dist_arr, k - 1)[:k]
    return top_idx[np.argsort(dist_arr[top_idx])]


def skor_tercihi_tutar_mi(ev_g, dep_g, tercih_adi):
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
    if t1 == t2:
        return False

    celiskiler = [
        (
            {"MS 1", "İY 1", "İY/MS 1/1", "MS 1 ve 1.5 Üst", "MS 1 ve KG Var"},
            {"MS 2", "MS 0", "Çifte Şans 0-2", "İY 2", "İY/MS 2/2", "MS 2 ve 1.5 Üst", "MS 2 ve KG Var"},
        ),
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


def mantikli_banko_ve_skor_sec(olasilik_haritasi, acik_marketler, top_skorlar, min_ihtimal=58.0):
    adaylar = []
    for m_adi, oran_v in acik_marketler.items():
        if m_adi not in olasilik_haritasi:
            continue
        oran = float(oran_v)
        if oran < 1.25 or oran > 2.15:
            continue
        model_p, kat = olasilik_haritasi[m_adi]
        if model_p < min_ihtimal or model_p > 95.0:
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

    ev_ser = df_gecmis["Ev_Norm"] if "Ev_Norm" in df_gecmis.columns else df_gecmis["Ev"].astype(str).apply(takim_normalize)
    dep_ser = df_gecmis["Dep_Norm"] if "Dep_Norm" in df_gecmis.columns else df_gecmis["Dep"].astype(str).apply(takim_normalize)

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

    ozet_metin = (
        f"Ev ({ev}) İç Saha Ort: {ev_gol_ort} ({len(ev_maclar)} maç) | "
        f"Dep ({dep}) Dış Saha Ort: {dep_gol_ort} ({len(dep_maclar)} maç)"
    )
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


def _acik_marketleri_derle(ekstra_oranlar, ref_1, ref_x, ref_2):
    acik_m = {}
    ham_m = ekstra_oranlar.get("Nesine_Marketler")
    if isinstance(ham_m, dict):
        for k, v in ham_m.items():
            try:
                fv = round(float(v), 2)
                if fv >= 1.25:
                    acik_m[str(k)] = fv
            except Exception:
                continue

    for etiket, val in [
        ("MS 1", ref_1),
        ("MS 0", ref_x),
        ("MS 2", ref_2),
        ("2.5 Gol Üst", ekstra_oranlar.get("Oran_Ust25")),
    ]:
        if etiket not in acik_m and val is not None and not pd.isna(val):
            try:
                fv = round(float(val), 2)
                if fv >= 1.25:
                    acik_m[etiket] = fv
            except Exception:
                pass
    return acik_m


def benzer_maclari_analiz_et(df, oran_1, oran_x, oran_2, ekstra_oranlar=None):
    ekstra_oranlar = ekstra_oranlar or {}
    ev = ekstra_oranlar.get("Ev", "")
    dep = ekstra_oranlar.get("Dep", "")

    analiz_p = espn_ve_arsiv_tam_analiz(ekstra_oranlar, df_gecmis=df)
    pois = poisson_olasiliklar(analiz_p["lambda_ev"], analiz_p["lambda_dep"])

    ref_1, ref_x, ref_2, takim_ozet = takim_gecmisi_ve_oran_tahmini(
        df, ev, dep, oran_1, oran_x, oran_2, analiz_paket=analiz_p
    )

    valid = df[(df["Oran_1"] > 1.01) & (df["Oran_X"] > 1.01) & (df["Oran_2"] > 1.01)].copy()
    d1 = np.log(valid["Oran_1"].values) - np.log(ref_1)
    dx = np.log(valid["Oran_X"].values) - np.log(ref_x)
    d2 = np.log(valid["Oran_2"].values) - np.log(ref_2)

    dist_arr = np.sqrt(d1 ** 2 + dx ** 2 + d2 ** 2)
    secilen_idx = _en_benzer_indeksleri_bul(dist_arr)
    benzerler = valid.iloc[secilen_idx].copy()
    benzer_mesafeler = dist_arr[secilen_idx]
    n = len(benzerler)

    ms_sub = benzerler["MS_Sonuc"].fillna("?").values
    iy_sub = benzerler["IY_Sonuc"].fillna("?").values
    ms_e = benzerler["MS_Ev"].fillna(0).values
    ms_d = benzerler["MS_Dep"].fillna(0).values
    gol_sub = ms_e + ms_d

    if "KG_Var" in benzerler.columns:
        kg_sub = benzerler["KG_Var"].fillna(False).astype(bool).values
    else:
        kg_sub = (ms_e >= 1) & (ms_d >= 1)

    if "IY_Ev" in benzerler.columns and "IY_Dep" in benzerler.columns:
        iy_sub_gol = benzerler["IY_Ev"].fillna(0).values + benzerler["IY_Dep"].fillna(0).values
    else:
        iy_sub_gol = np.where((iy_sub == "H") | (iy_sub == "A"), 1, 0)

    korn_gecerli = np.array([])
    for col in benzerler.columns:
        if "korner" in col.lower():
            korn_gecerli = benzerler[col].dropna().values
            break

    acik_m = _acik_marketleri_derle(ekstra_oranlar, ref_1, ref_x, ref_2)
    olasilik_haritasi = _olasilik_haritasi_uret(
        pois, ms_sub, iy_sub, kg_sub, gol_sub, iy_sub_gol, ms_e, ms_d, korn_gecerli, acik_m
    )

    b1, b2, uyumlu_skorlar = mantikli_banko_ve_skor_sec(
        olasilik_haritasi, acik_m, pois["Top_Skorlar"]
    )

    p_21 = round(float(((iy_sub == "A") & (ms_sub == "H")).mean() * 100), 1)
    p_12 = round(float(((iy_sub == "H") & (ms_sub == "A")).mean() * 100), 1)

    ozet = {
        "Mackolik": analiz_p,
        "Takim_Ozet": takim_ozet,
        "Nesine_Oran_1": ref_1,
        "Nesine_Oran_X": ref_x,
        "Nesine_Oran_2": ref_2,
        "Acik_Marketler": acik_m,
        "Orneklem_Sayisi": n,
        "Toplam_Havuz": len(df),
        "Kilitli_Banko_1": b1,
        "Kilitli_Banko_2": b2,
        "Kilitli_Skorlar": uyumlu_skorlar,
        "Top_Skorlar": pois["Top_Skorlar"][:6],
        "Olasilik_Haritasi": olasilik_haritasi,
        "MS": {
            "Gercek_1_%": olasilik_haritasi["MS 1"][0],
            "Gercek_X_%": round(max(5.0, 100.0 - olasilik_haritasi["MS 1"][0] - olasilik_haritasi["MS 2"][0]), 1),
            "Gercek_2_%": olasilik_haritasi["MS 2"][0],
        },
        "Gol": {
            "Ort_Toplam_Gol": round(0.55 * analiz_p["toplam_gol_beklenti"] + 0.45 * float(gol_sub.mean()), 2),
            "MS_15_Ust_%": olasilik_haritasi["1.5 Gol Üst"][0],
            "MS_25_Ust_%": olasilik_haritasi["2.5 Gol Üst"][0],
            "MS_25_Alt_%": olasilik_haritasi["2.5 Gol Alt"][0],
            "Gol_2_3_%": olasilik_haritasi["Toplam Gol 2-3"][0],
        },
        "IY_Gol": {
            "IY_05_Ust_%": olasilik_haritasi["İY 0.5 Gol Üst"][0],
        },
        "KG": {
            "KG_Var_%": olasilik_haritasi["KG Var"][0],
            "KG_Yok_%": olasilik_haritasi["KG Yok"][0],
        },
        "IY_MS": {
            "2/1_%": p_21,
            "1/2_%": p_12,
        },
    }

    gosterilecek_kolonlar = [
        c for c in ["Tarih", "Lig", "Ev", "Dep", "IY_Ev", "IY_Dep", "MS_Ev", "MS_Dep", "MS_Sonuc", "Oran_1", "Oran_X", "Oran_2"]
        if c in benzerler.columns
    ]
    benzer_tablo = benzerler[gosterilecek_kolonlar].head(120).copy()
    benzer_tablo["Benzerlik_%"] = np.round((1.0 - np.clip(benzer_mesafeler[: len(benzer_tablo)], 0.0, 1.0)) * 100.0, 1)

    return ozet, benzer_tablo


def gunun_bankolarini_tara(df_gecmis, df_bulten, min_yuzde=70.0):
    if df_gecmis is None or df_gecmis.empty or df_bulten is None or df_bulten.empty:
        return pd.DataFrame()

    valid = df_gecmis[(df_gecmis["Oran_1"] > 1.01) & (df_gecmis["Oran_X"] > 1.01) & (df_gecmis["Oran_2"] > 1.01)].copy()
    v_o1 = np.log(valid["Oran_1"].values)
    v_ox = np.log(valid["Oran_X"].values)
    v_o2 = np.log(valid["Oran_2"].values)
    v_ms = valid["MS_Sonuc"].fillna("?").values
    v_iy = valid["IY_Sonuc"].fillna("?").values
    v_mse = valid["MS_Ev"].fillna(0).values
    v_msd = valid["MS_Dep"].fillna(0).values
    v_gol = v_mse + v_msd
    v_kg = valid["KG_Var"].fillna(False).astype(bool).values if "KG_Var" in valid.columns else ((v_mse >= 1) & (v_msd >= 1))
    v_iy_gol = (
        (valid["IY_Ev"].fillna(0).values + valid["IY_Dep"].fillna(0).values)
        if ("IY_Ev" in valid.columns and "IY_Dep" in valid.columns)
        else np.where((v_iy == "H") | (v_iy == "A"), 1, 0)
    )

    hedef_df = df_bulten.head(85).copy()
    detay_harita = {}

    def _detay_cek_gorev(idx_r):
        idx_v, row_d = idx_r
        m_var = row_d.get("Nesine_Marketler")
        if isinstance(m_var, dict) and len(m_var) >= 12:
            return idx_v, m_var
        return idx_v, mac_detay_marketleri_getir(row_d)

    with ThreadPoolExecutor(max_workers=8) as havuz:
        gorevler = [havuz.submit(_detay_cek_gorev, (idx, r.to_dict())) for idx, r in hedef_df.iterrows()]
        for g in as_completed(gorevler):
            try:
                ix, dm = g.result()
                detay_harita[ix] = dm
            except Exception:
                pass

    sonuclar = []
    for idx, r in hedef_df.iterrows():
        r_dict = r.to_dict()
        if idx in detay_harita and detay_harita[idx]:
            r_dict["Nesine_Marketler"] = detay_harita[idx]

        analiz_p = espn_ve_arsiv_tam_analiz(r_dict, df_gecmis=df_gecmis)
        pois = poisson_olasiliklar(analiz_p["lambda_ev"], analiz_p["lambda_dep"])
        ref_1, ref_x, ref_2, _ = takim_gecmisi_ve_oran_tahmini(
            df_gecmis, r_dict.get("Ev", ""), r_dict.get("Dep", ""),
            r_dict.get("Oran_1"), r_dict.get("Oran_X"), r_dict.get("Oran_2"),
            analiz_paket=analiz_p,
        )

        dist_arr = np.sqrt((v_o1 - np.log(ref_1)) ** 2 + (v_ox - np.log(ref_x)) ** 2 + (v_o2 - np.log(ref_2)) ** 2)
        sec_idx = _en_benzer_indeksleri_bul(dist_arr)

        acik_m = _acik_marketleri_derle(r_dict, ref_1, ref_x, ref_2)
        harita = _olasilik_haritasi_uret(
            pois,
            v_ms
