import random
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
from google import genai
from google.genai import types
from sofascore_motoru import sofascore_tam_analiz_paketi, poisson_olasiliklar
from bulten_cek import mac_detay_marketleri_getir

MAKS_ORNEKLEM = 250


def veritabani_yukle(dosya_yolu="mac_veritabani.parquet"):
    return pd.read_parquet(dosya_yolu)


def takim_gecmisi_ve_oran_tahmini(df_gecmis, ev, dep, o1=None, ox=None, o2=None, sofa_paket=None):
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

    # Yalnizca 241k benzerlik taramasi icin referans oran yoksa Poisson'dan hesapla (ekrana oran olarak basılmaz!)
    if o1 is None or ox is None or o2 is None or pd.isna(o1) or pd.isna(ox) or pd.isna(o2):
        if sofa_paket:
            pois = poisson_olasiliklar(sofa_paket["lambda_ev"], sofa_paket["lambda_dep"])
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
    """
    %55 Mackolik + Sofascore + ESPN Canli Veri + %40 Tarihsel 241.357+ Mac Havuzu + %5 Saha Disi Nabiz
    """
    ekstra_oranlar = ekstra_oranlar or {}
    ev = ekstra_oranlar.get("Ev", "")
    dep = ekstra_oranlar.get("Dep", "")

    sofa = sofascore_tam_analiz_paketi(ekstra_oranlar, df_gecmis=df)
    pois = poisson_olasiliklar(sofa["lambda_ev"], sofa["lambda_dep"])

    ref_1, ref_x, ref_2, takim_ozet = takim_gecmisi_ve_oran_tahmini(df, ev, dep, oran_1, oran_x, oran_2, sofa_paket=sofa)

    valid = df[(df["Oran_1"] > 1.01) & (df["Oran_X"] > 1.01) & (df["Oran_2"] > 1.01)].copy()
    d1 = np.log(valid["Oran_1"].values) - np.log(ref_1)
    dx = np.log(valid["Oran_X"].values) - np.log(ref_x)
    d2 = np.log(valid["Oran_2"].values) - np.log(ref_2)

    valid["Benzerlik_Mesafesi"] = np.sqrt(d1**2 + dx**2 + d2**2)
    benzerler = valid.nsmallest(MAKS_ORNEKLEM, "Benzerlik_Mesafesi").copy()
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
        "Orneklem_Sayisi": n,
        "Takim_Ozet": takim_ozet,
        "Sofascore": sofa,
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
            "Ort_Toplam_Gol": round(0.55 * sofa["toplam_gol_beklenti"] + 0.45 * float(benzerler["Toplam_Gol"].mean()), 2),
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
    return ozet, benzerler[mevcut_sutunlar].head(25)


def gunun_bankolarini_tara(df_gecmis, df_hedef_bulten, min_yuzde=72.0):
    """
    SIFIR UYDURMA ORAN KURALI:
    Yalnizca Nesine / Iddaa bulteninde o mac icin GERCEKTEN ACILMIS ve orani >= 1.25 olan
    marketleri degerlendirir! Acilmamis baremleri (ornegin 2.5 Ust acilmamissa) asla listelemez.
    """
    if df_hedef_bulten.empty:
        return pd.DataFrame()

    sofa_harita = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        isler = {pool.submit(sofascore_tam_analiz_paketi, row.to_dict(), df_gecmis): idx for idx, row in df_hedef_bulten.iterrows()}
        for f in as_completed(isler):
            idx = isler[f]
            try:
                sofa_harita[idx] = f.result()
            except Exception:
                sofa_harita[idx] = {"lambda_ev": 1.35, "lambda_dep": 1.15, "toplam_gol_beklenti": 2.50}

    valid = df_gecmis[(df_gecmis["Oran_1"] > 1.01) & (df_gecmis["Oran_X"] > 1.01) & (df_gecmis["Oran_2"] > 1.01)].copy()
    o1_arr = valid["Oran_1"].values
    ox_arr = valid["Oran_X"].values
    o2_arr = valid["Oran_2"].values
    ms_arr = valid["MS_Sonuc"].values
    kg_arr = valid["KG_Var"].values
    gol_arr = valid["Toplam_Gol"].values
    iy_gol_arr = valid["IY_Toplam_Gol"].values
    ms_ev_arr = valid["MS_Ev"].values
    ms_dep_arr = valid["MS_Dep"].values

    banko_listesi = []
    tercih_sayac = {}

    for idx_row, row in df_hedef_bulten.iterrows():
        nesine_m = row.get("Nesine_Marketler") if isinstance(row.get("Nesine_Marketler"), dict) else {}
        if not nesine_m:
            continue

        sofa = sofa_harita.get(idx_row) or {"lambda_ev": 1.35, "lambda_dep": 1.15, "toplam_gol_beklenti": 2.50}
        pois = poisson_olasiliklar(sofa["lambda_ev"], sofa["lambda_dep"])

        r1, rx, r2, _ = takim_gecmisi_ve_oran_tahmini(
            df_gecmis, row["Ev"], row["Dep"], row.get("Oran_1"), row.get("Oran_X"), row.get("Oran_2"), sofa_paket=sofa
        )
        dist = np.sqrt(
            (np.log(o1_arr) - np.log(r1)) ** 2
            + (np.log(ox_arr) - np.log(rx)) ** 2
            + (np.log(o2_arr) - np.log(r2)) ** 2
        )
        top_idx = np.argpartition(dist, MAKS_ORNEKLEM)[:MAKS_ORNEKLEM]

        ms_sub = ms_arr[top_idx]
        kg_sub = kg_arr[top_idx]
        gol_sub = gol_arr[top_idx]
        iy_sub_gol = iy_gol_arr[top_idx]
        ms_e = ms_ev_arr[top_idx]
        ms_d = ms_dep_arr[top_idx]

        def b(s_v, h_v):
            return 0.55 * s_v + 0.40 * h_v + 0.05 * ((s_v + h_v) / 2.0)

        olasilik_haritasi = {
            "MS 1": (b(pois["MS1_%"], float((ms_sub == "H").mean() * 100)), "Taraf", 2.5),
            "MS 2": (b(pois["MS2_%"], float((ms_sub == "A").mean() * 100)), "Taraf", 2.5),
            "MS 0": (b(pois["MSX_%"], float((ms_sub == "D").mean() * 100)), "Taraf", 0.0),
            "1.5 Gol Üst": (b(pois["U15_%"], float((gol_sub >= 2).mean() * 100)), "Gol Alt/Üst", 3.0),
            "2.5 Gol Üst": (b(pois["U25_%"], float((gol_sub >= 3).mean() * 100)), "Gol Alt/Üst", 4.5),
            "2.5 Gol Alt": (b(pois["A25_%"], float((gol_sub <= 2).mean() * 100)), "Gol Alt/Üst", -5.0),
            "3.5 Gol Alt": (b(pois["A35_%"], float((gol_sub <= 3).mean() * 100)), "Gol Alt/Üst", 2.0),
            "KG Var": (b(pois["KG_Var_%"], float(kg_sub.mean() * 100)), "KG Var/Yok", 4.5),
            "KG Yok": (b(pois["KG_Yok_%"], float((~kg_sub).mean() * 100)), "KG Var/Yok", 2.0),
            "İY 0.5 Gol Üst": (b(pois["IY_05U_%"], float((iy_sub_gol >= 1).mean() * 100)), "İlk Yarı", 2.5),
            "Ev Sahibi 1.5 Üst": (b(pois["Ev_15U_%"], float((ms_e >= 2).mean() * 100)), "Takım Gol", 4.5),
            "Deplasman 1.5 Üst": (b(pois["Dep_15U_%"], float((ms_d >= 2).mean() * 100)), "Takım Gol", 4.5),
            "Toplam Gol 2-3": (b(pois["Gol_2_3_%"], float(((gol_sub >= 2) & (gol_sub <= 3)).mean() * 100)), "Gol Alt/Üst", 3.5),
            "Çifte Şans 1-0": (b(pois["MS1_%"] + pois["MSX_%"], float((ms_sub != "A").mean() * 100)), "Çifte Şans", -6.0),
            "Çifte Şans 0-2": (b(pois["MSX_%"] + pois["MS2_%"], float((ms_sub != "H").mean() * 100)), "Çifte Şans", -6.0),
        }

        uygun = []
        gol_beklenti = sofa["toplam_gol_beklenti"]

        # SADECE nesine_m sozlugunde GERCEKTEN ACILMIS marketleri don!
        for market_adi, gercek_oran in nesine_m.items():
            oran_val = float(gercek_oran)
            if oran_val < 1.25 or oran_val > 3.60:
                continue
            if market_adi == "2.5 Gol Alt" and gol_beklenti >= 2.25:
                continue

            if market_adi in olasilik_haritasi:
                model_p, kat, bonus = olasilik_haritasi[market_adi]
            else:
                # Diger acik ozel/kombo marketler icin piyasa ima olasiligini Sofascore xG ile dengele
                piyasa_p = (1.0 / oran_val) * 100.0
                model_p = min(91.0, piyasa_p * 1.06)
                kat = "Kombo & Özel"
                bonus = 4.0

            model_p = round(model_p, 1)
            if min_yuzde <= model_p <= 94.0:
                tekrar_cezasi = tercih_sayac.get(market_adi, 0) * 6.0
                skor = model_p + bonus - tekrar_cezasi
                form_ozet = f"Form: {sofa.get('ev_form') or 'Arşiv'} vs {sofa.get('dep_form') or 'Arşiv'} | Beklenti: {gol_beklenti} gol"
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
                    "Sofa_Ozet": form_ozet,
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
        top_idx = np.argpartition(dist, MAKS_ORNEKLEM)[:MAKS_ORNEKLEM]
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


def _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.65, gorsel_baytlari=None):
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


def _canli_veri_prompt_metni(sofa):
    satirlar = [f"- Doğrulama Kaynakları: {sofa.get('kaynaklar')}"]
    if sofa.get("ev_sira") or sofa.get("dep_sira"):
        satirlar.append(
            f"- Puan Durumu: Ev {sofa.get('ev_sira') or '?'}. sıra ({sofa.get('ev_puan') if sofa.get('ev_puan') is not None else '?'} puan) | "
            f"Dep {sofa.get('dep_sira') or '?'}. sıra ({sofa.get('dep_puan') if sofa.get('dep_puan') is not None else '?'} puan)"
        )
    if sofa.get("ev_form") or sofa.get("dep_form"):
        satirlar.append(f"- Son 5 Maç Formu: Ev [{sofa.get('ev_form') or 'Web aramasıyla teyit et'}] | Dep [{sofa.get('dep_form') or 'Web aramasıyla teyit et'}]")
    satirlar.append(
        f"- Gol Ortalamaları & Beklenti: Ev Attığı {sofa.get('ev_atilan_ort')} / Yediği {sofa.get('ev_yenilen_ort')} (xG: {sofa.get('lambda_ev')}) | "
        f"Dep Attığı {sofa.get('dep_atilan_ort')} / Yediği {sofa.get('dep_yenilen_ort')} (xG: {sofa.get('lambda_dep')})"
    )
    if sofa.get("ev_gol_dakikalari") or sofa.get("dep_gol_dakikalari"):
        satirlar.append(
            f"- Yakın Zamanlarda Gol Attığı Dakikalar: Ev: {sofa.get('ev_gol_dakikalari') or 'Webden doğrula'} | Dep: {sofa.get('dep_gol_dakikalari') or 'Webden doğrula'}"
        )
    if sofa.get("toplam_korner_beklenti"):
        satirlar.append(f"- Korner Ortalaması: Ev {sofa.get('ev_korner_ort')} | Dep {sofa.get('dep_korner_ort')}")
    return "\n".join(satirlar)


def gemini_mac_analizi(api_key, mac_bilgisi, istatistikler, gorsel_baytlari=None, kullanici_notu=""):
    ev = mac_bilgisi.get("Ev", "")
    dep = mac_bilgisi.get("Dep", "")
    tarih = mac_bilgisi.get("Tarih", "")
    saat = mac_bilgisi.get("Saat", "")
    lig = mac_bilgisi.get("Lig", "")
    sofa = istatistikler.get("Sofascore") or {}

    # Analiz aninda o macin TUM acik Nesine + Iddaa marketlerini canli cek!
    canli_marketler = mac_detay_marketleri_getir(mac_bilgisi)
    if not canli_marketler and isinstance(mac_bilgisi.get("Nesine_Marketler"), dict):
        canli_marketler = {k: float(v) for k, v in mac_bilgisi["Nesine_Marketler"].items() if float(v) >= 1.25}

    acik_market_satirlari = (
        "\n".join([f"  * {k} -> Resmi Oran: {v:.2f}" for k, v in sorted(canli_marketler.items(), key=lambda x: x[1])])
        if canli_marketler
        else "  * (API'de ek alt market listesi kısıtlı; web araması veya yüklenen ekran görüntüsündeki resmi Nesine/İddaa oranlarını kullan.)"
    )

    gorsel_talimat = (
        "KULLANICI BU MAÇA AİT NESİNE / İDDAA EKRAN GÖRÜNTÜLERİNİ YÜKLEDİ! Görsellerdeki açık marketleri ve birebir oranlarını (>= 1.25) öncelikli kullan."
        if gorsel_baytlari
        else "Yalnızca aşağıdaki DOĞRULANMIŞ AÇIK NESİNE / İDDAA MARKETLERİ listesindeki seçenekleri ve birebir resmi oranlarını kullan."
    )

    prompt = f"""
Sen elit bir futbol analisti ve veri bilimcisisin.

### 1. KESİN ORAN VE BAREM DOĞRULUK KURALI (EN ÖNEMLİ KURAL — İHLAL ETME!):
- **ASLA ORAN UYDURMA VEYA YUVARLAMA!** Aşağıdaki `DOĞRULANMIŞ AÇIK NESİNE / İDDAA MARKETLERİ` listesinde bir marketin yanında ne yazıyorsa **birebir o oranı** yazmak zorundasın!
- **AÇILMAMIŞ BAREMİ ASLA ÖNERME!** Eğer aşağıdaki listede `2.5 Gol Üst` veya `2.5 Gol Alt` YOKSA, Nesine/İddaa bu maçta 2.5 baremini AÇMAMIŞTIR! Açılmamış bir markete kesinlikle tahmin verme! Listede hangi barem (`1.5 Gol Üst`, `3.5 Gol Alt`, `MS 1`, `KG Var` vb.) açıksa ve oranı `>= 1.25` ise yalnızca onu seç.
- **1.25 ORAN ALTI KESİN YASAK:** Oranı `1.25` altında (`1.01 - 1.24`) olan hiçbir tercihi önerme!
- {gorsel_talimat}

### 2. ZORUNLU ANALİZ AĞIRLIK SİSTEMİ:
- **%55 AĞIRLIK — GÜNCEL FUTBOL, MAÇKOLİK + SOFASCORE İSTATİSTİKLERİ & FORM:** Puan durumu sırası, son 5 maç sonuçları, atılan/yenilen gol ortalamaları ve yakın zamanlarda gol attıkları/yedikleri dakika aralıkları.
- **%40 AĞIRLIK — TARİHSEL 241.357+ MAÇ & ORAN BENZERLİK HAVUZU.**
- **%5 AĞIRLIK — SAHA DIŞI OLAYLAR & SOSYAL MEDYA NABZI (DİNAMİK ŞİDDET):** Sakatlıklar, cezalılar, savaş/tarafsız saha/seyirci yasağı, kulüp krizi ve taraftar atmosferi.

### 3. KALİTE & TEKRAR YASAĞI:
- **Bankolar Sadece 2 Adet & İhtimal (%) Sıralı:** Banko bölümünde yalnızca **1. Banko** ve **2. Banko** olmak üzere **2 tercih** ver; **tutma ihtimali (`%`) daha yüksek olan her zaman 1. Banko**, daha düşük olan ise **2. Banko** olmalıdır (`1. Banko % > 2. Banko %`).
- **Sürprizde Ezbere `MS 0` Yasak:** Maçın taktik yapısına uygun gerçek bir sürpriz (örn. *İY/MS 2/1*, *1/2*, *Handikaplı MS*, *MS 2 ve KG Var*, *Toplam Gol 4-5* vb.) seç.
- **Skorda Ezbere `1-0 / 1-1` Yasak:** Sofascore/Maçkolik gol beklentisine ve banko tercihlerinle uyumlu gerçekçi 2 skor yaz.
- Nihai tercihleri ***kalın ve italik*** (`***Tercih***`) yaz.

### MAÇ BİLGİLERİ
- Karşılaşma: {ev} vs {dep} | Lig: {lig} | Tarih/Saat (TSİ): {tarih} {saat}
- Nesine 1/0/2: MS 1: {istatistikler.get('Nesine_Oran_1')} | MS 0: {istatistikler.get('Nesine_Oran_X')} | MS 2: {istatistikler.get('Nesine_Oran_2')}
- Kullanıcı Özel Notu: {kullanici_notu if kullanici_notu else "Yok"}

### DOĞRULANMIŞ AÇIK NESİNE / İDDAA MARKETLERİ VE RESMİ ORANLARI (1.25+):
{acik_market_satirlari}

### %55 BİLEŞEN: MAÇKOLİK + SOFASCORE + ESPN CANLI VERİLERİ
{_canli_veri_prompt_metni(sofa)}

### %40 BİLEŞEN: TARİHSEL 241.357+ MAÇ HAVUZU (EN BENZER 250 MAÇ)
- MS Dağılımı: MS 1 %{istatistikler['MS']['Gercek_1_%']} | MS X %{istatistikler['MS']['Gercek_X_%']} | MS 2 %{istatistikler['MS']['Gercek_2_%']}
- Gol & KG: Beklenti {istatistikler['Gol']['Ort_Toplam_Gol']} gol | 1.5 Üst %{istatistikler['Gol']['MS_15_Ust_%']} | 2.5 Üst %{istatistikler['Gol']['MS_25_Ust_%']} | 2.5 Alt %{istatistikler['Gol']['MS_25_Alt_%']} | Gol 2-3 %{istatistikler['Gol']['Gol_2_3_%']} | KG Var %{istatistikler['KG']['KG_Var_%']}

### CANLI GOOGLE ARAMA İLE MAÇKOLİK & SOFASCORE ÇAPRAZ TEYİDİ (ZORUNLU!)
Web'de mutlaka şu aramaları yap ve birbirini teyit et:
1. `"{ev}" "{dep}" site:mackolik.com` ve `"{ev}" "{dep}" site:sofascore.com`
2. `"{ev}" puan durumu son 5 maç gol dakikaları` ve `"{dep}" puan durumu son 5 maç gol dakikaları`
3. `"{ev}" "{dep}" {tarih} sakat cezalı son dakika`
Bulduğun gerçek **puan durumu sıralarını, son 5 maç skorlarını, yakın zamanlarda hangi dakikalarda gol attıklarını/yediklerini, golcü oyuncuları ve saha dışı/sakatlık haberlerini** aşağıda açıkça yaz!

### ÇIKTI FORMATI (TAM OLARAK BU 10 BAŞLIĞI KULLAN — YALNIZCA GERÇEK NESİNE/İDDAA ORANLARINI YAZ)

### 📖 MAÇ HİKAYESİ & DETAYLI GEREKÇELENDİRME
- **Maçkolik & Sofascore Çapraz Teyit Karnesi (%55 Etki):** İki takımın puan durumundaki yerini, puanını, son 5 maçını, genel formunu, gol ortalamalarını ve yakın zamanlarda hangi dakikalarda gol attıklarını/yediklerini net rakamlarla anlat.
- **Tarihsel 241.357+ Maç Havuzu (%40 Etki):** Benzer oranlı geçmiş maçların verdiği sinyali açıkla.
- **Saha Dışı Olaylar & Sosyal Medya Nabzı (%5 Etki — Olay Şiddeti):** Sakat/cezalıları, varsa saha dışı gelişmeleri ve taraftar beklentisini olayın etki derecesiyle birlikte yorumla.

### 🛡️ BANKO TERCİHLER
- 1. Banko (En Yüksek İhtimalli Açık Market): ***Açık Market Adı*** — Resmi Oran: **X.XX** (İhtimal: %XX)
- 2. Banko (İkinci En Yüksek İhtimalli Açık Market): ***Açık Market Adı*** — Resmi Oran: **X.XX** (İhtimal: %XX)
*(1. Banko ihtimali her zaman 2. Banko'dan büyük olmalı ve ikisi de yukarıdaki açık market listesinden birebir oranıyla alınmalıdır.)*
Bu iki seçimin gerekçesini 2 net cümleyle özetle.

### 💣 BEKLENEN TAKTİK SÜRPRİZ
Sürpriz Senaryo: ***Açık Marketlerden Taktik Sürpriz Tercihi*** — Resmi Oran: **X.XX** (İhtimal: %XX)
Maçın kırılma anında bu sürprizin sahada nasıl gerçekleşeceğini anlat.

### 🎯 BEKLENEN EN YÜKSEK İHTİMALLİ 2 SKOR
- 1. En Olası Skor: ***X - Y*** (İhtimal: %XX)
- 2. En Olası Skor: ***A - B*** (İhtimal: %XX)
Bu 2 skorun Maçkolik/Sofascore gol beklentisi ve banko seçimlerle uyumunu 1 cümleyle açıkla.

### 🏆 MS & HANDİKAP / FARK YORUMU
Nihai Tercih: ***Açık Marketlerden Taraf / Handikap Tercihi (>= 1.25)*** — Resmi Oran: **X.XX** (İhtimal: %XX)
Taraf dengesi üzerine doğal yorum.

### ⚽ GOL, TAKIM GOL & KOMBO YORUMU
Nihai Tercih: ***Açık Marketlerden Gol / Takım Gol / MS+Gol Tercihi (>= 1.25)*** — Resmi Oran: **X.XX** (İhtimal: %XX)
İki takımın gol ortalamaları ve gol dakikaları üzerinden yorum.

### ⏱️ YARI SONUCU & YARI BAZLI GOLLER YORUMU
Nihai Tercih: ***Açık Marketlerden İY / Yarı Gol Tercihi (>= 1.25)*** — Resmi Oran: **X.XX** (İhtimal: %XX)
Takımların ilk yarı ve ikinci yarı gol dakikaları üzerine yorum.

### 🤝 KG VAR / YOK & İLK GOL YORUMU
Nihai Tercih: ***Açık Marketlerden KG Tercihi (>= 1.25)*** — Resmi Oran: **X.XX** (İhtimal: %XX)
Karşılıklı gol senaryosu üzerine yorum.

### 🚩 KORNER & OYUN BASKISI YORUMU
Nihai Tercih: ***Açık Marketlerden Baskı / Korner / Taraf Kombosu (>= 1.25)*** — Resmi Oran: **X.XX** (İhtimal: %XX)
İki takımın hücum baskısı ve oyun temposu üzerine kısa yorum.

### 🟨 OYUNCU PERFORMANSI & MAÇ ÖZEL YORUMU
Öne Çıkan Golcü / Asistçi & Özel Senaryo: ***Maçkolik & Sofascore Formda Golcü / Asistçi Oyuncu veya Açık Özel Market***
Formda oyuncuların son haftalardaki skor katkısı üzerine kısa yorum.
"""
    return _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.62, gorsel_baytlari=gorsel_baytlari)


def sansli_mac_oner(api_key, df_gecmis, df_ana_ligler):
    if df_ana_ligler.empty:
        return None, "Seçili havuzda şu an aktif maç bulunamadı."

    aday_havuz = df_ana_ligler.head(25)
    secilen_row = aday_havuz.iloc[random.randint(0, len(aday_havuz) - 1)].to_dict()
    ozet, _ = benzer_maclari_analiz_et(df_gecmis, secilen_row.get("Oran_1"), secilen_row.get("Oran_X"), secilen_row.get("Oran_2"), ekstra_oranlar=secilen_row)
    sofa = ozet.get("Sofascore") or {}

    canli_m = mac_detay_marketleri_getir(secilen_row)
    nesine_txt = "\n".join([f"  * {k} -> Resmi Oran: {v:.2f}" for k, v in list(canli_m.items())[:25]])

    prompt = f"""
Kullanıcı "Bugün Şanslı Hissediyorum" butonuna bastı!
Maç: {secilen_row['Mac_Adi']} ({secilen_row['Lig']} — {secilen_row['Tarih']} {secilen_row['Saat']} TSİ)
Doğrulanmış Açık Nesine/İddaa Marketleri (1.25+):
{nesine_txt}

Maçkolik + Sofascore Verisi:
{_canli_veri_prompt_metni(sofa)}

KURALLAR:
1. SADECE yukarıdaki açık market listesinden bir tercih seç ve **birebir resmi oranını** yaz! Oran uydurma veya listede olmayan baremi seçme.
2. Web'de Maçkolik ve Sofascore'dan son 5 maç formunu ve sakat/cezalıları teyit et.
3. Tercihi ***kalın ve italik*** yaz.
4. Çıktıyı tam olarak şu formatta yaz:
- Şanslı İddaa Tercihi: ***Seçilen Açık Market*** — Resmi Oran: **X.XX**
- Tutma İhtimali: %XX
- Neden Bu Seçim? (%55 Maçkolik/Sofascore + %40 Arşiv + %5 Saha Dışı): Puan durumu, son 5 maç formu, gol dakikaları ve saha dışı durumu 3 net cümlede anlat.
"""
    yorum = _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.65)
    return secilen_row, yorum


def bolgesel_kuponlar_uret(api_key, df_gecmis, df_hedef_bulten, bolge_adi="5 Büyük Lig + Süper Lig & UEFA"):
    if df_hedef_bulten.empty:
        return "Bu kategori için şu an aktif maç bulunamadı."

    aday_maclar = df_hedef_bulten.head(35).copy()
    sofa_harita = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        isler = {pool.submit(sofascore_tam_analiz_paketi, row.to_dict(), df_gecmis): idx for idx, row in aday_maclar.iterrows()}
        for f in as_completed(isler):
            idx = isler[f]
            try:
                sofa_harita[idx] = f.result()
            except Exception:
                sofa_harita[idx] = {"lambda_ev": 1.35, "lambda_dep": 1.15, "toplam_gol_beklenti": 2.50}

    ozet_adaylar = []
    for idx, row in aday_maclar.iterrows():
        nesine_m = row.get("Nesine_Marketler") if isinstance(row.get("Nesine_Marketler"), dict) else {}
        m_125 = {k: float(v) for k, v in nesine_m.items() if float(v) >= 1.25}
        if not m_125:
            continue
        sofa = sofa_harita.get(idx) or {"lambda_ev": 1.35, "lambda_dep": 1.15, "toplam_gol_beklenti": 2.50}
        m_str = " | ".join([f"{k}: {v:.2f}" for k, v in list(m_125.items())[:12]])

        ozet_adaylar.append({
            "Tarih": row["Tarih"],
            "Saat": row["Saat"],
            "Lig": row["Lig"],
            "Mac": row["Mac_Adi"],
            "Form_ve_Sira": f"Sıra: {sofa.get('ev_sira') or '?'} vs {sofa.get('dep_sira') or '?'} | Form: {sofa.get('ev_form') or '?'} vs {sofa.get('dep_form') or '?'}",
            "Gol_Beklenti": f"{sofa.get('lambda_ev')}-{sofa.get('lambda_dep')}",
            "Acik_Nesine_Marketler_125+": m_str,
        })

    if not ozet_adaylar:
        return "Seçili havuzda 1.25+ resmi oranlı açık market bulunamadı."

    aday_df = pd.DataFrame(ozet_adaylar)

    prompt = f"""
Sen rasyonel düşünen usta bir kupon stratejistisin.
BÖLGE HAVUZU: {bolge_adi}

KESİN KURALLAR:
1. **ORAN UYDURMA & AÇILMAMIŞ BAREM SEÇME YASAK:** Her maç için SADECE `Acik_Nesine_Marketler_125+` sütununda yazan **açık marketleri** ve **birebir resmi oranlarını** kullan! Listede olmayan bir marketi veya farklı bir oranı kesinlikle yazma.
2. **AĞIRLIK FORMÜLÜ:** %55 Maçkolik & Sofascore Form/Puan Durumu/Gol Dakikaları + %40 Tarihsel 241.357+ Maç Havuzu + %5 Google Arama Saha Dışı Olaylar & Sosyal Medya Nabzı.
3. Her maç tercihinin yanına resmi Nesine oranını yaz (`— Resmi Oran: **X.XX**`) ve her kuponun sonunda **Toplam Oran**ı doğru çarparak yaz.
4. Nihai maç tercihlerini ***kalın ve italik*** yaz.

Nesine/İddaa Açık Oranlı & Maçkolik/Sofascore Zenginleştirilmiş Maçlar (TSİ):
{aday_df.to_string(index=False)}

GÖREVİN:
Google Arama ile Maçkolik ve Sofascore'dan güncel sakat/cezalıları ve son 5 maç formunu teyit ederek 3 FARKLI KUPON oluştur:

### 1️⃣ İDEAL KUPON (Yüksek Güvenli & Doğrulanmış Açık Marketler — 3 Maç)
### 2️⃣ KOMBİNE / VALUE KUPON (Orta Risk & Yüksek Değer — 3-4 Maç)
### 3️⃣ BOMBA / SÜRPRİZ KUPON (2/1, 1/2, Handikap & Yüksek Değer — 3 Maç)

Her maç için: Maç Adı, Saat (TSİ), ***Açık Market Adı*** — Resmi Oran: **X.XX**, Tutma İhtimali (%) ve Maçkolik/Sofascore + saha dışı gerekçesini yaz.
"""
    return _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.65)