import random
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
from google import genai
from google.genai import types
from sofascore_motoru import sofascore_tam_analiz_paketi, poisson_olasiliklar

MAKS_ORNEKLEM = 250

IDDAA_TAM_KATALOG = """
### NESİNE / İDDAA.COM RESMİ MARKET KATALOĞU (SADECE BU GERÇEK MARKET İSİMLERİYLE TAHMİN ÜRET):
1. **TARAF & HANDİKAP:**
   - Maç Sonucu: MS 1 | MS 0 | MS 2
   - Çifte Şans: Çifte Şans 1-0 | Çifte Şans 1-2 | Çifte Şans 0-2
   - Handikaplı Maç Sonucu (0:1, 1:0, 2:0): Handikaplı MS 1 | Handikaplı MS 0 | Handikaplı MS 2
   - Hangi Takım Kaç Farkla Kazanır?: Ev 1 Farkla | Ev 2 Farkla | Ev 3+ Farkla | Dep 1 Farkla | Dep 2 Farkla | Dep 3+ Farkla

2. **MAÇ SONUCU & GOL / KG KOMBOLARI:**
   - Maç Sonucu ve Alt/Üst (1.5 / 2.5 / 3.5 / 4.5): MS 1 ve 1.5 Üst | MS 2 ve 1.5 Üst | MS 1 ve 2.5 Üst | MS 2 ve 2.5 Üst | MS 1 ve 2.5 Alt | MS 2 ve 2.5 Alt | MS 0 ve 2.5 Alt | MS 1 ve 3.5 Alt | MS 2 ve 3.5 Alt | MS 1 ve 4.5 Alt | MS 2 ve 4.5 Alt
   - Maç Sonucu ve Karşılıklı Gol: MS 1 ve KG Var | MS 1 ve KG Yok | MS 2 ve KG Var | MS 2 ve KG Yok | MS 0 ve KG Var | MS 0 ve KG Yok

3. **GOL & TAKIM GOL MARKETLERİ:**
   - Maç Sonucu Alt/Üst: 2.5 Alt | 2.5 Üst | 3.5 Alt | 3.5 Üst
   - Ev Sahibi Alt/Üst: Ev Sahibi 0.5 Üst | Ev Sahibi 1.5 Üst | Ev Sahibi 1.5 Alt | Ev Sahibi 2.5 Üst
   - Deplasman Alt/Üst: Deplasman 0.5 Üst | Deplasman 1.5 Üst | Deplasman 1.5 Alt | Deplasman 2.5 Üst
   - Karşılıklı Gol: KG Var | KG Yok
   - Toplam Gol Aralığı: Toplam Gol 0-1 | Toplam Gol 2-3 | Toplam Gol 4-5 | Toplam Gol 6+
   - İlk Golü Hangi Takım Atar: İlk Golü Ev Sahibi Atar | İlk Golü Deplasman Atar
   - Tek / Çift: Toplam Gol Tek | Toplam Gol Çift

4. **YARI SONUCU, YARI GOLLERİ & YARI KOMBOLARI:**
   - 1. Yarı Sonucu: İY 1 | İY 0 | İY 2 | 2. Yarı Sonucu: 2Y 1 | 2Y 0 | 2Y 2
   - 1. Yarı Çifte Şans: 1. Yarı Çifte Şans 1-0 | 1. Yarı Çifte Şans 1-2 | 1. Yarı Çifte Şans 0-2
   - 1. Yarı / Maç Sonucu: İY/MS 1/1 | 1/0 | 1/2 | 0/1 | 0/0 | 0/2 | 2/1 | 2/0 | 2/2
   - Yarı Kazanma Özel: Ev Sahibi Yarı Kazanır (Evet) | Deplasman Yarı Kazanır (Evet) | Ev/Dep Her İki Yarıyı Kazanır (Evet)
   - Yarı Alt/Üst & Takım Yarı Gol: 1. Yarı 0.5 Üst | 1. Yarı 1.5 Alt | 1. Yarı 1.5 Üst | Ev Sahibi 1. Yarı 0.5 Üst | Deplasman 1. Yarı 0.5 Üst
   - 1. Yarı Sonucu ve Alt/Üst 1.5: İY 1 ve 1.5 Üst | İY 0 ve 1.5 Alt | İY 2 ve 1.5 Üst
   - Yarı Bazlı Goller: Hangi Yarıda Daha Fazla Gol Olur (1. Yarı / Eşit / 2. Yarı) | Ev Sahibi Her İki Yarıda da Gol Atar (Evet) | Deplasman Her İki Yarıda da Gol Atar (Evet) | 1. Yarı KG Var | 2. Yarı KG Var

5. **KARŞILAŞMA ÖZEL & KOMBO BAHİSLERİ & OYUNCU GOL:**
   - Karşılaşma Kombo Bahisleri: [Takım] 1+ Gol, 5+ Korner | [Takım] 2+ Gol, 6+ Korner | 3+ Gol, 9+ Korner | 4+ Gol, 9+ Korner | 3+ Gol, 12+ Korner
   - Korner Özel: İki Takım da En Az 4 Korner Kullanır | İki Takım da Her Yarı Korner Kullanır | İki Takım da Her Yarı 2+ Korner Kullanır | 00:00-10:00 Dk. Ara. Korner Kullanılır | 00:00-15:00 Dk. Ara. 2+ Korner Kullanılır
   - Karşılaşma Özel Bahisleri: İki Takım da En Az 2 Gol Atar | Herhangi Bir Yarı Berabere Biter | 00:00-30:00 Dakika Aralığında Gol Olur | 00:00-20:00 Dakika Aralığında Gol Olur | Herhangi Bir Takım Geriden Gelip Kazanır | Gol Dakikaları Toplamı En Az 151 Olur | Top Direkten Döner | Ceza Sahası Dışından Gol Atılır | Kafa Vuruşu İle Gol Atılır
   - Oyuncu Gol Atar: Oyuncu Gol Atar ([Sofascore Golcü Oyuncu Adı])
"""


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

    ev_puan = 0.46
    dep_puan = 0.30
    ev_gol_ort = 1.45
    dep_gol_ort = 1.15

    if not ev_maclar.empty:
        ev_puan = float((ev_maclar["MS_Sonuc"] == "H").mean() * 0.75 + (ev_maclar["MS_Sonuc"] == "D").mean() * 0.25)
        ev_gol_ort = round(float(ev_maclar["MS_Ev"].mean()), 2)

    if not dep_maclar.empty:
        dep_puan = float((dep_maclar["MS_Sonuc"] == "A").mean() * 0.75 + (dep_maclar["MS_Sonuc"] == "D").mean() * 0.25)
        dep_gol_ort = round(float(dep_maclar["MS_Dep"].mean()), 2)

    if o1 is None or ox is None or o2 is None or pd.isna(o1) or pd.isna(ox) or pd.isna(o2):
        if sofa_paket and sofa_paket.get("veri_bulundu"):
            pois = poisson_olasiliklar(sofa_paket["lambda_ev"], sofa_paket["lambda_dep"])
            p1 = np.clip(pois["MS1_%"] / 100.0, 0.14, 0.78)
            px = np.clip(pois["MSX_%"] / 100.0, 0.16, 0.36)
            p2 = np.clip(pois["MS2_%"] / 100.0, 0.12, 0.75)
        else:
            p1 = np.clip(0.36 + (ev_puan - dep_puan) * 0.55, 0.16, 0.74)
            p2 = np.clip(0.28 + (dep_puan - ev_puan) * 0.55, 0.14, 0.68)
            px = max(0.18, 1.0 - p1 - p2)
        top = p1 + px + p2
        p1, px, p2 = p1 / top, px / top, p2 / top
        o1 = round(1.0 / (p1 * 1.05), 2)
        ox = round(1.0 / (px * 1.05), 2)
        o2 = round(1.0 / (p2 * 1.05), 2)

    ozet_metin = (
        f"Ev Sahibi ({ev}) Arşiv İç Saha Ort. Gol: {ev_gol_ort} ({len(ev_maclar)} maç) | "
        f"Deplasman ({dep}) Arşiv Dış Saha Ort. Gol: {dep_gol_ort} ({len(dep_maclar)} maç) | "
        f"Arşiv H2H: {len(h2h)} maç"
    )
    return float(o1), float(ox), float(o2), ozet_metin


def benzer_maclari_analiz_et(df, oran_1, oran_x, oran_2, ekstra_oranlar=None):
    """
    %55 Sofascore Canli Futbol & Form + %40 Tarihsel 241.357+ Mac Havuzu + %5 Saha Disi/Sosyal Denge
    formuluyle tum istatistikleri hesaplar.
    """
    ekstra_oranlar = ekstra_oranlar or {}
    ev = ekstra_oranlar.get("Ev", "")
    dep = ekstra_oranlar.get("Dep", "")

    sofa = sofascore_tam_analiz_paketi(ekstra_oranlar)
    pois = poisson_olasiliklar(sofa["lambda_ev"], sofa["lambda_dep"])

    oran_1, oran_x, oran_2, takim_ozet = takim_gecmisi_ve_oran_tahmini(df, ev, dep, oran_1, oran_x, oran_2, sofa_paket=sofa)

    valid = df[(df["Oran_1"] > 1.01) & (df["Oran_X"] > 1.01) & (df["Oran_2"] > 1.01)].copy()
    d1 = np.log(valid["Oran_1"].values) - np.log(oran_1)
    dx = np.log(valid["Oran_X"].values) - np.log(oran_x)
    d2 = np.log(valid["Oran_2"].values) - np.log(oran_2)

    valid["Benzerlik_Mesafesi"] = np.sqrt(d1**2 + dx**2 + d2**2)
    benzerler = valid.nsmallest(MAKS_ORNEKLEM, "Benzerlik_Mesafesi").copy()
    n = len(benzerler)

    # %40 Tarihsel Havuz Degerleri
    h_p1 = (benzerler["MS_Sonuc"] == "H").mean() * 100
    h_px = (benzerler["MS_Sonuc"] == "D").mean() * 100
    h_p2 = (benzerler["MS_Sonuc"] == "A").mean() * 100
    h_u15 = (benzerler["Toplam_Gol"] >= 2).mean() * 100
    h_u25 = (benzerler["Toplam_Gol"] >= 3).mean() * 100
    h_a25 = (benzerler["Toplam_Gol"] <= 2).mean() * 100
    h_a35 = (benzerler["Toplam_Gol"] <= 3).mean() * 100
    h_gol_2_3 = ((benzerler["Toplam_Gol"] >= 2) & (benzerler["Toplam_Gol"] <= 3)).mean() * 100
    h_ev_15u = (benzerler["MS_Ev"] >= 2).mean() * 100
    h_dep_15u = (benzerler["MS_Dep"] >= 2).mean() * 100
    h_ms1_u15 = ((benzerler["MS_Sonuc"] == "H") & (benzerler["Toplam_Gol"] >= 2)).mean() * 100
    h_ms2_u15 = ((benzerler["MS_Sonuc"] == "A") & (benzerler["Toplam_Gol"] >= 2)).mean() * 100
    h_ms1_kg = ((benzerler["MS_Sonuc"] == "H") & benzerler["KG_Var"]).mean() * 100
    h_ms2_kg = ((benzerler["MS_Sonuc"] == "A") & benzerler["KG_Var"]).mean() * 100
    h_kg_var = benzerler["KG_Var"].mean() * 100
    h_iy_u05 = (benzerler["IY_Toplam_Gol"] >= 1).mean() * 100

    iy2_ev = benzerler["MS_Ev"] - benzerler["IY_Ev"]
    iy2_dep = benzerler["MS_Dep"] - benzerler["IY_Dep"]
    iy2_top = iy2_ev + iy2_dep
    h_2y_fazla = (iy2_top > benzerler["IY_Toplam_Gol"]).mean() * 100
    h_herhangi_yari_x = ((benzerler["IY_Ev"] == benzerler["IY_Dep"]) | (iy2_ev == iy2_dep)).mean() * 100

    # %55 Sofascore + %40 Tarihsel + %5 Saha Disi Bazli Agirlikli Sentez
    def harmanla(s_val, h_val):
        return round(0.55 * s_val + 0.40 * h_val + 0.05 * ((s_val + h_val) / 2.0), 1)

    p1 = harmanla(pois["MS1_%"], h_p1)
    px = harmanla(pois["MSX_%"], h_px)
    p2 = harmanla(pois["MS2_%"], h_p2)

    korner_df = benzerler.dropna(subset=["Toplam_Korner"])
    h_korner = float(korner_df["Toplam_Korner"].mean()) if not korner_df.empty else 9.2
    ort_korner = round(0.55 * sofa["toplam_korner_beklenti"] + 0.45 * h_korner, 1)

    kart_df = benzerler.dropna(subset=["Toplam_Kart"])
    ort_kart = round(kart_df["Toplam_Kart"].mean(), 2) if not kart_df.empty else None

    # En olasi 2 skor: Sofascore Poisson skorlari (%55) ile arsiv skorlarini (%40) birlestir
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
        "Nesine_Oran_1": oran_1,
        "Nesine_Oran_X": oran_x,
        "Nesine_Oran_2": oran_2,
        "En_Sik_2_Skor": en_sik_2_skor,
        "MS": {
            "Gercek_1_%": p1,
            "Gercek_X_%": px,
            "Gercek_2_%": p2,
            "Tarihsel_1_%": round(h_p1, 1),
            "Tarihsel_X_%": round(h_px, 1),
            "Tarihsel_2_%": round(h_p2, 1),
        },
        "Gol": {
            "Ort_Toplam_Gol": round(0.55 * sofa["toplam_gol_beklenti"] + 0.45 * float(benzerler["Toplam_Gol"].mean()), 2),
            "MS_15_Ust_%": harmanla(pois["U15_%"], h_u15),
            "MS_25_Ust_%": harmanla(pois["U25_%"], h_u25),
            "MS_25_Alt_%": harmanla(pois["A25_%"], h_a25),
            "MS_35_Alt_%": harmanla(pois["A35_%"], h_a35),
            "Gol_2_3_%": harmanla(pois["Gol_2_3_%"], h_gol_2_3),
            "Ev_15_Ust_%": harmanla(pois["Ev_15U_%"], h_ev_15u),
            "Dep_15_Ust_%": harmanla(pois["Dep_15U_%"], h_dep_15u),
        },
        "Kombo": {
            "MS1_15U_%": harmanla(pois["MS1_15U_%"], h_ms1_u15),
            "MS2_15U_%": harmanla(pois["MS2_15U_%"], h_ms2_u15),
            "MS1_KGV_%": harmanla(pois["MS1_KGV_%"], h_ms1_kg),
            "MS2_KGV_%": harmanla(pois["MS2_KGV_%"], h_ms2_kg),
            "Herhangi_Yari_X_%": round(h_herhangi_yari_x, 1),
            "Ikinci_Yari_Fazla_%": round(h_2y_fazla, 1),
        },
        "IY_Gol": {
            "IY_05_Ust_%": harmanla(pois["IY_05U_%"], h_iy_u05),
        },
        "KG": {
            "KG_Var_%": harmanla(pois["KG_Var_%"], h_kg_var),
            "KG_Yok_%": round(100.0 - harmanla(pois["KG_Var_%"], h_kg_var), 1),
        },
        "Korner": {
            "Ort_Toplam_Korner": ort_korner,
        },
        "Kart": {
            "Ort_Toplam_Kart": ort_kart,
        },
    }

    gosterim_sutunlari = ["Tarih", "Lig", "Ev", "Dep", "IY_Ev", "IY_Dep", "MS_Ev", "MS_Dep", "Toplam_Korner", "Toplam_Kart"]
    mevcut_sutunlar = [s for s in gosterim_sutunlari if s in benzerler.columns]
    return ozet, benzerler[mevcut_sutunlar].head(25)


def gunun_bankolarini_tara(df_gecmis, df_hedef_bulten, min_yuzde=74.0):
    """
    Tum maclar icin %55 Sofascore Canli Veri + %40 Tarihsel Havuz + %5 Saha Disi Form
    hesabi yapar. 2.5 Alt ve Cifte Sans tekrarini engeller; sadece 1.25+ oranli ve
    taktik olarak mantikli secimleri tutma ihtimaline (%) gore siralar.
    """
    if df_hedef_bulten.empty:
        return pd.DataFrame()

    # Sofascore verilerini paralel cek
    sofa_harita = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        isler = {pool.submit(sofascore_tam_analiz_paketi, row.to_dict()): idx for idx, row in df_hedef_bulten.iterrows()}
        for f in as_completed(isler):
            idx = isler[f]
            try:
                sofa_harita[idx] = f.result()
            except Exception:
                sofa_harita[idx] = {"veri_bulundu": False, "lambda_ev": 1.4, "lambda_dep": 1.15, "toplam_gol_beklenti": 2.55, "toplam_korner_beklenti": 9.5, "ev_form": "-", "dep_form": "-"}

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
    iy_ev_arr = valid["IY_Ev"].values
    iy_dep_arr = valid["IY_Dep"].values

    banko_listesi = []
    tercih_sayac = {}

    for idx_row, row in df_hedef_bulten.iterrows():
        sofa = sofa_harita.get(idx_row) or {"veri_bulundu": False, "lambda_ev": 1.4, "lambda_dep": 1.15, "toplam_gol_beklenti": 2.55, "toplam_korner_beklenti": 9.5, "ev_form": "-", "dep_form": "-"}
        pois = poisson_olasiliklar(sofa["lambda_ev"], sofa["lambda_dep"])

        r1, rx, r2, _ = takim_gecmisi_ve_oran_tahmini(
            df_gecmis, row["Ev"], row["Dep"], row.get("Oran_1"), row.get("Oran_X"), row.get("Oran_2"), sofa_paket=sofa
        )
        nesine_m = row.get("Nesine_Marketler") if isinstance(row.get("Nesine_Marketler"), dict) else {}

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
        iy_e = iy_ev_arr[top_idx]
        iy_d = iy_dep_arr[top_idx]
        iy2_e = ms_e - iy_e
        iy2_d = ms_d - iy_d

        def b(s_v, h_v):
            return 0.55 * s_v + 0.40 * h_v + 0.05 * ((s_v + h_v) / 2.0)

        p_1 = b(pois["MS1_%"], float((ms_sub == "H").mean() * 100))
        p_2 = b(pois["MS2_%"], float((ms_sub == "A").mean() * 100))
        p_x = b(pois["MSX_%"], float((ms_sub == "D").mean() * 100))
        p_u25 = b(pois["U25_%"], float((gol_sub >= 3).mean() * 100))
        p_a25 = b(pois["A25_%"], float((gol_sub <= 2).mean() * 100))
        p_gol23 = b(pois["Gol_2_3_%"], float(((gol_sub >= 2) & (gol_sub <= 3)).mean() * 100))
        p_iy_u05 = b(pois["IY_05U_%"], float((iy_sub_gol >= 1).mean() * 100))
        p_kg_var = b(pois["KG_Var_%"], float(kg_sub.mean() * 100))
        p_ms1_u15 = b(pois["MS1_15U_%"], float(((ms_sub == "H") & (gol_sub >= 2)).mean() * 100))
        p_ms2_u15 = b(pois["MS2_15U_%"], float(((ms_sub == "A") & (gol_sub >= 2)).mean() * 100))
        p_ms1_kg = b(pois["MS1_KGV_%"], float(((ms_sub == "H") & kg_sub).mean() * 100))
        p_ms2_kg = b(pois["MS2_KGV_%"], float(((ms_sub == "A") & kg_sub).mean() * 100))
        p_ev_15u = b(pois["Ev_15U_%"], float((ms_e >= 2).mean() * 100))
        p_dep_15u = b(pois["Dep_15U_%"], float((ms_d >= 2).mean() * 100))
        p_ev_yk = b(pois["Ev_Yari_Kaz_%"], float(((iy_e > iy_d) | (iy2_e > iy2_d)).mean() * 100))
        p_dep_yk = b(pois["Dep_Yari_Kaz_%"], float(((iy_d > iy_e) | (iy2_d > iy2_e)).mean() * 100))

        gol_beklenti = sofa["toplam_gol_beklenti"]

        adaylar = [
            ("MS 1 ve 1.5 Üst", p_ms1_u15, round(max(1.26, r1 * 1.18), 2), "Kombo & Özel", 5.5),
            ("MS 2 ve 1.5 Üst", p_ms2_u15, round(max(1.26, r2 * 1.18), 2), "Kombo & Özel", 5.5),
            ("Ev Sahibi 1.5 Gol Üst", p_ev_15u, round(100.0 / max(p_ev_15u * 0.94, 1.0), 2), "Takım Gol", 5.0),
            ("Deplasman 1.5 Gol Üst", p_dep_15u, round(100.0 / max(p_dep_15u * 0.94, 1.0), 2), "Takım Gol", 5.0),
            ("Ev Sahibi Yarı Kazanır (Evet)", p_ev_yk, round(100.0 / max(p_ev_yk * 0.94, 1.0), 2), "Yarı Özel", 4.5),
            ("Deplasman Yarı Kazanır (Evet)", p_dep_yk, round(100.0 / max(p_dep_yk * 0.94, 1.0), 2), "Yarı Özel", 4.5),
            ("2.5 Gol Üst", p_u25, round(100.0 / max(p_u25 * 0.95, 1.0), 2), "Gol Alt/Üst", 4.5),
            ("KG Var", p_kg_var, round(100.0 / max(p_kg_var * 0.95, 1.0), 2), "KG Var/Yok", 4.5),
            ("MS 1 ve KG Var", p_ms1_kg, round(max(1.85, r1 * 1.65), 2), "Kombo & Özel", 4.0),
            ("MS 2 ve KG Var", p_ms2_kg, round(max(1.95, r2 * 1.65), 2), "Kombo & Özel", 4.0),
            ("Toplam Gol 2-3", p_gol23, round(100.0 / max(p_gol23 * 0.95, 1.0), 2), "Gol Alt/Üst", 3.5),
            ("MS 1", p_1, round(r1, 2), "Taraf", 2.0),
            ("MS 2", p_2, round(r2, 2), "Taraf", 2.0),
            ("İY 0.5 Gol Üst", p_iy_u05, round(100.0 / max(p_iy_u05 * 0.96, 1.0), 2), "İlk Yarı", 2.0),
            ("2.5 Gol Alt", p_a25, round(100.0 / max(p_a25 * 0.95, 1.0), 2), "Gol Alt/Üst", -6.0),
            ("Çifte Şans 1-0", p_1 + p_x, round(1.0 / ((1.0 / r1) + (1.0 / rx)) * 0.94, 2), "Çifte Şans", -7.0),
            ("Çifte Şans 0-2", p_x + p_2, round(1.0 / ((1.0 / rx) + (1.0 / r2)) * 0.94, 2), "Çifte Şans", -7.0),
        ]

        uygun = []
        for ad, hist_p, yedek_oran, kat, bonus in adaylar:
            # Sofascore gol beklentisi 2.25 ve uzerindeyse 2.5 Gol Alt KESINLIKLE YASAK!
            if ad == "2.5 Gol Alt" and gol_beklenti >= 2.25:
                continue

            if ad in nesine_m:
                oran_val = float(nesine_m[ad])
                gercek_nesine = True
            else:
                if ad == "MS 1" and row.get("Oran_1") is not None and float(row["Oran_1"]) < 1.25:
                    continue
                if ad == "MS 2" and row.get("Oran_2") is not None and float(row["Oran_2"]) < 1.25:
                    continue
                oran_val = float(yedek_oran)
                gercek_nesine = False

            if oran_val < 1.25 or oran_val > 3.50:
                continue

            model_p = round(hist_p, 1)
            piyasa_ima = (1.0 / oran_val) * 100.0
            if min_yuzde <= model_p <= 94.0:
                # Ayni tercihin tekrar etmesini engelleyen sert ceza
                tekrar_cezasi = tercih_sayac.get(ad, 0) * 6.0
                nesine_bonusu = 2.0 if gercek_nesine else 0.0
                skor = model_p + bonus + nesine_bonusu - tekrar_cezasi
                uygun.append({
                    "Row_Index": idx_row,
                    "Saat": row["Saat"],
                    "Tarih": row["Tarih"],
                    "Lig": row["Lig"],
                    "Mac_Adi": row["Mac_Adi"],
                    "Kategori": kat,
                    "Banko_Tercih": ad,
                    "Oran": round(oran_val, 2),
                    "Ihtimal_%": model_p,
                    "Sofa_Ozet": f"Form: {sofa['ev_form']} vs {sofa['dep_form']} | xG Beklenti: {gol_beklenti} gol",
                    "Value_Fark": round(model_p - piyasa_ima, 1),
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

    return pd.DataFrame(banko_listesi).sort_values(by=["Ihtimal_%", "Value_Fark"], ascending=[False, False]).reset_index(drop=True)


def gunun_geri_donus_radari(df_gecmis, df_gunluk):
    """
    %55 Sofascore Form & Gol Gucu + %40 Tarihsel Havuz ile 2/1 ve 1/2 geri donus adaylarini tarar.
    """
    if df_gunluk.empty:
        return pd.DataFrame()

    sofa_harita = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        isler = {pool.submit(sofascore_tam_analiz_paketi, row.to_dict()): idx for idx, row in df_gunluk.head(35).iterrows()}
        for f in as_completed(isler):
            idx = isler[f]
            try:
                sofa_harita[idx] = f.result()
            except Exception:
                sofa_harita[idx] = {"lambda_ev": 1.4, "lambda_dep": 1.15}

    valid = df_gecmis[(df_gecmis["Oran_1"] > 1.01) & (df_gecmis["Oran_X"] > 1.01) & (df_gecmis["Oran_2"] > 1.01)].copy()
    o1_arr = valid["Oran_1"].values
    ox_arr = valid["Oran_X"].values
    o2_arr = valid["Oran_2"].values
    ms_arr = valid["MS_Sonuc"].values
    iy_arr = valid["IY_Sonuc"].fillna("?").values

    liste = []
    for idx_row, row in df_gunluk.head(35).iterrows():
        sofa = sofa_harita.get(idx_row) or {"lambda_ev": 1.4, "lambda_dep": 1.15}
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
        iy_sub = iy_arr[top_idx]

        h_21 = float(((iy_sub == "A") & (ms_sub == "H")).mean() * 100)
        h_12 = float(((iy_sub == "H") & (ms_sub == "A")).mean() * 100)

        # Sofascore hucum dengesine gore geri donus carpanini ayarla (%55 etki)
        s_21 = h_21 * (1.25 if sofa["lambda_ev"] > sofa["lambda_dep"] + 0.35 else 0.85)
        s_12 = h_12 * (1.25 if sofa["lambda_dep"] > sofa["lambda_ev"] + 0.35 else 0.85)

        p_2_1 = round(0.55 * s_21 + 0.45 * h_21, 1)
        p_1_2 = round(0.55 * s_12 + 0.45 * h_12, 1)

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


def _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.76, gorsel_baytlari=None):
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


def _sofascore_prompt_metni(sofa):
    return f"""
- Puan Durumu & Reyting: Ev {sofa.get('ev_sira')}. sıra ({sofa.get('ev_puan')} puan, Reyting: {sofa.get('ev_rating')}) | Dep {sofa.get('dep_sira')}. sıra ({sofa.get('dep_puan')} puan, Reyting: {sofa.get('dep_rating')})
- Son Form: Ev [{sofa.get('ev_form')}] | Dep [{sofa.get('dep_form')}]
- Sofascore Gol Beklentisi (Lambda): Ev {sofa.get('lambda_ev')} gol | Dep {sofa.get('lambda_dep')} gol (Toplam Beklenti: {sofa.get('toplam_gol_beklenti')} gol)
- Şut & Topa Sahip Olma & Isı Haritası Baskı Eğilimi:
  * Ev: Ort. {sofa.get('ev_sut_ort')} şut ({sofa.get('ev_isabet_ort')} isabet), %{sofa.get('ev_top_sahip')} topa sahip olma, {sofa.get('ev_korner_ort')} korner/maç, Tarz: {sofa.get('ev_isi_egilim')}
  * Dep: Ort. {sofa.get('dep_sut_ort')} şut ({sofa.get('dep_isabet_ort')} isabet), %{sofa.get('dep_top_sahip')} topa sahip olma, {sofa.get('dep_korner_ort')} korner/maç, Tarz: {sofa.get('dep_isi_egilim')}
- İkili Rekabet (H2H): {sofa.get('h2h_ozet')}
- Sofascore Formda Golcüler & Asistçiler:
  * Ev Golcüler: {', '.join(sofa.get('ev_golculer') or ['Veri yok'])} | Asistçiler: {', '.join(sofa.get('ev_asistciler') or ['Veri yok'])}
  * Dep Golcüler: {', '.join(sofa.get('dep_golculer') or ['Veri yok'])} | Asistçiler: {', '.join(sofa.get('dep_asistciler') or ['Veri yok'])}
"""


def gemini_mac_analizi(api_key, mac_bilgisi, istatistikler, gorsel_baytlari=None, kullanici_notu=""):
    ev = mac_bilgisi.get("Ev", "")
    dep = mac_bilgisi.get("Dep", "")
    tarih = mac_bilgisi.get("Tarih", "")
    saat = mac_bilgisi.get("Saat", "")
    lig = mac_bilgisi.get("Lig", "")
    sofa = istatistikler.get("Sofascore") or {}

    nesine_m = mac_bilgisi.get("Nesine_Marketler") if isinstance(mac_bilgisi.get("Nesine_Marketler"), dict) else {}
    nesine_125_ust = {k: v for k, v in nesine_m.items() if float(v) >= 1.25}
    nesine_metin = (
        " | ".join([f"{k}: {v:.2f}" for k, v in list(nesine_125_ust.items())[:25]])
        if nesine_125_ust
        else f"MS1: {istatistikler.get('Nesine_Oran_1')} | MS0: {istatistikler.get('Nesine_Oran_X')} | MS2: {istatistikler.get('Nesine_Oran_2')}"
    )

    gorsel_notu = (
        "KULLANICI BU MAÇA AİT NESİNE / İDDAA EKRAN GÖRÜNTÜLERİNİ YÜKLEDİ! Görsellerdeki açık marketleri ve oranları (1.25 ve üzeri) doğrudan kullan."
        if gorsel_baytlari
        else "Aşağıdaki Nesine gerçek oranlarını (1.25 ve üzeri) ve İddaa.com Resmi Market Kataloğu'nu kullan."
    )

    prompt = f"""
Sen elit bir futbol analisti ve veri bilimcisisin. Her maçı EZBERE DEĞİL, aşağıdaki **3 KATMANLI AĞIRLIK SİSTEMİNE** göre sıfırdan analiz edeceksin:

### ZORUNLU ANALİZ AĞIRLIK SİSTEMİ:
1. **%55 AĞIRLIK — GÜNCEL FUTBOL, SOFASCORE İSTATİSTİKLERİ & FORM:** Takımların son haftalarda oynadığı gerçek futbol, Sofascore puan durumu, gol beklentisi (lambda), şut/isabet, topa sahip olma, korner, ısı haritası baskı yönü ve formda golcü/asistçi oyuncu verileri en belirleyici unsurdur.
2. **%40 AĞIRLIK — TARİHSEL 241.357+ MAÇ & ORAN BENZERLİK HAVUZU:** Nesine oranlarına logaritmik olarak en çok benzeyen 250 geçmiş maçın gerçekleşen sonuç istatistikleri.
3. **%5 AĞIRLIK — SAHA DIŞI OLAYLAR & SOSYAL MEDYA / TARAFTAR NABZI (DİNAMİK ŞİDDET):** Sakatlıklar, cezalılar, savaş/tarafsız saha/seyirci yasakları, tribün olayları, fikstür yorgunluğu, teknik direktör krizi ve taraftar/sosyal medya atmosferi. Genel ağırlığı %5'tir ancak olayın ciddiyet seviyesine göre (örneğin sıradan bir haber vs. yıldız oyuncuların sakatlığı veya savaş/deplasman krizi) tahmine etki şiddetini dinamik olarak ayarla.

{IDDAA_TAM_KATALOG}

### KESİN YASAKLAR & KALİTE KURALLARI:
1. **2.5 ALT VE ÇİFTE ŞANS TEKRARI YASAK:** Sofascore gol beklentisi 2.25 ve üzerinde olan veya takımları hücum oynayan maçlara kesinlikle `2.5 Gol Alt` verme! Her maça ezbere `Çifte Şans` yazma. İddaa.com kataloğundaki zengin marketleri (*MS 1/2 ve 1.5 Üst*, *Ev/Dep 1.5 Gol Üst*, *Ev/Dep Yarı Kazanır (Evet)*, *2.5 Gol Üst*, *KG Var*, *Handikaplı MS*, *[Takım] 1+ Gol, 5+ Korner*, *Toplam Gol 2-3*, *Oyuncu Gol Atar* vb.) kullan.
2. **SÜRPRİZDE EZBERE `MS 0` YASAK:** Her maçın sürprizine `MS 0` yazma! Maçın taktik yapısına uygun gerçek bir sürpriz senaryosu seç (örn. *İY/MS 2/1* veya *1/2* geri dönüş, *Handikaplı MS* farklı galibiyet, *MS 2 ve KG Var*, *Toplam Gol 4-5* veya *6+*, *Ev/Dep Her İki Yarıyı Kazanır*). `MS 0` yalnızca iki takım da düşük tempolu beraberlik takımıysa seçilebilir.
3. **SKORDA EZBERE `1-0` VE `1-1` YASAK:** Her maçın skoruna `1-0` ve `1-1` yazma! Sofascore gol beklentisine (`{sofa.get('lambda_ev')} - {sofa.get('lambda_dep')}`) ve yukarıda verdiğin Banko/Gol tercihlerine birebir uyan gerçekçi skorlar (`2-1`, `3-1`, `2-2`, `1-3`, `2-0`, `0-2`, `3-2` vb.) yaz.
4. **ORANLARI YANINA YAZ & `1.25` ALTI KESİN YASAK:** Her tercihin yanına gerçek Nesine oranını yaz (`— Oran: **X.XX** (İhtimal: %XX)`). Oranı **`1.25` altında (`1.01 - 1.24`) olan HİÇBİR tercihi** önerme!
5. **BANKOLAR SADECE 2 ADET & İHTİMAL (%) SIRALI:** Banko bölümünde yalnızca **1. Banko** ve **2. Banko** olmak üzere **2 tercih** ver; **tutma ihtimali (`%`) daha yüksek olan her zaman 1. Banko**, daha düşük olan ise **2. Banko** olmalıdır (`1. Banko % > 2. Banko %`).
6. {gorsel_notu} Nihai tercihleri ***kalın ve italik*** (`***Tercih***`) yaz.

### MAÇ BİLGİLERİ & NESİNE ORANLARI (1.25+)
- Karşılaşma: {ev} vs {dep} | Lig: {lig} | Tarih/Saat (TSİ): {tarih} {saat}
- Nesine 1/0/2: MS1 {istatistikler.get('Nesine_Oran_1')} | MS0 {istatistikler.get('Nesine_Oran_X')} | MS2 {istatistikler.get('Nesine_Oran_2')}
- Nesine Açık Marketler (1.25+): {nesine_metin}
- Kullanıcı Özel Notu: {kullanici_notu if kullanici_notu else "Yok"}

### %55 BİLEŞEN: SOFASCORE CANLI PERFORMANS & İSTATİSTİK DOSYASI
{_sofascore_prompt_metni(sofa)}

### %40 BİLEŞEN: TARİHSEL 241.357+ MAÇ HAVUZU (EN BENZER 250 MAÇ)
- MS Dağılımı (Harmanlanmış): MS 1 %{istatistikler['MS']['Gercek_1_%']} | MS X %{istatistikler['MS']['Gercek_X_%']} | MS 2 %{istatistikler['MS']['Gercek_2_%']}
- Gol & Takım Gol: Ort. {istatistikler['Gol']['Ort_Toplam_Gol']} gol | 2.5 Üst %{istatistikler['Gol']['MS_25_Ust_%']} | 2.5 Alt %{istatistikler['Gol']['MS_25_Alt_%']} | Gol 2-3 %{istatistikler['Gol']['Gol_2_3_%']} | Ev 1.5Ü %{istatistikler['Gol']['Ev_15_Ust_%']} | Dep 1.5Ü %{istatistikler['Gol']['Dep_15_Ust_%']}
- Kombo & Yarı: MS1+1.5Ü %{istatistikler['Kombo']['MS1_15U_%']} | MS2+1.5Ü %{istatistikler['Kombo']['MS2_15U_%']} | MS1+KGV %{istatistikler['Kombo']['MS1_KGV_%']} | MS2+KGV %{istatistikler['Kombo']['MS2_KGV_%']}
- İY & KG & Korner: İY 0.5Ü %{istatistikler['IY_Gol']['IY_05_Ust_%']} | KG Var %{istatistikler['KG']['KG_Var_%']} | Beklenen Korner: {istatistikler['Korner'].get('Ort_Toplam_Korner', '-')}

### %5 BİLEŞEN: GOOGLE ARAMA İLE SAHA DIŞI OLAYLAR & SOSYAL MEDYA NABZI
Web'de "{ev} {dep} {tarih}", "{ev} sakat cezalı son dakika" ve "{dep} sakat cezalı son dakika" aramalarını yap. Sakatlık/cezalıları, varsa savaş/tarafsız saha/seyirci yasağı, kulüp krizi, seyahat yorgunluğu ve sosyal medyadaki taraftar beklentisini tespit et; olayın şiddetine göre analizde %5'lik dilimde değerlendir.

### ÇIKTI FORMATI (TAM OLARAK BU 10 BAŞLIĞI KULLAN — HİÇBİR YERDE 1.25 ALTI ORAN VERME)

### 📖 MAÇ HİKAYESİ & BÜTÜNSEL SENTEZ
Neden bu tahminlere ulaştığını detaylı ve akıcı bir dille anlat:
- **Güncel Futbol & Sofascore (%55 Etki):** Takımların son formunu, şut/topa sahip olma/ısı haritası oyun tarzını ve golcü oyuncularını yorumla.
- **Tarihsel Oran Havuzu (%40 Etki):** 241.357+ maçlık arşivdeki benzer oranların verdiği sinyali açıkla.
- **Saha Dışı Olaylar & Sosyal Medya (%5 Etki — Olay Şiddeti):** Sakat/cezalıları, varsa saha dışı/jeopolitik/seyirci gelişmelerini ve taraftar nabzını olayın ciddiyet derecesiyle birlikte değerlendir.

### 🛡️ BANKO TERCİHLER
- 1. Banko (En Yüksek İhtimalli Tercih): ***Net İddaa Tercihi*** — Oran: **X.XX** (İhtimal: %XX)
- 2. Banko (İkinci En Yüksek İhtimalli Tercih): ***Net İddaa Tercihi*** — Oran: **X.XX** (İhtimal: %XX)
Bu iki tercihin Sofascore form verileri ve tarihsel havuzla neden örtüştüğünü 2 net cümleyle açıkla.

### 💣 BEKLENEN SÜRPRİZ
Sürpriz Senaryo: ***Net Taktik Sürpriz Tercihi (Ezbere MS 0 Değil)*** — Oran: **X.XX** (İhtimal: %XX)
Maçın kırılma anında bu sürprizin sahada nasıl gerçekleşeceğini anlat.

### 🎯 BEKLENEN EN YÜKSEK İHTİMALLİ 2 SKOR
- 1. En Olası Skor: ***X - Y*** — Oran: **X.XX** (İhtimal: %XX)
- 2. En Olası Skor: ***A - B*** — Oran: **X.XX** (İhtimal: %XX)
Bu 2 skorun Sofascore gol beklentisi ve verdiğin banko tercihlerle neden uyumlu olduğunu açıkla.

### 🏆 MS & HANDİKAP / FARK YORUMU
Nihai Tercih: ***Net Taraf, Handikap veya Fark Tercihi (Oran >= 1.25)*** — Oran: **X.XX** (İhtimal: %XX)
Taraf dengesi, handikap veya fark senaryosu üzerine doğal yorum.

### ⚽ GOL, TAKIM GOL & KOMBO YORUMU
Nihai Tercih: ***Net Gol Aralığı, Takım Gol veya MS+Gol Kombosu (Oran >= 1.25)*** — Oran: **X.XX** (İhtimal: %XX)
Sofascore gol beklentisi ve iki takımın hücum temposu üzerine yorum.

### ⏱️ YARI SONUCU & YARI BAZLI GOLLER YORUMU
Nihai Tercih: ***Net Yarı Kazanır, Yarı Çifte Şans veya Hangi Yarıda Fazla Gol Tercihi (Oran >= 1.25)*** — Oran: **X.XX** (İhtimal: %XX)
İlk yarı ve ikinci yarı temposu üzerine yorum.

### 🤝 KG VAR / YOK & İLK GOL YORUMU
Nihai Tercih: ***Net KG Kombosu veya İlk Golü Hangi Takım Atar Tercihi (Oran >= 1.25)*** — Oran: **X.XX** (İhtimal: %XX)
Karşılıklı gol ve ilk gol senaryosu üzerine gerçekçi yorum.

### 🚩 KORNER & KARŞILAŞMA KOMBO YORUMU
Nihai Tercih: ***Net Korner Özel veya Gol+Korner Kombo Tercihi (Oran >= 1.25)*** — Oran: **X.XX** (İhtimal: %XX)
Sofascore korner ortalaması ve kanat baskısı üzerinden kısa yorum.

### 🟨 KARŞILAŞMA ÖZEL / OYUNCU GOL YORUMU
Nihai Tercih: ***Oyuncu Gol Atar ([Sofascore Golcü Adı]) veya Karşılaşma Özel Tercihi (Oran >= 1.25)*** — Oran: **X.XX** (İhtimal: %XX)
Sofascore golcü/asistçi oyuncu performansı ve maç özel istatistikleri üzerine kısa yorum.
"""
    return _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.78, gorsel_baytlari=gorsel_baytlari)


def sansli_mac_oner(api_key, df_gecmis, df_ana_ligler):
    if df_ana_ligler.empty:
        return None, "Seçili havuzda şu an aktif maç bulunamadı."

    aday_havuz = df_ana_ligler.head(25)
    secilen_row = aday_havuz.iloc[random.randint(0, len(aday_havuz) - 1)].to_dict()
    ozet, _ = benzer_maclari_analiz_et(df_gecmis, secilen_row.get("Oran_1"), secilen_row.get("Oran_X"), secilen_row.get("Oran_2"), ekstra_oranlar=secilen_row)
    sofa = ozet.get("Sofascore") or {}

    nesine_m = secilen_row.get("Nesine_Marketler") if isinstance(secilen_row.get("Nesine_Marketler"), dict) else {}
    nesine_125 = {k: v for k, v in nesine_m.items() if float(v) >= 1.25}
    nesine_txt = " | ".join([f"{k}: {v:.2f}" for k, v in list(nesine_125.items())[:15]])

    prompt = f"""
Kullanıcı "Bugün Şanslı Hissediyorum" butonuna bastı!
Maç: {secilen_row['Mac_Adi']} ({secilen_row['Lig']} — {secilen_row['Tarih']} {secilen_row['Saat']} TSİ)
Nesine Açık Marketler (1.25+): {nesine_txt}
%55 Sofascore Verisi: {_sofascore_prompt_metni(sofa)}
%40 Tarihsel Havuz: MS 1 %{ozet['MS']['Gercek_1_%']} | MS X %{ozet['MS']['Gercek_X_%']} | MS 2 %{ozet['MS']['Gercek_2_%']} | 2.5 Üst %{ozet['Gol']['MS_25_Ust_%']} | KG Var %{ozet['KG']['KG_Var_%']}

{IDDAA_TAM_KATALOG}

KURALLAR:
1. %55 Sofascore formu/istatistikleri + %40 tarihsel havuz + %5 Google Arama saha dışı/sosyal medya nabzı ile karar ver.
2. Nesine oranı **1.25 altında olan hiçbir tahmini seçme!** Seçtiğin tercihin yanına gerçek Nesine oranını mutlaka yaz. Düz `2.5 Alt` / `Çifte Şans` yerine akıllı İddaa marketleri seç.
3. Tercihi ***kalın ve italik*** yaz.
4. Çıktıyı tam olarak şu formatta yaz:
- Şanslı İddaa Tercihi: ***Seçilen Net İddaa Tercihi*** — Oran: **X.XX**
- Tutma İhtimali: %XX
- Neden Bu Seçim? (%55 Sofascore + %40 Arşiv + %5 Saha Dışı Sentezi): Güncel form, istatistik ve saha dışı atmosferi 3 akıcı cümlede anlat.
"""
    yorum = _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.78)
    return secilen_row, yorum


def bolgesel_kuponlar_uret(api_key, df_gecmis, df_hedef_bulten, bolge_adi="5 Büyük Lig + Süper Lig & UEFA"):
    if df_hedef_bulten.empty:
        return "Bu kategori için şu an aktif maç bulunamadı."

    aday_maclar = df_hedef_bulten.head(40).copy()
    sofa_harita = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        isler = {pool.submit(sofascore_tam_analiz_paketi, row.to_dict()): idx for idx, row in aday_maclar.iterrows()}
        for f in as_completed(isler):
            idx = isler[f]
            try:
                sofa_harita[idx] = f.result()
            except Exception:
                sofa_harita[idx] = {"lambda_ev": 1.4, "lambda_dep": 1.15, "toplam_gol_beklenti": 2.55, "ev_form": "-", "dep_form": "-", "ev_golculer": [], "dep_golculer": []}

    valid = df_gecmis[(df_gecmis["Oran_1"] > 1.01) & (df_gecmis["Oran_X"] > 1.01) & (df_gecmis["Oran_2"] > 1.01)].copy()
    o1_arr = valid["Oran_1"].values
    ox_arr = valid["Oran_X"].values
    o2_arr = valid["Oran_2"].values
    ms_arr = valid["MS_Sonuc"].values
    iy_arr = valid["IY_Sonuc"].fillna("?").values
    kg_arr = valid["KG_Var"].values
    gol_arr = valid["Toplam_Gol"].values

    ozet_adaylar = []
    for idx, row in aday_maclar.iterrows():
        sofa = sofa_harita.get(idx) or {"lambda_ev": 1.4, "lambda_dep": 1.15, "toplam_gol_beklenti": 2.55, "ev_form": "-", "dep_form": "-"}
        pois = poisson_olasiliklar(sofa["lambda_ev"], sofa["lambda_dep"])
        r1, rx, r2, _ = takim_gecmisi_ve_oran_tahmini(
            df_gecmis, row["Ev"], row["Dep"], row.get("Oran_1"), row.get("Oran_X"), row.get("Oran_2"), sofa_paket=sofa
        )
        dist = np.sqrt(
            (np.log(o1_arr) - np.log(r1)) ** 2
            + (np.log(ox_arr) - np.log(rx)) ** 2
            + (np.log(o2_arr) - np.log(r2)) ** 2
        )
        t_idx = np.argpartition(dist, MAKS_ORNEKLEM)[:MAKS_ORNEKLEM]
        ms_sub, iy_sub, kg_sub, gol_sub = ms_arr[t_idx], iy_arr[t_idx], kg_arr[t_idx], gol_arr[t_idx]

        nesine_m = row.get("Nesine_Marketler") if isinstance(row.get("Nesine_Marketler"), dict) else {}
        m_125 = {k: v for k, v in nesine_m.items() if float(v) >= 1.25}
        m_str = ", ".join([f"{k}:{v:.2f}" for k, v in list(m_125.items())[:8]])

        ozet_adaylar.append({
            "Tarih": row["Tarih"],
            "Saat": row["Saat"],
            "Lig": row["Lig"],
            "Mac": row["Mac_Adi"],
            "Sofa_Form": f"{sofa.get('ev_form','-')} vs {sofa.get('dep_form','-')}",
            "Sofa_xG": f"{sofa.get('lambda_ev')}-{sofa.get('lambda_dep')}",
            "Nesine_125+": m_str if m_str else f"1:{r1:.2f} X:{rx:.2f} 2:{r2:.2f}",
            "Harman_1/X/2_%": f"%{(0.55*pois['MS1_%']+0.45*(ms_sub=='H').mean()*100):.0f}/%{(0.55*pois['MSX_%']+0.45*(ms_sub=='D').mean()*100):.0f}/%{(0.55*pois['MS2_%']+0.45*(ms_sub=='A').mean()*100):.0f}",
            "Harman_U25_%": round(0.55 * pois["U25_%"] + 0.45 * (gol_sub >= 3).mean() * 100, 1),
            "Harman_KGV_%": round(0.55 * pois["KG_Var_%"] + 0.45 * kg_sub.mean() * 100, 1),
            "2/1_%": round(((iy_sub == "A") & (ms_sub == "H")).mean() * 100, 1),
            "1/2_%": round(((iy_sub == "H") & (ms_sub == "A")).mean() * 100, 1),
        })

    aday_df = pd.DataFrame(ozet_adaylar)

    prompt = f"""
Sen rasyonel düşünen usta bir kupon stratejistisin.
BÖLGE HAVUZU: {bolge_adi}

{IDDAA_TAM_KATALOG}

KESİN KURALLAR:
1. **AĞIRLIK FORMÜLÜ:** Kuponlardaki her maçı **%55 Sofascore Form & xG/İstatistik + %40 Tarihsel 241.357+ Maç Havuzu + %5 Google Arama Saha Dışı Olaylar & Sosyal Medya Nabzı** ile değerlendir.
2. **ORANLARI YAZ & `1.25` ALTI YASAK:** Her maç tercihinin yanına mutlaka gerçek Nesine oranını yaz (`— Oran: **X.XX**`) ve her kuponun sonunda **Toplam Oran**ı hesapla. Nesine oranı **`1.25` altında olan hiçbir tahmini** kuponlara koyma!
3. **TEKRARA DÜŞME:** Kuponlardaki maçlara sürekli `2.5 Alt` veya `Çifte Şans` yazma! *MS 1/2 ve 1.5 Üst*, *Ev/Dep 1.5 Gol Üst*, *Ev/Dep Yarı Kazanır (Evet)*, *2.5 Gol Üst*, *KG Var*, *Toplam Gol 2-3*, *MS 1/2 ve KG Var*, *[Takım] 1+ Gol, 5+ Korner*, *Handikaplı MS* gibi çeşitli marketler kullan.
4. Nihai maç tercihlerini ***kalın ve italik*** yaz.

Nesine + Sofascore Zenginleştirilmiş Aktif Maçlar (TSİ):
{aday_df.to_string(index=False)}

GÖREVİN:
Google Arama ile saha dışı gelişmeleri (sakat/cezalı, savaş/tarafsız saha, kriz, sosyal medya beklentisi) doğrula ve 3 FARKLI KUPON oluştur:

### 1️⃣ İDEAL KUPON (Yüksek Güvenli & Akıllı İddaa Seçimleri — 3 Maç)
- Sofascore formu ve tarihsel verisi birbirini doğrulayan 3 sağlam seçim (her biri >= 1.25 oran).

### 2️⃣ KOMBİNE / VALUE KUPON (Orta Risk & Yüksek Değer — 3-4 Maç)
- MS+Gol komboları, Takım Gol, Yarı Bazlı Goller ve Gol+Korner kombolarından oluşan akıllı kupon.

### 3️⃣ BOMBA / SÜRPRİZ KUPON (2/1, 1/2, Handikap & Yüksek Değer — 3 Maç)
- Geri dönüş (İY/MS 2/1 - 1/2), MS+KG veya fark/sürpriz sinyali güçlü kupon.

Her maç için: Maç Adı, Saat (TSİ), ***Net İddaa.com Tercihi*** — Oran: **X.XX**, Tutma İhtimali (%) ve %55 Sofascore + %40 Arşiv + %5 Saha Dışı gerekçesini yaz.
"""
    return _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.78)