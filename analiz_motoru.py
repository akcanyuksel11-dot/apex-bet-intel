import random
import numpy as np
import pandas as pd
from google import genai
from google.genai import types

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
   - Oyuncu Gol Atar: Oyuncu Gol Atar ([Net Golcü Oyuncu Adı])
"""


def veritabani_yukle(dosya_yolu="mac_veritabani.parquet"):
    return pd.read_parquet(dosya_yolu)


def takim_gecmisi_ve_oran_tahmini(df_gecmis, ev, dep, o1=None, ox=None, o2=None):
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
        p1 = np.clip(0.36 + (ev_puan - dep_puan) * 0.55, 0.16, 0.74)
        p2 = np.clip(0.28 + (dep_puan - ev_puan) * 0.55, 0.14, 0.68)
        px = max(0.18, 1.0 - p1 - p2)
        top = p1 + px + p2
        p1, px, p2 = p1 / top, px / top, p2 / top
        o1 = round(1.0 / (p1 * 1.05), 2)
        ox = round(1.0 / (px * 1.05), 2)
        o2 = round(1.0 / (p2 * 1.05), 2)

    ozet_metin = (
        f"Ev Sahibi ({ev}) Son İç Saha Ort. Gol: {ev_gol_ort} ({len(ev_maclar)} maç) | "
        f"Deplasman ({dep}) Son Dış Saha Ort. Gol: {dep_gol_ort} ({len(dep_maclar)} maç) | "
        f"İkili Rekabet (H2H): {len(h2h)} maç"
    )
    return float(o1), float(ox), float(o2), ozet_metin


def benzer_maclari_analiz_et(df, oran_1, oran_x, oran_2, ekstra_oranlar=None):
    ekstra_oranlar = ekstra_oranlar or {}
    ev = ekstra_oranlar.get("Ev", "")
    dep = ekstra_oranlar.get("Dep", "")
    oran_1, oran_x, oran_2, takim_ozet = takim_gecmisi_ve_oran_tahmini(df, ev, dep, oran_1, oran_x, oran_2)

    valid = df[(df["Oran_1"] > 1.01) & (df["Oran_X"] > 1.01) & (df["Oran_2"] > 1.01)].copy()

    d1 = np.log(valid["Oran_1"].values) - np.log(oran_1)
    dx = np.log(valid["Oran_X"].values) - np.log(oran_x)
    d2 = np.log(valid["Oran_2"].values) - np.log(oran_2)

    valid["Benzerlik_Mesafesi"] = np.sqrt(d1**2 + dx**2 + d2**2)
    benzerler = valid.nsmallest(MAKS_ORNEKLEM, "Benzerlik_Mesafesi").copy()

    n = len(benzerler)
    gercek_p1 = (benzerler["MS_Sonuc"] == "H").mean() * 100
    gercek_px = (benzerler["MS_Sonuc"] == "D").mean() * 100
    gercek_p2 = (benzerler["MS_Sonuc"] == "A").mean() * 100

    p_u15 = (benzerler["Toplam_Gol"] >= 2).mean() * 100
    p_u25 = (benzerler["Toplam_Gol"] >= 3).mean() * 100
    p_a25 = (benzerler["Toplam_Gol"] <= 2).mean() * 100
    p_a35 = (benzerler["Toplam_Gol"] <= 3).mean() * 100
    p_gol_2_3 = ((benzerler["Toplam_Gol"] >= 2) & (benzerler["Toplam_Gol"] <= 3)).mean() * 100

    iy2_ev = benzerler["MS_Ev"] - benzerler["IY_Ev"]
    iy2_dep = benzerler["MS_Dep"] - benzerler["IY_Dep"]
    iy2_top = iy2_ev + iy2_dep

    p_iy_u05 = (benzerler["IY_Toplam_Gol"] >= 1).mean() * 100
    p_iy_a15 = (benzerler["IY_Toplam_Gol"] <= 1).mean() * 100
    p_iy2_u05 = (iy2_top >= 1).mean() * 100
    p_2y_fazla = (iy2_top > benzerler["IY_Toplam_Gol"]).mean() * 100
    p_herhangi_yari_x = ((benzerler["IY_Ev"] == benzerler["IY_Dep"]) | (iy2_ev == iy2_dep)).mean() * 100

    p_ev_15u = (benzerler["MS_Ev"] >= 2).mean() * 100
    p_dep_15u = (benzerler["MS_Dep"] >= 2).mean() * 100
    p_ms1_u15 = ((benzerler["MS_Sonuc"] == "H") & (benzerler["Toplam_Gol"] >= 2)).mean() * 100
    p_ms2_u15 = ((benzerler["MS_Sonuc"] == "A") & (benzerler["Toplam_Gol"] >= 2)).mean() * 100
    p_ms1_kg = ((benzerler["MS_Sonuc"] == "H") & benzerler["KG_Var"]).mean() * 100
    p_ms2_kg = ((benzerler["MS_Sonuc"] == "A") & benzerler["KG_Var"]).mean() * 100

    kg_var_p = benzerler["KG_Var"].mean() * 100
    kg_yok_p = 100.0 - kg_var_p

    korner_df = benzerler.dropna(subset=["Toplam_Korner"])
    ort_korner = round(korner_df["Toplam_Korner"].mean(), 2) if not korner_df.empty else None

    kart_df = benzerler.dropna(subset=["Toplam_Kart"])
    ort_kart = round(kart_df["Toplam_Kart"].mean(), 2) if not kart_df.empty else None

    skorlar = benzerler["MS_Ev"].astype(int).astype(str) + "-" + benzerler["MS_Dep"].astype(int).astype(str)
    en_sik_2_skor = [(k, round((v / n) * 100, 1)) for k, v in skorlar.value_counts().head(2).items()]

    ozet = {
        "Orneklem_Sayisi": n,
        "Takim_Ozet": takim_ozet,
        "Nesine_Oran_1": oran_1,
        "Nesine_Oran_X": oran_x,
        "Nesine_Oran_2": oran_2,
        "En_Sik_2_Skor": en_sik_2_skor,
        "MS": {
            "Gercek_1_%": round(gercek_p1, 1),
            "Gercek_X_%": round(gercek_px, 1),
            "Gercek_2_%": round(gercek_p2, 1),
            "CS_1X_%": round(gercek_p1 + gercek_px, 1),
            "CS_X2_%": round(gercek_px + gercek_p2, 1),
        },
        "Gol": {
            "Ort_Toplam_Gol": round(benzerler["Toplam_Gol"].mean(), 2),
            "MS_15_Ust_%": round(p_u15, 1),
            "MS_25_Ust_%": round(p_u25, 1),
            "MS_25_Alt_%": round(p_a25, 1),
            "MS_35_Alt_%": round(p_a35, 1),
            "Gol_2_3_%": round(p_gol_2_3, 1),
            "Ev_15_Ust_%": round(p_ev_15u, 1),
            "Dep_15_Ust_%": round(p_dep_15u, 1),
        },
        "Kombo": {
            "MS1_15U_%": round(p_ms1_u15, 1),
            "MS2_15U_%": round(p_ms2_u15, 1),
            "MS1_KGV_%": round(p_ms1_kg, 1),
            "MS2_KGV_%": round(p_ms2_kg, 1),
            "Herhangi_Yari_X_%": round(p_herhangi_yari_x, 1),
            "Ikinci_Yari_Fazla_%": round(p_2y_fazla, 1),
        },
        "IY_Gol": {
            "IY_05_Ust_%": round(p_iy_u05, 1),
            "IY_15_Alt_%": round(p_iy_a15, 1),
            "IY2_05_Ust_%": round(p_iy2_u05, 1),
        },
        "KG": {
            "KG_Var_%": round(kg_var_p, 1),
            "KG_Yok_%": round(kg_yok_p, 1),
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


def gunun_bankolarini_tara(df_gecmis, df_hedef_bulten, min_yuzde=76.0):
    """
    Nesine.com gercek market oranlarini ve 241.357+ maclik havuzu tarar.
    Nesine orani 1.25 altinda olan (< 1.25) HICBIR tercihi kabul etmez;
    her mac icin 1.25+ oranli ve tutma ihtimali en yuksek akilli tercihi secer.
    """
    if df_hedef_bulten.empty:
        return pd.DataFrame()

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
        r1, rx, r2, _ = takim_gecmisi_ve_oran_tahmini(
            df_gecmis, row["Ev"], row["Dep"], row.get("Oran_1"), row.get("Oran_X"), row.get("Oran_2")
        )
        nesine_m = row.get("Nesine_Marketler") if isinstance(row.get("Nesine_Marketler"), dict) else {}

        dist = np.sqrt(
            (np.log(o1_arr) - np.log(r1)) ** 2
            + (np.log(ox_arr) - np.log(rx)) ** 2
            + (np.log(o2_arr) - np.log(r2)) ** 2
        )
        top_idx = np.argpartition(dist, MAKS_ORNEKLEM)[:MAKS_ORNEKLEM]

        ms_sub = ms_arr[top_idx]
        iy_sub = iy_arr[top_idx]
        kg_sub = kg_arr[top_idx]
        gol_sub = gol_arr[top_idx]
        iy_sub_gol = iy_gol_arr[top_idx]
        ms_e = ms_ev_arr[top_idx]
        ms_d = ms_dep_arr[top_idx]
        iy_e = iy_ev_arr[top_idx]
        iy_d = iy_dep_arr[top_idx]
        iy2_e = ms_e - iy_e
        iy2_d = ms_d - iy_d

        p_1 = float((ms_sub == "H").mean() * 100)
        p_2 = float((ms_sub == "A").mean() * 100)
        p_x = float((ms_sub == "D").mean() * 100)

        p_u25 = float((gol_sub >= 3).mean() * 100)
        p_a25 = float((gol_sub <= 2).mean() * 100)
        p_a35 = float((gol_sub <= 3).mean() * 100)
        p_iy_u05 = float((iy_sub_gol >= 1).mean() * 100)
        p_kg_var = float(kg_sub.mean() * 100)
        p_kg_yok = float((~kg_sub).mean() * 100)

        p_ms1_u15 = float(((ms_sub == "H") & (gol_sub >= 2)).mean() * 100)
        p_ms2_u15 = float(((ms_sub == "A") & (gol_sub >= 2)).mean() * 100)
        p_ev_15u = float((ms_e >= 2).mean() * 100)
        p_dep_15u = float((ms_d >= 2).mean() * 100)
        p_ev_yari_kaz = float(((iy_e > iy_d) | (iy2_e > iy2_d)).mean() * 100)
        p_dep_yari_kaz = float(((iy_d > iy_e) | (iy2_d > iy2_e)).mean() * 100)
        p_iy_10 = float((iy_sub != "A").mean() * 100)
        p_iy_02 = float((iy_sub != "H").mean() * 100)
        p_herhangi_yari_x = float(((iy_e == iy_d) | (iy2_e == iy2_d)).mean() * 100)
        p_2y_fazla = float(((iy2_e + iy2_d) > iy_sub_gol).mean() * 100)

        # (Tercih Adi, Model %, Tahmini Fair Oran, Kategori, Cesitlilik Bonusu)
        adaylar = [
            ("MS 1 ve 1.5 Üst", p_ms1_u15, round(max(1.26, r1 * 1.18), 2), "Kombo & Özel", 4.5),
            ("MS 2 ve 1.5 Üst", p_ms2_u15, round(max(1.26, r2 * 1.18), 2), "Kombo & Özel", 4.5),
            ("Ev Sahibi 1.5 Gol Üst", p_ev_15u, round(100.0 / max(p_ev_15u * 0.94, 1.0), 2), "Takım Gol", 4.0),
            ("Deplasman 1.5 Gol Üst", p_dep_15u, round(100.0 / max(p_dep_15u * 0.94, 1.0), 2), "Takım Gol", 4.0),
            ("Ev Sahibi Yarı Kazanır (Evet)", p_ev_yari_kaz, round(100.0 / max(p_ev_yari_kaz * 0.94, 1.0), 2), "Yarı Özel", 4.0),
            ("Deplasman Yarı Kazanır (Evet)", p_dep_yari_kaz, round(100.0 / max(p_dep_yari_kaz * 0.94, 1.0), 2), "Yarı Özel", 4.0),
            ("Herhangi Bir Yarı Berabere Biter", p_herhangi_yari_x, round(100.0 / max(p_herhangi_yari_x * 0.93, 1.0), 2), "Kombo & Özel", 4.0),
            ("1. Yarı Çifte Şans 1-0", p_iy_10, round(100.0 / max(p_iy_10 * 0.95, 1.0), 2), "İlk Yarı", 3.5),
            ("1. Yarı Çifte Şans 0-2", p_iy_02, round(100.0 / max(p_iy_02 * 0.95, 1.0), 2), "İlk Yarı", 3.5),
            ("2. Yarı Daha Fazla Gol Olur", p_2y_fazla, round(100.0 / max(p_2y_fazla * 0.93, 1.0), 2), "Yarı Özel", 3.5),
            ("MS 1", p_1, round(r1, 2), "Taraf", 0.5),
            ("MS 2", p_2, round(r2, 2), "Taraf", 0.5),
            ("Çifte Şans 1-0", p_1 + p_x, round(1.0 / ((1.0 / r1) + (1.0 / rx)) * 0.94, 2), "Çifte Şans", 1.0),
            ("Çifte Şans 0-2", p_x + p_2, round(1.0 / ((1.0 / rx) + (1.0 / r2)) * 0.94, 2), "Çifte Şans", 1.0),
            ("2.5 Gol Üst", p_u25, round(100.0 / max(p_u25 * 0.95, 1.0), 2), "Gol Alt/Üst", 1.5),
            ("2.5 Gol Alt", p_a25, round(100.0 / max(p_a25 * 0.95, 1.0), 2), "Gol Alt/Üst", 1.5),
            ("3.5 Gol Alt", p_a35, round(100.0 / max(p_a35 * 0.94, 1.0), 2), "Gol Alt/Üst", 1.5),
            ("KG Var", p_kg_var, round(100.0 / max(p_kg_var * 0.95, 1.0), 2), "KG Var/Yok", 1.5),
            ("KG Yok", p_kg_yok, round(100.0 / max(p_kg_yok * 0.95, 1.0), 2), "KG Var/Yok", 1.5),
            ("İY 0.5 Gol Üst", p_iy_u05, round(100.0 / max(p_iy_u05 * 0.96, 1.0), 2), "İlk Yarı", 1.0),
        ]

        uygun = []
        for ad, hist_p, yedek_oran, kat, bonus in adaylar:
            # Nesine gercek market sozlugunde varsa dogrudan onun oranini kullan
            if ad in nesine_m:
                oran_val = float(nesine_m[ad])
                gercek_nesine = True
            else:
                # Eger Nesine'de ana market aciksa ve orani 1.25 altindaysa bu tercihi ele
                if ad == "MS 1" and row.get("Oran_1") is not None and float(row["Oran_1"]) < 1.25:
                    continue
                if ad == "MS 2" and row.get("Oran_2") is not None and float(row["Oran_2"]) < 1.25:
                    continue
                oran_val = float(yedek_oran)
                gercek_nesine = False

            # KESIN KURAL: 1.25 oran altini kesinlikle ele!
            if oran_val < 1.25 or oran_val > 3.20:
                continue

            model_p = round(hist_p, 1)
            piyasa_ima = (1.0 / oran_val) * 100.0
            if min_yuzde <= model_p <= 94.0:
                tekrar_cezasi = tercih_sayac.get(ad, 0) * 3.0
                nesine_bonusu = 2.5 if gercek_nesine else 0.0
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
    if df_gunluk.empty:
        return pd.DataFrame()

    valid = df_gecmis[(df_gecmis["Oran_1"] > 1.01) & (df_gecmis["Oran_X"] > 1.01) & (df_gecmis["Oran_2"] > 1.01)].copy()
    o1_arr = valid["Oran_1"].values
    ox_arr = valid["Oran_X"].values
    o2_arr = valid["Oran_2"].values
    ms_arr = valid["MS_Sonuc"].values
    iy_arr = valid["IY_Sonuc"].fillna("?").values

    liste = []
    for idx_row, row in df_gunluk.iterrows():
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


def _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.72, gorsel_baytlari=None):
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

    nesine_m = mac_bilgisi.get("Nesine_Marketler") if isinstance(mac_bilgisi.get("Nesine_Marketler"), dict) else {}
    nesine_125_ust = {k: v for k, v in nesine_m.items() if float(v) >= 1.25}
    nesine_metin = (
        " | ".join([f"{k}: {v:.2f}" for k, v in list(nesine_125_ust.items())[:25]])
        if nesine_125_ust
        else f"MS1: {istatistikler.get('Nesine_Oran_1')} | MS0: {istatistikler.get('Nesine_Oran_X')} | MS2: {istatistikler.get('Nesine_Oran_2')}"
    )

    gorsel_notu = (
        "KULLANICI BU MAÇA AİT NESİNE / İDDAA MARKET EKRAN GÖRÜNTÜLERİNİ EKLEDİ! Görsellerdeki açık marketleri ve oranları (1.25 ve üzeri) doğrudan kullan."
        if gorsel_baytlari
        else "Aşağıdaki Nesine gerçek oranlarını (1.25 ve üzeri) ve İddaa.com Resmi Market Kataloğu'ndaki zengin seçenekleri kullan."
    )

    prompt = f"""
Sen yıllardır futbolun içinde olan, maçları robot gibi değil gerçek bir futbol aklı ve rasyonel bir analist gözüyle okuyan usta bir yorumcusun.
Elinde 241.357+ maçlık güncel tarihsel veri havuzu, Nesine.com'un canlı oranları ve Google Arama gücü var.

{IDDAA_TAM_KATALOG}

### KESİN KURALLAR:
1. **ORANLARI YANINA YAZ (KAYNAK: NESİNE):** Her bir tahminin yanına gerçek Nesine oranını mutlaka yaz (`— Oran: **X.XX** (İhtimal: %XX)`).
2. **1.25 ORAN ALTI KESİN YASAK:** Nesine oranı **`1.25` altında olan (`1.01 - 1.24`) HİÇBİR tahmini kesinlikle önerme!** Önerdiğin tüm tercihlerin oranı en az `1.25` olmalıdır.
3. **BANKO BÖLÜMÜNDE SADECE 2 TAHMİN & İHTİMAL (%) SIRALAMASI:**
   - Banko bölümünde yalnızca **1. Banko** ve **2. Banko** olmak üzere **2 tahmin** ver.
   - **Sıralama Kuralı:** İkisi arasındaki sıralama **tutma ihtimaline (`%`) göre** olmalıdır! **Tutma ihtimali (`%`) daha yüksek olan her zaman 1. Banko**, daha düşük tutma ihtimaline (`%`) sahip olan ise **her zaman 2. Banko** olmalıdır (`1. Banko % > 2. Banko %`).
4. **TEKRARA DÜŞME & ZENGİN MARKETLER KULLAN:**
   - {gorsel_notu}
   - Kolaycılığa kaçıp her maça düz "MS 1" veya "1.5 Üst" yazma; maç senaryosuna göre *MS 1 ve 1.5 Üst*, *MS 2 ve KG Var*, *Ev/Dep 1.5 Gol Üst*, *Ev/Dep Yarı Kazanır (Evet)*, *Toplam Gol 2-3*, *2. Yarı Daha Fazla Gol Olur*, *Handikaplı MS*, *[Takım] 1+ Gol, 5+ Korner* veya *Oyuncu Gol Atar* gibi zengin marketleri kullan.
5. Nihai tercihleri ***kalın ve italik*** (`***Tercih***`) yaz.

### MAÇ BİLGİLERİ & NESİNE GERÇEK ORANLARI (1.25+)
- Karşılaşma: {ev} vs {dep} | Lig: {lig} | Tarih/Saat (TSİ): {tarih} {saat}
- Nesine 1/X/2: MS1 {istatistikler.get('Nesine_Oran_1')} | MS0 {istatistikler.get('Nesine_Oran_X')} | MS2 {istatistikler.get('Nesine_Oran_2')}
- Nesine Açık Marketler (1.25+ Oranlılar): {nesine_metin}
- Takım & H2H Havuz Özeti: {istatistikler.get('Takim_Ozet', '')}
- Kullanıcı Notu: {kullanici_notu if kullanici_notu else "Yok"}

### TARİHSEL HAVUZDAN EN BENZER 250 MAÇIN VERİSİ
- MS Dağılımı: MS 1 %{istatistikler['MS']['Gercek_1_%']} | MS X %{istatistikler['MS']['Gercek_X_%']} | MS 2 %{istatistikler['MS']['Gercek_2_%']}
- Gol & Takım Gol: Ort. {istatistikler['Gol']['Ort_Toplam_Gol']} gol | 2.5 Üst %{istatistikler['Gol']['MS_25_Ust_%']} | 2.5 Alt %{istatistikler['Gol']['MS_25_Alt_%']} | Gol 2-3 %{istatistikler['Gol']['Gol_2_3_%']} | Ev 1.5Ü %{istatistikler['Gol']['Ev_15_Ust_%']} | Dep 1.5Ü %{istatistikler['Gol']['Dep_15_Ust_%']}
- Kombo & Yarı: MS1+1.5Ü %{istatistikler['Kombo']['MS1_15U_%']} | MS2+1.5Ü %{istatistikler['Kombo']['MS2_15U_%']} | MS1+KGV %{istatistikler['Kombo']['MS1_KGV_%']} | Herhangi Yarı X %{istatistikler['Kombo']['Herhangi_Yari_X_%']} | 2. Yarı Fazla Gol %{istatistikler['Kombo']['Ikinci_Yari_Fazla_%']}
- İY & KG: İY 0.5 Üst %{istatistikler['IY_Gol']['IY_05_Ust_%']} | 2Y 0.5 Üst %{istatistikler['IY_Gol']['IY2_05_Ust_%']} | KG Var %{istatistikler['KG']['KG_Var_%']}
- Korner / Kart Ortalaması: Korner {istatistikler['Korner'].get('Ort_Toplam_Korner', '-')} | Kart {istatistikler['Kart'].get('Ort_Toplam_Kart', '-')}
- Arşivdeki En Sık 2 Skor: {istatistikler['En_Sik_2_Skor']}

### GOOGLE ARAMA İLE CANLI ARAŞTIRMA
Web'de "{ev} {dep} {tarih}" maçını ara; güncel form, muhtemel 11'ler, golcü oyuncular ve sakat/cezalı eksikleri doğrula.

### ÇIKTI FORMATI (TAM OLARAK BU 10 BAŞLIĞI KULLAN — HER TERCİHİN YANINA ORANINI YAZ, 1.25 ALTI ASLA VERME)

### 📖 MAÇ HİKAYESİ & BÜTÜNSEL SENTEZ
Güncel form, psikolojik faktörler, takım kalitesi, eksikler ve tarihsel havuzu harmanlayarak maçın gerçek hikayesini akıcı bir dille anlat.

### 🛡️ BANKO TERCİHLER
- 1. Banko (En Yüksek İhtimalli Tercih): ***Net İddaa Tercihi*** — Oran: **X.XX** (İhtimal: %XX)
- 2. Banko (İkinci En Yüksek İhtimalli Tercih): ***Net İddaa Tercihi*** — Oran: **X.XX** (İhtimal: %XX)
*(Not: 1. Banko'nun ihtimal yüzdesi her zaman 2. Banko'dan büyük olmalı ve ikisinin de oranı en az 1.25 olmalıdır.)*
Bu iki seçimin maç senaryosuna neden tam oturduğunu 2 net cümleyle özetle.

### 💣 BEKLENEN SÜRPRİZ
Sürpriz Senaryo: ***Net Sürpriz İddaa Tercihi*** — Oran: **X.XX** (İhtimal: %XX)
Maçta işler ters giderse bunun sahada nasıl gerçekleşeceğini anlat.

### 🎯 BEKLENEN EN YÜKSEK İHTİMALLİ 2 SKOR
- 1. En Olası Skor: ***X - Y*** — Oran: **X.XX** (İhtimal: %XX)
- 2. En Olası Skor: ***A - B*** — Oran: **X.XX** (İhtimal: %XX)
Bu 2 skorun yukarıdaki tercihlerle neden uyumlu olduğunu 1 cümleyle açıkla.

### 🏆 MS & HANDİKAP / FARK YORUMU
Nihai Tercih: ***Net Taraf, Handikap veya Fark Tercihi (Oran >= 1.25)*** — Oran: **X.XX** (İhtimal: %XX)
Taraf dengesi, handikap veya galibiyet farkı senaryosu üzerine doğal yorum.

### ⚽ GOL, TAKIM GOL & KOMBO YORUMU
Nihai Tercih: ***Net Gol Aralığı, Takım Gol veya MS+Gol Kombosu (Oran >= 1.25)*** — Oran: **X.XX** (İhtimal: %XX)
İki takımın hücum/savunma temposu üzerine doğal yorum.

### ⏱️ YARI SONUCU & YARI BAZLI GOLLER YORUMU
Nihai Tercih: ***Net Yarı Kazanır, Yarı Çifte Şans veya Hangi Yarıda Fazla Gol Tercihi (Oran >= 1.25)*** — Oran: **X.XX** (İhtimal: %XX)
İlk yarı ve ikinci yarı temposu üzerine yorum.

### 🤝 KG VAR / YOK & İLK GOL YORUMU
Nihai Tercih: ***Net KG Kombosu veya İlk Golü Hangi Takım Atar Tercihi (Oran >= 1.25)*** — Oran: **X.XX** (İhtimal: %XX)
Karşılıklı gol ve ilk gol senaryosu üzerine gerçekçi yorum.

### 🚩 KORNER & KARŞILAŞMA KOMBO YORUMU
Nihai Tercih: ***Net Korner Özel veya Gol+Korner Kombo Tercihi (Oran >= 1.25)*** — Oran: **X.XX** (İhtimal: %XX)
Kanat oyunu ve baskı temposu üzerinden kısa, rasyonel yorum.

### 🟨 KARŞILAŞMA ÖZEL / OYUNCU GOL YORUMU
Nihai Tercih: ***Net Karşılaşma Özel veya Oyuncu Gol Atar Tercihi (Oran >= 1.25)*** — Oran: **X.XX** (İhtimal: %XX)
Maçın özel istatistikleri, gol dakikaları veya formda golcüsü üzerine kısa yorum.
"""
    return _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.74, gorsel_baytlari=gorsel_baytlari)


def sansli_mac_oner(api_key, df_gecmis, df_ana_ligler):
    if df_ana_ligler.empty:
        return None, "Seçili havuzda şu an aktif maç bulunamadı."

    aday_havuz = df_ana_ligler.head(25)
    secilen_row = aday_havuz.iloc[random.randint(0, len(aday_havuz) - 1)].to_dict()
    ozet, _ = benzer_maclari_analiz_et(df_gecmis, secilen_row.get("Oran_1"), secilen_row.get("Oran_X"), secilen_row.get("Oran_2"), ekstra_oranlar=secilen_row)

    nesine_m = secilen_row.get("Nesine_Marketler") if isinstance(secilen_row.get("Nesine_Marketler"), dict) else {}
    nesine_125 = {k: v for k, v in nesine_m.items() if float(v) >= 1.25}
    nesine_txt = " | ".join([f"{k}: {v:.2f}" for k, v in list(nesine_125.items())[:15]])

    prompt = f"""
Kullanıcı "Bugün Şanslı Hissediyorum" butonuna bastı!
Maç: {secilen_row['Mac_Adi']} ({secilen_row['Lig']} — {secilen_row['Tarih']} {secilen_row['Saat']} TSİ)
Nesine Açık Marketler (1.25+): {nesine_txt}
Tarihsel Veri: MS 1 %{ozet['MS']['Gercek_1_%']} | MS X %{ozet['MS']['Gercek_X_%']} | MS 2 %{ozet['MS']['Gercek_2_%']} | 2.5 Üst %{ozet['Gol']['MS_25_Ust_%']} | KG Var %{ozet['KG']['KG_Var_%']}

{IDDAA_TAM_KATALOG}

KURALLAR:
1. Nesine oranı **1.25 altında olan hiçbir tahmini seçme!** Seçtiğin tercihin yanına gerçek Nesine oranını mutlaka yaz.
2. Tercihi ***kalın ve italik*** yaz.
3. Çıktıyı tam olarak şu formatta yaz:
- Şanslı İddaa Tercihi: ***Seçilen Net İddaa Tercihi*** — Oran: **X.XX**
- Tutma İhtimali: %XX
- Neden Bu Seçim? Güncel form, psikolojik durum ve tarihsel istatistik sentezini samimi, akıcı 3 cümlede anlat.
"""
    yorum = _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.76)
    return secilen_row, yorum


def bolgesel_kuponlar_uret(api_key, df_gecmis, df_hedef_bulten, bolge_adi="5 Büyük Lig + Süper Lig & UEFA"):
    if df_hedef_bulten.empty:
        return "Bu kategori için şu an aktif maç bulunamadı."

    valid = df_gecmis[(df_gecmis["Oran_1"] > 1.01) & (df_gecmis["Oran_X"] > 1.01) & (df_gecmis["Oran_2"] > 1.01)].copy()
    o1_arr = valid["Oran_1"].values
    ox_arr = valid["Oran_X"].values
    o2_arr = valid["Oran_2"].values
    ms_arr = valid["MS_Sonuc"].values
    iy_arr = valid["IY_Sonuc"].fillna("?").values
    kg_arr = valid["KG_Var"].values
    gol_arr = valid["Toplam_Gol"].values

    ozet_adaylar = []
    for _, row in df_hedef_bulten.head(80).iterrows():
        r1, rx, r2, _ = takim_gecmisi_ve_oran_tahmini(
            df_gecmis, row["Ev"], row["Dep"], row.get("Oran_1"), row.get("Oran_X"), row.get("Oran_2")
        )
        dist = np.sqrt(
            (np.log(o1_arr) - np.log(r1)) ** 2
            + (np.log(ox_arr) - np.log(rx)) ** 2
            + (np.log(o2_arr) - np.log(r2)) ** 2
        )
        idx = np.argpartition(dist, MAKS_ORNEKLEM)[:MAKS_ORNEKLEM]
        ms_sub, iy_sub, kg_sub, gol_sub = ms_arr[idx], iy_arr[idx], kg_arr[idx], gol_arr[idx]

        nesine_m = row.get("Nesine_Marketler") if isinstance(row.get("Nesine_Marketler"), dict) else {}
        m_125 = {k: v for k, v in nesine_m.items() if float(v) >= 1.25}
        m_str = ", ".join([f"{k}:{v:.2f}" for k, v in list(m_125.items())[:8]])

        ozet_adaylar.append({
            "Tarih": row["Tarih"],
            "Saat": row["Saat"],
            "Lig": row["Lig"],
            "Mac": row["Mac_Adi"],
            "Nesine_125+": m_str if m_str else f"1:{r1:.2f} X:{rx:.2f} 2:{r2:.2f}",
            "1/X/2_%": f"%{(ms_sub=='H').mean()*100:.0f}/%{(ms_sub=='D').mean()*100:.0f}/%{(ms_sub=='A').mean()*100:.0f}",
            "U25_%": round((gol_sub >= 3).mean() * 100, 1),
            "KGV_%": round(kg_sub.mean() * 100, 1),
            "2/1_%": round(((iy_sub == "A") & (ms_sub == "H")).mean() * 100, 1),
            "1/2_%": round(((iy_sub == "H") & (ms_sub == "A")).mean() * 100, 1),
        })

    aday_df = pd.DataFrame(ozet_adaylar)

    prompt = f"""
Sen rasyonel düşünen usta bir kupon stratejistisin.
BÖLGE HAVUZU: {bolge_adi}

{IDDAA_TAM_KATALOG}

KESİN KURALLAR:
1. **ORANLARI YAZ (KAYNAK: NESİNE):** Her maç tercihinin yanına mutlaka gerçek Nesine oranını yaz (`— Oran: **X.XX**`) ve her kuponun sonunda **Toplam Oran**ı hesaplayıp yaz.
2. **1.25 ORAN ALTI KESİN YASAK:** Nesine oranı **`1.25` altında olan hiçbir tahmini kuponlara kesinlikle koyma!**
3. **TEKRARA DÜŞME:** Kuponlardaki maçların tamamına düz MS 1 / 2.5 Üst yazma! *MS 1 ve 1.5 Üst*, *Ev/Dep 1.5 Gol Üst*, *Ev/Dep Yarı Kazanır (Evet)*, *Toplam Gol 2-3*, *MS 1/2 ve KG Var*, *2. Yarı Daha Fazla Gol Olur*, *[Takım] 1+ Gol, 5+ Korner*, *Handikaplı MS* gibi çeşitli marketler kullan.
4. Nihai maç tercihlerini ***kalın ve italik*** yaz.

Nesine Bültenindeki Aktif Maçlar (TSİ):
{aday_df.to_string(index=False)}

GÖREVİN:
Google Arama ile takımların güncel durumunu doğrula ve 3 FARKLI KUPON oluştur:

### 1️⃣ İDEAL KUPON (Yüksek Güvenli & Akıllı İddaa Seçimleri — 3 Maç)
- Formu, kalitesi ve tarihsel verisi birbirini doğrulayan 3 sağlam seçim (her biri >= 1.25 oran).

### 2️⃣ KOMBİNE / VALUE KUPON (Orta Risk & Yüksek Değer — 3-4 Maç)
- MS+Gol komboları, Takım Gol, Yarı Bazlı Goller ve Gol+Korner kombolarından oluşan akıllı kupon.

### 3️⃣ BOMBA / SÜRPRİZ KUPON (2/1, 1/2, Handikap & Yüksek Değer — 3 Maç)
- Geri dönüş (İY/MS 2/1 - 1/2), MS+KG veya fark/sürpriz sinyali güçlü kupon.

Her maç için: Maç Adı, Saat (TSİ), ***Net İddaa.com Tercihi*** — Oran: **X.XX**, Tutma İhtimali (%) ve insani, akıcı sentez gerekçesini yaz.
"""
    return _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.75)