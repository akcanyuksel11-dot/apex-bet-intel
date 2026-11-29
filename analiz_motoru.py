import random
import numpy as np
import pandas as pd
from google import genai
from google.genai import types

MAKS_ORNEKLEM = 250


def veritabani_yukle(dosya_yolu="mac_veritabani.parquet"):
    return pd.read_parquet(dosya_yolu)


def benzer_maclari_analiz_et(df, oran_1, oran_x, oran_2, ekstra_oranlar=None):
    ekstra_oranlar = ekstra_oranlar or {}
    valid = df[(df["Oran_1"] > 1.01) & (df["Oran_X"] > 1.01) & (df["Oran_2"] > 1.01)].copy()

    d1 = np.log(valid["Oran_1"].values) - np.log(float(oran_1))
    dx = np.log(valid["Oran_X"].values) - np.log(float(oran_x))
    d2 = np.log(valid["Oran_2"].values) - np.log(float(oran_2))

    valid["Benzerlik_Mesafesi"] = np.sqrt(d1**2 + dx**2 + d2**2)
    benzerler = valid.nsmallest(MAKS_ORNEKLEM, "Benzerlik_Mesafesi").copy()

    ham_p1, ham_px, ham_p2 = 1.0 / oran_1, 1.0 / oran_x, 1.0 / oran_2
    toplam_p = ham_p1 + ham_px + ham_p2
    buro_p1 = (ham_p1 / toplam_p) * 100
    buro_px = (ham_px / toplam_p) * 100
    buro_p2 = (ham_p2 / toplam_p) * 100

    n = len(benzerler)
    gercek_p1 = (benzerler["MS_Sonuc"] == "H").mean() * 100
    gercek_px = (benzerler["MS_Sonuc"] == "D").mean() * 100
    gercek_p2 = (benzerler["MS_Sonuc"] == "A").mean() * 100

    iy_ms_seri = (
        benzerler["IY_Sonuc"].fillna("?").astype(str)
        + "/"
        + benzerler["MS_Sonuc"].fillna("?").astype(str)
    )
    iy_ms_harita = {
        "H/H": "1/1", "D/H": "X/1", "A/H": "2/1",
        "H/D": "1/X", "D/D": "X/X", "A/D": "2/X",
        "H/A": "1/2", "D/A": "X/2", "A/A": "2/2",
    }
    iy_ms_yuzdeler = {etiket: round((iy_ms_seri == kod).mean() * 100, 1) for kod, etiket in iy_ms_harita.items()}

    p_u15 = (benzerler["Toplam_Gol"] >= 2).mean() * 100
    p_u25 = (benzerler["Toplam_Gol"] >= 3).mean() * 100
    p_a25 = (benzerler["Toplam_Gol"] <= 2).mean() * 100
    p_a35 = (benzerler["Toplam_Gol"] <= 3).mean() * 100

    iy2_top = (benzerler["MS_Ev"] - benzerler["IY_Ev"]) + (benzerler["MS_Dep"] - benzerler["IY_Dep"])
    p_iy_u05 = (benzerler["IY_Toplam_Gol"] >= 1).mean() * 100
    p_iy_a15 = (benzerler["IY_Toplam_Gol"] <= 1).mean() * 100
    p_iy2_u05 = (iy2_top >= 1).mean() * 100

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
        "En_Sik_2_Skor": en_sik_2_skor,
        "MS": {
            "Buro_1_%": round(buro_p1, 1),
            "Gercek_1_%": round(gercek_p1, 1),
            "Value_1_%": round(gercek_p1 - buro_p1, 1),
            "Buro_X_%": round(buro_px, 1),
            "Gercek_X_%": round(gercek_px, 1),
            "Value_X_%": round(gercek_px - buro_px, 1),
            "Buro_2_%": round(buro_p2, 1),
            "Gercek_2_%": round(gercek_p2, 1),
            "Value_2_%": round(gercek_p2 - buro_p2, 1),
            "CS_1X_%": round(gercek_p1 + gercek_px, 1),
            "CS_X2_%": round(gercek_px + gercek_p2, 1),
        },
        "IY_MS": iy_ms_yuzdeler,
        "Gol": {
            "Ort_Toplam_Gol": round(benzerler["Toplam_Gol"].mean(), 2),
            "MS_15_Ust_%": round(p_u15, 1),
            "MS_25_Ust_%": round(p_u25, 1),
            "MS_25_Alt_%": round(p_a25, 1),
            "MS_35_Alt_%": round(p_a35, 1),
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
            "K85_Ust_%": round((korner_df["Toplam_Korner"] >= 9).mean() * 100, 1) if not korner_df.empty else None,
        },
        "Kart": {
            "Ort_Toplam_Kart": ort_kart,
            "C35_Ust_%": round((kart_df["Toplam_Kart"] >= 4).mean() * 100, 1) if not kart_df.empty else None,
        },
    }

    gosterim_sutunlari = [
        "Tarih", "Lig", "Ev", "Dep", "IY_Ev", "IY_Dep", "MS_Ev", "MS_Dep",
        "Oran_1", "Oran_X", "Oran_2", "Toplam_Korner", "Toplam_Kart"
    ]
    mevcut_sutunlar = [s for s in gosterim_sutunlari if s in benzerler.columns]
    return ozet, benzerler[mevcut_sutunlar].head(25)


def gunun_bankolarini_tara(df_gecmis, df_hedef_bulten, min_yuzde=80.0, min_oran=1.25):
    """
    Tum marketleri kendi piyasa orani + 250 benzer mac istatistigi ile dengeli kalibre eder.
    1.5 Ust sisirmesini engeller; MS 1, MS 2, Cifte Sans, 2.5 Alt/Ust, 3.5 Alt, KG Var/Yok
    ve IY 0.5 Ust seceneklerini gercekci sekilde yaristirip mac basina en iyi firsati secer.
    """
    if df_hedef_bulten.empty:
        return pd.DataFrame()

    min_oran = max(1.25, float(min_oran))
    valid = df_gecmis[(df_gecmis["Oran_1"] > 1.01) & (df_gecmis["Oran_X"] > 1.01) & (df_gecmis["Oran_2"] > 1.01)].copy()
    o1_arr = valid["Oran_1"].values
    ox_arr = valid["Oran_X"].values
    o2_arr = valid["Oran_2"].values
    ms_arr = valid["MS_Sonuc"].values
    kg_arr = valid["KG_Var"].values
    gol_arr = valid["Toplam_Gol"].values
    iy_gol_arr = valid["IY_Toplam_Gol"].values

    banko_listesi = []

    for idx_row, row in df_hedef_bulten.iterrows():
        r1, rx, r2 = float(row["Oran_1"]), float(row["Oran_X"]), float(row["Oran_2"])
        dist = np.sqrt(
            (np.log(o1_arr) - np.log(r1)) ** 2
            + (np.log(ox_arr) - np.log(rx)) ** 2
            + (np.log(o2_arr) - np.log(r2)) ** 2
        )
        top_idx = np.argpartition(dist, MAKS_ORNEKLEM)[:MAKS_ORNEKLEM]

        ms_sub = ms_arr[top_idx]
        kg_sub = kg_arr[top_idx]
        gol_sub = gol_arr[top_idx]
        iy_sub = iy_gol_arr[top_idx]

        p_1 = float((ms_sub == "H").mean() * 100)
        p_x = float((ms_sub == "D").mean() * 100)
        p_2 = float((ms_sub == "A").mean() * 100)

        p_u15 = float((gol_sub >= 2).mean() * 100)
        p_u25 = float((gol_sub >= 3).mean() * 100)
        p_a25 = float((gol_sub <= 2).mean() * 100)
        p_a35 = float((gol_sub <= 3).mean() * 100)
        p_iy_u05 = float((iy_sub >= 1).mean() * 100)
        p_iy_a15 = float((iy_sub <= 1).mean() * 100)
        p_kg_var = float(kg_sub.mean() * 100)
        p_kg_yok = float((~kg_sub).mean() * 100)

        # (Market Adi, Tarihsel %, Iddaa Orani, Kategori, Max Oran, Tarihsel Agirlik, Piyasa Bonus)
        aday_marketler = [
            ("MS 1 (Ev Kazanır)", p_1, row.get("Oran_1"), "Taraf", 1.55, 0.50, 9.0),
            ("MS 2 (Deplasman Kazanır)", p_2, row.get("Oran_2"), "Taraf", 1.55, 0.50, 9.0),
            ("Çifte Şans 1-X", p_1 + p_x, row.get("Oran_1X"), "Çifte Şans", 1.50, 0.55, 6.5),
            ("Çifte Şans X-2", p_x + p_2, row.get("Oran_X2"), "Çifte Şans", 1.50, 0.55, 6.5),
            ("Çifte Şans 1-2", p_1 + p_2, row.get("Oran_12"), "Çifte Şans", 1.45, 0.55, 6.5),
            ("1.5 Gol Üst", p_u15, row.get("Oran_Ust15"), "Gol Alt/Üst", 1.32, 0.42, 4.0),
            ("2.5 Gol Üst", p_u25, row.get("Oran_Ust25"), "Gol Alt/Üst", 1.68, 0.50, 8.5),
            ("2.5 Gol Alt", p_a25, row.get("Oran_Alt25"), "Gol Alt/Üst", 1.68, 0.50, 8.5),
            ("3.5 Gol Alt", p_a35, row.get("Oran_Alt35"), "Gol Alt/Üst", 1.45, 0.55, 6.0),
            ("İY 0.5 Gol Üst", p_iy_u05, row.get("Oran_IY_Ust05"), "İlk Yarı", 1.42, 0.50, 6.5),
            ("İY 1.5 Gol Alt", p_iy_a15, row.get("Oran_IY_Alt15"), "İlk Yarı", 1.42, 0.50, 6.5),
            ("KG Var", p_kg_var, row.get("Oran_KG_Var"), "KG Var/Yok", 1.65, 0.50, 8.5),
            ("KG Yok", p_kg_yok, row.get("Oran_KG_Yok"), "KG Var/Yok", 1.65, 0.50, 8.5),
        ]

        mac_adaylari = []
        for market_adi, hist_p, iddaa_orani, kategori, max_oran, hist_w, bonus in aday_marketler:
            if iddaa_orani is None or pd.isna(iddaa_orani):
                continue
            oran_deger = float(iddaa_orani)
            if oran_deger < min_oran or oran_deger > max_oran:
                continue

            buro_ima = round((1.0 / oran_deger) * 100, 1)
            # Buro marjindan arindirilmis piyasa ihtimali + favori/tempo kalibrasyonu
            piyasa_p = min(93.0, (1.0 / oran_deger) * 100.0 + bonus)

            # Tarihsel veri ile piyasa arasinda asiri ucurum varsa (yanlis barem vb.) ele
            if abs(hist_p - buro_ima) > 22.0:
                continue

            kalibre_yuzde = round((hist_p * hist_w) + (piyasa_p * (1.0 - hist_w)), 1)
            if kalibre_yuzde >= min_yuzde:
                value_fark = round(kalibre_yuzde - buro_ima, 1)
                mac_adaylari.append({
                    "Row_Index": idx_row,
                    "Saat": row["Saat"],
                    "Tarih": row["Tarih"],
                    "Lig": row["Lig"],
                    "Mac_Adi": row["Mac_Adi"],
                    "Kategori": kategori,
                    "Banko_Tercih": market_adi,
                    "Ihtimal_%": kalibre_yuzde,
                    "Iddaa_Orani": oran_deger,
                    "Buro_Ima_%": buro_ima,
                    "Value_Fark": value_fark,
                    "MS_Oranlar": f"{r1:.2f} / {rx:.2f} / {r2:.2f}",
                })

        # Bir mac icin en rasyonel ve yuksek ihtimalli 1 ana firsati al (sayfayi ayni macla bogma)
        if mac_adaylari:
            mac_adaylari.sort(key=lambda x: (x["Ihtimal_%"], x["Value_Fark"]), reverse=True)
            banko_listesi.append(mac_adaylari[0])

    if not banko_listesi:
        return pd.DataFrame()

    sonuc_df = pd.DataFrame(banko_listesi)
    return sonuc_df.sort_values(by=["Ihtimal_%", "Value_Fark"], ascending=[False, False]).reset_index(drop=True)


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
        r1, rx, r2 = float(row["Oran_1"]), float(row["Oran_X"]), float(row["Oran_2"])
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
            tercih = "İY/MS 2/1"
            en_yuksek = p_2_1
            oran = row.get("Oran_2_1")
        else:
            tercih = "İY/MS 1/2"
            en_yuksek = p_1_2
            oran = row.get("Oran_1_2")

        liste.append({
            "Row_Index": idx_row,
            "Saat": row["Saat"],
            "Lig": row["Lig"],
            "Mac_Adi": row["Mac_Adi"],
            "Tercih": tercih,
            "Ihtimal_%": en_yuksek,
            "2/1_%": p_2_1,
            "1/2_%": p_1_2,
            "Oran": float(oran) if pd.notna(oran) and float(oran) >= 1.25 else None,
        })

    return pd.DataFrame(liste).sort_values("Ihtimal_%", ascending=False).head(10).reset_index(drop=True)


def aktif_modelleri_bul(client):
    oncelikli = [
        "gemini-3.0-flash",
        "gemini-3-flash",
        "gemini-3-flash-preview",
        "gemini-3.1-pro-preview",
    ]
    try:
        for m in client.models.list():
            ad = getattr(m, "name", "").replace("models/", "")
            if "gemini" in ad and "flash" in ad and ad not in oncelikli:
                oncelikli.append(ad)
    except Exception:
        pass
    return oncelikli


def _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.75):
    client = genai.Client(api_key=api_key.strip())
    aday_modeller = aktif_modelleri_bul(client)
    son_hata = ""

    for model_adi in aday_modeller:
        if web_arama:
            try:
                response = client.models.generate_content(
                    model=model_adi,
                    contents=prompt,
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
                contents=prompt,
                config=types.GenerateContentConfig(temperature=sicaklik),
            )
            return response.text
        except Exception as e2:
            son_hata = str(e2)
            continue

    return f"HATA: Gemini API yanıt vermedi.\nDetay: {son_hata}"


def gemini_mac_analizi(api_key, mac_bilgisi, istatistikler, tum_iddaa_marketleri, kullanici_notu=""):
    ev = mac_bilgisi.get("Ev", "")
    dep = mac_bilgisi.get("Dep", "")
    tarih = mac_bilgisi.get("Tarih", "")
    saat = mac_bilgisi.get("Saat", "")
    lig = mac_bilgisi.get("Lig", "")

    market_ozeti_str = "Özel market detayı çekilemedi."
    if tum_iddaa_marketleri:
        market_ozeti_str = "\n".join([f"- {m['Market']}: {m['Secenekler']}" for m in tum_iddaa_marketleri[:45]])

    prompt = f"""
Sen yıllardır futbolun içinde olan, maçları robot gibi değil gerçek bir futbol aklı ve rasyonel bir bahisçi gözüyle okuyan usta bir analistsin.
Elinde 235.813 maçlık dev veri havuzu, güncel İddaa oranları ve Google Arama gücü var.

### NASIL DÜŞÜNMEN GEREKİYOR? (RAHAT, RASYONEL VE GERÇEKÇİ OL):
1. **Bütünsel Sentez:** Sadece kuru oranlara bakma; takımların son haftalardaki formunu, kadro kalitesi ve popülaritesini, maçın psikolojik ağırlığını (şampiyonluk yarışı, küme düşme stresi, derbi gerilimi, teknik direktör değişikliği, Avrupa kupası yorgunluğu, iç saha taraftar baskısı) ve sakat/cezalı eksikleri bir arada değerlendir.
2. **Popülarite & Gerçekçilik:** Bariz favori olan ve sahada oyunu domine edecek büyük bir takıma sırf farklılık olsun diye saçma sapan korner/kart önerisi verme! Rasyonel ol; maç `MS 1` veya `MS 1 & 1.5 Üst` veya `2.5 Gol Üst` kokuyorsa doğrudan en mantıklı, en kazançlı futbol tercihlerini söyle.
3. **Minimum Oran 1.25 Kuralı:** Önerdiğin HİÇBİR tercihin oranı **1.25'in altında OLAMAZ** (`>= 1.25`).
4. **3 Kademeli Banko Kuralı:**
   - Ana Banko kutusunda değerlendirmenin özeti olarak **1. Banko** (en düşük oranlı en güvenli liman, örn. 1.28), **2. Banko** (bir tık daha yüksek oranlı rasyonel tercih, örn. 1.42) ve **3. Banko** (daha yüksek oranlı değer tercihi, örn. 1.78) yaz.
   - Her birinin **bahis türünü**, **oranını (`1.25 <= Oran 1 < Oran 2 < Oran 3`)** ve **gerçekçi tutma ihtimalini (%)** açıkça belirt.
5. **Tutarlılık:** Maça 2.5 Üst diyorsan İY 1.5 Alt deme; verdiğin en olası 2 skor da ana tercihlerinle birebir örtüşsün.
6. **Doğal Üslup:** Nihai tercihlerini ***kalın ve italik*** (`***Tercih***`) yaz. Robot gibi klişe cümleler kurma, samimi ve keskin analiz yap. Oyuncu gol/asist bahsi önerme.

### MAÇ BİLGİLERİ
- Karşılaşma: {ev} vs {dep} | Lig: {lig} | Tarih/Saat: {tarih} {saat}
- İddaa Oranları -> MS1: {mac_bilgisi.get('Oran_1')} | MSX: {mac_bilgisi.get('Oran_X')} | MS2: {mac_bilgisi.get('Oran_2')}
- Çifte Şans -> 1X: {mac_bilgisi.get('Oran_1X')} | X2: {mac_bilgisi.get('Oran_X2')} | 12: {mac_bilgisi.get('Oran_12')}
- Gol Oranları -> 1.5Ü: {mac_bilgisi.get('Oran_Ust15')} | 2.5A/Ü: {mac_bilgisi.get('Oran_Alt25')}/{mac_bilgisi.get('Oran_Ust25')} | KG V/Y: {mac_bilgisi.get('Oran_KG_Var')}/{mac_bilgisi.get('Oran_KG_Yok')}
- Kullanıcı Notu: {kullanici_notu if kullanici_notu else "Yok"}

### GEÇMİŞ 235.813 MAÇTAN EN BENZER 250 MAÇIN REFERANS VERİSİ
- MS Dağılımı: MS 1 %{istatistikler['MS']['Gercek_1_%']} (Büro: %{istatistikler['MS']['Buro_1_%']}) | MS X %{istatistikler['MS']['Gercek_X_%']} | MS 2 %{istatistikler['MS']['Gercek_2_%']}
- Gol Ortalaması: {istatistikler['Gol']['Ort_Toplam_Gol']} gol | 1.5 Üst: %{istatistikler['Gol']['MS_15_Ust_%']} | 2.5 Üst: %{istatistikler['Gol']['MS_25_Ust_%']} | 2.5 Alt: %{istatistikler['Gol']['MS_25_Alt_%']}
- İY/2Y & KG: İY 0.5 Üst %{istatistikler['IY_Gol']['IY_05_Ust_%']} | 2. Yarı 0.5 Üst %{istatistikler['IY_Gol']['IY2_05_Ust_%']} | KG Var %{istatistikler['KG']['KG_Var_%']}
- Korner / Kart Ortalaması: Korner {istatistikler['Korner'].get('Ort_Toplam_Korner', '-')} | Kart {istatistikler['Kart'].get('Ort_Toplam_Kart', '-')}
- Arşivdeki En Sık 2 Skor: {istatistikler['En_Sik_2_Skor']}

### İDDAA.COM AÇIK ÖZEL MARKETLER
{market_ozeti_str}

### GOOGLE ARAMA İLE YAPMAN GEREKEN CANLI ARAŞTIRMA
Web'de "{ev} {dep} {tarih}" maçını ara; güncel form, psikolojik durum, sakat/cezalı eksikler ve atmosferi bütünsel şekilde analiz et.

### ÇIKTI FORMATI (TAM OLARAK BU 10 BAŞLIĞI KULLAN)

### 📖 MAÇ HİKAYESİ & BÜTÜNSEL SENTEZ
[Güncel form, psikolojik faktörler, takım kalitesi/popülaritesi, sakatlıklar ve 235.813 maçlık tarihsel davranışı harmanlayarak maçın gerçek hikayesini doğal ve akıcı bir dille anlat.]

### 🛡️ BANKO TERCİHLER
- 1. Banko ([Bahis Türü]): ***[En sağlam tercih]*** — Oran: ***[X.XX]*** (İhtimal: %XX)
- 2. Banko ([Bahis Türü]): ***[1. Banko'dan yüksek oranlı rasyonel tercih]*** — Oran: ***[Y.YY]*** (İhtimal: %XX)
- 3. Banko ([Bahis Türü]): ***[2. Banko'dan yüksek oranlı değer tercihi]*** — Oran: ***[Z.ZZ]*** (İhtimal: %XX)
[Bu üç kademeli tercih zincirinin maç senaryosuna neden tam oturduğunu 2 net cümleyle özetle.]

### 💣 BEKLENEN SÜRPRİZ
Sürpriz Senaryo ([Bahis Türü]): ***[Yüksek oranlı mantıklı sürpriz tercih]*** — Oran: ***[Z.ZZ]*** (İhtimal: %XX)
[Maçta işler ters giderse veya sürpriz patlarsa bunun nasıl gerçekleşeceğini anlat.]

### 🎯 BEKLENEN EN YÜKSEK İHTİMALLİ 2 SKOR
- 1. En Olası Skor: ***[X - Y]*** (İhtimal: %XX)
- 2. En Olası Skor: ***[A - B]*** (İhtimal: %XX)
[Bu 2 skorun yukarıdaki banko tercihlerle neden uyumlu olduğunu 1 cümleyle açıkla.]

### 🏆 MS & İY/MS YORUMU
Nihai Tercih: ***[En mantıklı MS veya İY/MS tercihi]*** — Oran: ***[X.XX]*** (İhtimal: %XX)
[Taraf dengesi, iç/dış saha psikolojisi ve maç sonu senaryosu üzerine doğal yorum.]

### ⚽ GOL YORUMU
Nihai Tercih: ***[En mantıklı Gol Alt/Üst tercihi]*** — Oran: ***[X.XX]*** (İhtimal: %XX)
[İki takımın hücum/savunma temposu ve gol beklentisi üzerine doğal yorum.]

### ⏱️ İLK YARI / 2. YARI YORUMU
Nihai Tercih: ***[Ana gol yönüyle tutarlı en mantıklı devre tercihi]*** — Oran: ***[X.XX]*** (İhtimal: %XX)
[Maçın ilk yarı kontrollü mü yoksa tempolu mu başlayacağı, ikinci yarıda çözülüp çözülmeyeceği üzerine yorum.]

### 🤝 KG VAR / YOK YORUMU
Nihai Tercih: ***[KG Var veya KG Yok]*** — Oran: ***[X.XX]*** (İhtimal: %XX)
[İki takımın birbirine gol atma ihtimali üzerine gerçekçi yorum.]

### 🚩 KORNER YORUMU
Nihai Tercih: ***[Gerçekten değer varsa korner tercihi, yoksa en güvenli korner bandı]*** — Oran: ***[X.XX]*** (İhtimal: %XX)
[Kanat oyunu ve baskı temposu üzerinden kısa, rasyonel korner yorumu.]

### 🟨 KART YORUMU
Nihai Tercih: ***[Derbi/sertlik durumuna göre mantıklı kart tercihi]*** — Oran: ***[X.XX]*** (İhtimal: %XX)
[Maçın gerginliği ve hakem/sertlik beklentisi üzerine kısa, rasyonel kart yorumu.]
"""
    return _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.72)


def sansli_mac_oner(api_key, df_gecmis, df_ana_ligler, tum_marketler_fonksiyonu):
    if df_ana_ligler.empty:
        return None, "5 Büyük Lig + Türkiye Süper Lig bülteninde şu an aktif maç bulunamadı."

    aday_havuz = df_ana_ligler.head(25)
    secilen_row = aday_havuz.iloc[random.randint(0, len(aday_havuz) - 1)].to_dict()

    ozet, _ = benzer_maclari_analiz_et(
        df_gecmis,
        secilen_row["Oran_1"],
        secilen_row["Oran_X"],
        secilen_row["Oran_2"],
        ekstra_oranlar=secilen_row,
    )
    tum_marketler = tum_marketler_fonksiyonu(secilen_row.get("Kod", ""))

    acik_secenekler = []
    temel_harita = [
        ("Maç Sonucu 1", secilen_row.get("Oran_1")),
        ("Maç Sonucu X", secilen_row.get("Oran_X")),
        ("Maç Sonucu 2", secilen_row.get("Oran_2")),
        ("Çifte Şans 1-X", secilen_row.get("Oran_1X")),
        ("Çifte Şans X-2", secilen_row.get("Oran_X2")),
        ("Çifte Şans 1-2", secilen_row.get("Oran_12")),
        ("1.5 Gol Üst", secilen_row.get("Oran_Ust15")),
        ("2.5 Gol Üst", secilen_row.get("Oran_Ust25")),
        ("2.5 Gol Alt", secilen_row.get("Oran_Alt25")),
        ("3.5 Gol Üst", secilen_row.get("Oran_Ust35")),
        ("KG Var", secilen_row.get("Oran_KG_Var")),
        ("KG Yok", secilen_row.get("Oran_KG_Yok")),
        ("İY 0.5 Gol Üst", secilen_row.get("Oran_IY_Ust05")),
    ]
    for ad, od in temel_harita:
        if od is not None and pd.notna(od) and float(od) >= 1.25:
            acik_secenekler.append(f"{ad}: {float(od):.2f}")

    for m in tum_marketler[:30]:
        for sec_ad, od in m["Ham_Secenekler"]:
            if od >= 1.25:
                acik_secenekler.append(f"{m['Market']} -> {sec_ad}: {od:.2f}")

    prompt = f"""
Kullanıcı "Bugün Şanslı Hissediyorum" butonuna bastı!
Maç: {secilen_row['Mac_Adi']} ({secilen_row['Lig']} — {secilen_row['Tarih']} {secilen_row['Saat']})
Tarihsel Veri Özeti: MS 1 %{ozet['MS']['Gercek_1_%']} | MS X %{ozet['MS']['Gercek_X_%']} | MS 2 %{ozet['MS']['Gercek_2_%']} | 2.5 Üst %{ozet['Gol']['MS_25_Ust_%']} | KG Var %{ozet['KG']['KG_Var_%']}
İddaa'da Açık Olan (>= 1.25 Oranlı) Seçenekler:
{chr(10).join(acik_secenekler[:55])}

KURAL: Kesinlikle 1.25 altı oran önerme. Oyuncu bahsi önerme. Popüler, mantıklı ve kazanç ihtimali yüksek tek bir rasyonel tercih seç ve ***kalın ve italik*** yaz.
Çıktıyı tam olarak şu formatta yaz:
- Şanslı Tercih: ***[Seçilen Bahis]*** — Oran: ***[İddaa Oranı]***
- Tutma İhtimali: %[Tahmini İhtimal]
- Neden Bu Seçim? [Güncel form + psikolojik durum + tarihsel istatistik sentezini samimi, akıcı 3 cümlede anlat.]
"""
    yorum = _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.78)
    return secilen_row, yorum


def bolgesel_kuponlar_uret(api_key, df_gecmis, df_hedef_bulten, bolge_adi="5 Büyük Lig + Türkiye Süper Lig"):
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
    for _, row in df_hedef_bulten.head(85).iterrows():
        r1, rx, r2 = float(row["Oran_1"]), float(row["Oran_X"]), float(row["Oran_2"])
        dist = np.sqrt(
            (np.log(o1_arr) - np.log(r1)) ** 2
            + (np.log(ox_arr) - np.log(rx)) ** 2
            + (np.log(o2_arr) - np.log(r2)) ** 2
        )
        idx = np.argpartition(dist, MAKS_ORNEKLEM)[:MAKS_ORNEKLEM]

        ms_sub = ms_arr[idx]
        iy_sub = iy_arr[idx]
        kg_sub = kg_arr[idx]
        gol_sub = gol_arr[idx]

        ozet_adaylar.append({
            "Tarih": row["Tarih"],
            "Saat": row["Saat"],
            "Lig": row["Lig"],
            "Mac": row["Mac_Adi"],
            "MS_Oran": f"1:{r1} | X:{rx} | 2:{r2}",
            "1.5U": row.get("Oran_Ust15"),
            "2.5U": row.get("Oran_Ust25"),
            "2.5A": row.get("Oran_Alt25"),
            "KGV": row.get("Oran_KG_Var"),
            "1/X/2_%": f"%{(ms_sub=='H').mean()*100:.0f}/%{(ms_sub=='D').mean()*100:.0f}/%{(ms_sub=='A').mean()*100:.0f}",
            "U15_%": round((gol_sub >= 2).mean() * 100, 1),
            "U25_%": round((gol_sub >= 3).mean() * 100, 1),
            "KGV_%": round(kg_sub.mean() * 100, 1),
            "2/1_%": round(((iy_sub == "A") & (ms_sub == "H")).mean() * 100, 1),
            "1/2_%": round(((iy_sub == "H") & (ms_sub == "A")).mean() * 100, 1),
        })

    aday_df = pd.DataFrame(ozet_adaylar)

    prompt = f"""
Sen rasyonel düşünen usta bir kupon stratejistisin.
BÖLGE HAVUZU: {bolge_adi}
KESİN KURAL: Seçtiğin hiçbir maçın oranı 1.25'in altında OLAMAZ! Nihai maç tercihlerini ***kalın ve italik*** yaz. Popüler ve mantıklı maçları (MS 1, MS 2, KG Var, 2.5 Üst, Çifte Şans vb.) gerçek form ve psikolojik durumla sentezle.

Havuzdaki Aktif Maçlar:
{aday_df.to_string(index=False)}

GÖREVİN:
Google Arama ile seçeceğin takımların güncel durumunu doğrula ve bu havuzdan 3 FARKLI KUPON oluştur:

### 1️⃣ İDEAL KUPON (Yüksek Güvenli & Rasyonel — 3 Maç)
- Formu, kalitesi ve tarihsel verisi birbirini doğrulayan, en az 1.25 oranlı 3 sağlam seçim.

### 2️⃣ KOMBİNE / VALUE KUPON (Orta Risk & Yüksek Değer — 3-4 Maç)
- KG Var, 2.5 Üst, 2.5 Alt veya taraf/çifte şans kombinasyonlarından oluşan akıllı kupon.

### 3️⃣ BOMBA / SÜRPRİZ KUPON (2/1, 1/2, MSX & Yüksek Oran — 3 Maç)
- Geri dönüş (2/1 - 1/2) veya beraberlik/sürpriz galibiyet sinyali güçlü yüksek oranlı kupon.

Her maç için: Maç Adı, Saat, ***Tercih***, İddaa Oranı, Tutma İhtimali (%) ve insani, akıcı sentez gerekçesini yaz. Altına Tahmini Toplam Oran ekle.
"""
    return _gemini_calistir(api_key, prompt, web_arama=True, sicaklik=0.75)