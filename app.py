import os
import json
import re
from datetime import datetime, timezone, timedelta
import streamlit as st
import pandas as pd
from bulten_cek import nesine_bulten_getir, mac_tum_marketleri_getir
from analiz_motoru import (
    veritabani_yukle,
    benzer_maclari_analiz_et,
    gunun_bankolarini_tara,
    gunun_geri_donus_radari,
    gemini_mac_analizi,
    sansli_mac_oner,
    bolgesel_kuponlar_uret,
)

KULLANICILAR = {
    "akcan": "1234",
    "arkadas1": "mac2026",
    "arkadas2": "analiz2026",
}
AYAR_DOSYASI = "ayarlar.json"
TR_TZ = timezone(timedelta(hours=3))

st.set_page_config(
    page_title="APEX BET-INTEL | VIP Maç İstihbarat",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');
html, body, [class*='css'] { font-family: 'Plus Jakarta Sans', sans-serif; }
#MainMenu, footer { visibility: hidden; }
[data-testid='stVerticalBlockBorderWrapper'] {
  background: linear-gradient(160deg, rgba(20,26,38,.96), rgba(13,17,26,.99));
  border: 1px solid rgba(56,189,248,.2) !important;
  border-radius: 14px !important;
  padding: 16px !important;
}
.giris-kutu {
  max-width: 440px; margin: 45px auto 20px; padding: 32px;
  background: #0f172a; border: 1px solid #38bdf8; border-radius: 18px; text-align: center;
}
.hikaye-kutu {
  background: linear-gradient(145deg, #0f172a, #172554);
  border: 1px solid #3b82f6; border-left: 7px solid #38bdf8;
  padding: 20px; border-radius: 14px; margin-bottom: 16px; line-height: 1.7; color: #f1f5f9;
}
.banko-kutu {
  background: linear-gradient(135deg, #064e3b, #047857);
  border: 1px solid #10b981; border-left: 7px solid #34d399;
  padding: 18px; border-radius: 14px; color: #fff; height: 100%;
}
.surpriz-kutu {
  background: linear-gradient(135deg, #4c1d95, #6d28d9);
  border: 1px solid #a855f7; border-left: 7px solid #f59e0b;
  padding: 18px; border-radius: 14px; color: #fff; height: 100%;
}
.skor-kutu {
  background: linear-gradient(135deg, #0c4a6e, #0369a1);
  border: 1px solid #38bdf8; border-left: 7px solid #7dd3fc;
  padding: 18px; border-radius: 14px; color: #fff; height: 100%;
}
.sansli-kart {
  background: linear-gradient(135deg, #1e1b4b, #312e81 50%, #065f46);
  border: 2px solid #34d399; padding: 20px; border-radius: 16px; color: #fff; margin: 14px 0 20px;
}
.rozet-90 {
  background: #10b981; color: #fff; padding: 3px 10px;
  border-radius: 20px; font-weight: 800; font-size: 13px; display: inline-block;
}
.rozet-80 {
  background: #0284c7; color: #fff; padding: 3px 10px;
  border-radius: 20px; font-weight: 800; font-size: 13px; display: inline-block;
}
</style>""", unsafe_allow_html=True)


def simdi_tr():
    return datetime.now(TR_TZ).replace(tzinfo=None)


def api_key_yukle():
    try:
        if "GEMINI_API_KEY" in st.secrets and st.secrets["GEMINI_API_KEY"]:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    if os.path.exists(AYAR_DOSYASI):
        try:
            with open(AYAR_DOSYASI, "r", encoding="utf-8") as f:
                return json.load(f).get("api_key", "")
        except Exception:
            pass
    return ""


def api_key_kaydet(anahtar):
    try:
        with open(AYAR_DOSYASI, "w", encoding="utf-8") as f:
            json.dump({"api_key": anahtar.strip()}, f)
    except Exception:
        pass


def html_formatla(metin):
    if not metin:
        return ""
    metin = re.sub(
        r"\*\*\*(.+?)\*\*\*",
        r"<span style='font-weight:800;font-style:italic;color:#fde047;'>\1</span>",
        metin,
    )
    metin = re.sub(
        r"\*\*(.+?)\*\*",
        r"<span style='font-weight:800;font-style:italic;color:#fff;'>\1</span>",
        metin,
    )
    metin = re.sub(r"\*(.+?)\*", r"<i>\1</i>", metin).replace("*", "").replace("###", "").replace("##", "")
    return "".join(
        f"<div style='margin:6px 0;'>• {s.strip()[2:]}</div>"
        if s.strip().startswith("- ")
        else f"<div style='margin:6px 0;'>{s.strip()}</div>"
        for s in metin.splitlines()
        if s.strip()
    )


def md_temizle(metin):
    if not metin:
        return ""
    return re.sub(r"\*\*(.+?)\*\*", r"***\1***", re.sub(r"\*\*\*(.+?)\*\*\*", r"***\1***", metin))


if not st.session_state.get("giris_yapildi"):
    st.markdown(
        "<div class='giris-kutu'><h2>⚡ APEX BET-INTEL</h2>"
        "<p style='color:#94a3b8;'>235.813 Maçlık Veri Havuzu</p></div>",
        unsafe_allow_html=True,
    )
    _, orta, _ = st.columns([1.2, 1.3, 1.2])
    with orta.form("giris"):
        k_adi = st.text_input("Kullanıcı Adı")
        sifre = st.text_input("Şifre", type="password")
        if st.form_submit_button("Giriş Yap", type="primary", use_container_width=True):
            if KULLANICILAR.get(k_adi.strip()) == sifre:
                st.session_state.update({"giris_yapildi": True, "aktif_kullanici": k_adi.strip()})
                st.rerun()
            else:
                st.error("Kullanıcı adı veya şifre hatalı!")
    st.stop()


@st.cache_data(show_spinner="235.813 maçlık veritabanı yükleniyor...")
def cached_veritabani():
    return veritabani_yukle("mac_veritabani.parquet")


@st.cache_data(ttl=300, show_spinner="Canlı bülten çekiliyor...")
def cached_bulten():
    return nesine_bulten_getir()


@st.cache_data(ttl=300)
def cached_bankolar(df_g, df_b, min_y, min_o):
    return gunun_bankolarini_tara(df_g, df_b, min_yuzde=min_y, min_oran=min_o)


@st.cache_data(ttl=300)
def cached_radar(df_g, df_b):
    return gunun_geri_donus_radari(df_g, df_b)


def aktif_maclar(df):
    if df.empty:
        return df
    d = df.copy()
    if "Mac_Zamani" not in d.columns or d["Mac_Zamani"].isna().all():
        d["Mac_Zamani"] = pd.to_datetime(
            d["Tarih"].astype(str) + " " + d["Saat"].astype(str),
            format="%d.%m.%Y %H:%M",
            errors="coerce",
        )
    else:
        d["Mac_Zamani"] = pd.to_datetime(d["Mac_Zamani"], errors="coerce")
    return d[d["Mac_Zamani"] > simdi_tr()].sort_values("Mac_Zamani").reset_index(drop=True)


def bolumleri_ayir(metin):
    desenler = {
        "hikaye": r"###\s*📖\s*MAÇ HİKAYESİ.*",
        "banko": r"###\s*🛡️\s*BANKO TERCİH.*",
        "surpriz": r"###\s*💣\s*BEKLENEN SÜRPRİZ",
        "skorlar": r"###\s*🎯\s*BEKLENEN EN YÜKSEK.*",
        "ms": r"###\s*🏆\s*MS\s*&\s*İY/MS.*",
        "gol": r"###\s*⚽\s*GOL YORUMU",
        "iy": r"###\s*⏱️\s*İLK YARI.*",
        "kg": r"###\s*🤝\s*KG VAR.*",
        "korner": r"###\s*🚩\s*KORNER YORUMU",
        "kart": r"###\s*🟨\s*KART YORUMU",
    }
    konumlar = sorted([(m.start(), m.end(), k) for k, p in desenler.items() if (m := re.search(p, metin, re.I))])
    sonuc = {k: "" for k in desenler}
    if not konumlar:
        sonuc["hikaye"] = metin
        return sonuc
    for i, (_, bas, k) in enumerate(konumlar):
        son = konumlar[i + 1][0] if i + 1 < len(konumlar) else len(metin)
        sonuc[k] = metin[bas:son].strip()
    return sonuc


def analiz_calistir(api_key, df_g, mac_b, not_txt=""):
    ozet, benzer_df = benzer_maclari_analiz_et(
        df_g, mac_b["Oran_1"], mac_b["Oran_X"], mac_b["Oran_2"], ekstra_oranlar=mac_b
    )
    marketler = mac_tum_marketleri_getir(mac_b.get("Kod", ""))
    rapor = gemini_mac_analizi(api_key, mac_b, ozet, marketler, not_txt)
    st.session_state.update({
        "son_ozet": ozet,
        "son_benzer_df": benzer_df,
        "son_tum_marketler": marketler,
        "son_rapor": bolumleri_ayir(rapor),
        "son_mac_bilgisi": mac_b,
    })


MENULER = [
    "🏠 Ana Sayfa (Bülten & 2/1-1/2 Radarı)",
    "🔥 Bankolarım (%80 - %99 | Min 1.25)",
    "📊 Maç Analiz Odası (Bento)",
    "🏆 Günün Kuponları",
]
if st.session_state.get("nav_sayfa") not in MENULER:
    st.session_state["nav_sayfa"] = MENULER[0]
if "hedef_sayfa_gecis" in st.session_state:
    st.session_state["nav_sayfa"] = st.session_state.pop("hedef_sayfa_gecis")

with st.sidebar:
    st.markdown("### ⚡ APEX BET-INTEL")
    st.caption(f"👤 **{st.session_state['aktif_kullanici']}** · 🚀 250 Benzer Maç")
    sayfa = st.radio("📌 Menü", MENULER, key="nav_sayfa")
    st.divider()
    kayitli_key = api_key_yukle()
    api_key = st.text_input("Gemini API Anahtarı", value=kayitli_key, type="password")
    if api_key and api_key != kayitli_key:
        api_key_kaydet(api_key)
        st.success("Kaydedildi!")
    b_sol, b_sag = st.columns(2)
    if b_sol.button("🔄 Yenile", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    if b_sag.button("🚪 Çıkış", use_container_width=True):
        st.session_state["giris_yapildi"] = False
        st.rerun()

df_gecmis = cached_veritabani()
df_aktif = aktif_maclar(cached_bulten())

# 1. ANA SAYFA
if sayfa == MENULER[0]:
    bugun_str = simdi_tr().strftime("%d.%m.%Y")
    u1, u2 = st.columns([2.4, 1.3])
    u1.title("🏠 Canlı Bülten & 2/1-1/2 Radarı")
    u1.caption(f"⏱️ {simdi_tr().strftime('%d.%m.%Y %H:%M')} · Aktif maç: **{len(df_aktif)}**")
    with u2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🍀 Bugün Şanslı Hissediyorum!", type="primary", use_container_width=True):
            if not api_key:
                st.error("Sol menüden API Anahtarını gir!")
            else:
                ana_df = df_aktif[df_aktif["Bes_Buyuk_TR"] == True].reset_index(drop=True)
                with st.spinner("5 Büyük Lig & Süper Lig taranıyor..."):
                    sm, sy = sansli_mac_oner(api_key, df_gecmis, ana_df, mac_tum_marketleri_getir)
                    st.session_state.update({"sansli_mac": sm, "sansli_yorum": sy})

    if st.session_state.get("sansli_mac") and st.session_state.get("sansli_yorum"):
        sm = st.session_state["sansli_mac"]
        st.markdown(
            f"<div class='sansli-kart'><b>🍀 GÜNÜN ŞANSLI SEÇİMİ: {sm['Mac_Adi']} ({sm['Lig']} • {sm['Saat']})</b>"
            f"{html_formatla(st.session_state['sansli_yorum'])}</div>",
            unsafe_allow_html=True,
        )

    sol, sag = st.columns([2.25, 1.15])
    with sol:
        if df_aktif.empty:
            st.warning("Aktif bülten bulunamadı.")
        else:
            t1, t2 = st.tabs([
                f"🌍 Tümü ({len(df_aktif)})",
                f"🏆 5 Büyük Lig + Süper Lig ({int(df_aktif['Bes_Buyuk_TR'].sum())})",
            ])

            def bulten_ciz(kaynak, onek):
                if kaynak.empty:
                    st.info("Aktif maç yok.")
                    return
                f1, f2, f3 = st.columns([1.2, 2, 1])
                gun = f1.selectbox("📅 Tarih", ["Tümü"] + list(dict.fromkeys(kaynak["Tarih"].tolist())), key=f"t_{onek}")
                ara = f2.text_input("🔎 Takım / Lig", key=f"a_{onek}")
                lim = f3.selectbox("📋 Satır", [30, 60, 120, 250], index=1, key=f"l_{onek}")
                lst = kaynak[kaynak["Tarih"] == gun] if gun != "Tümü" else kaynak
                if ara.strip():
                    lst = lst[
                        lst["Mac_Adi"].str.contains(ara, case=False, na=False)
                        | lst["Lig"].str.contains(ara, case=False, na=False)
                    ]
                h = st.columns([1.3, 3.0, 0.75, 0.75, 0.75, 0.75, 1.25])
                for col, bas in zip(h, ["**Saat**", "**Maç**", "**1**", "**X**", "**2**", "**2.5Ü**", "**Analiz**"]):
                    col.markdown(bas)
                for idx, r in lst.head(lim).iterrows():
                    c = st.columns([1.3, 3.0, 0.75, 0.75, 0.75, 0.75, 1.25])
                    c[0].markdown(
                        f"**{r['Saat']}** · `{r['Tarih'][:5]}`<br><span style='color:#94a3b8;font-size:11px;'>{r['Lig']}</span>",
                        unsafe_allow_html=True,
                    )
                    c[1].markdown(f"**{r['Mac_Adi']}**")
                    c[2].write(f"{r['Oran_1']:.2f}")
                    c[3].write(f"{r['Oran_X']:.2f}")
                    c[4].write(f"{r['Oran_2']:.2f}")
                    c[5].write(f"{r['Oran_Ust25']:.2f}" if pd.notna(r["Oran_Ust25"]) else "-")
                    if c[6].button("⚡ İncele", key=f"b_{onek}_{idx}_{r['Kod']}", use_container_width=True):
                        if not api_key:
                            st.error("API anahtarı gir!")
                        else:
                            with st.spinner(f"{r['Mac_Adi']} analiz ediliyor..."):
                                analiz_calistir(api_key, df_gecmis, r.to_dict())
                            st.session_state["hedef_sayfa_gecis"] = MENULER[2]
                            st.rerun()

            with t1:
                bulten_ciz(df_aktif, "tumu")
            with t2:
                bulten_ciz(df_aktif[df_aktif["Bes_Buyuk_TR"] == True].reset_index(drop=True), "ana")

    with sag:
        with st.container(border=True):
            st.markdown("### 🔄 Günün 2/1 & 1/2 Radarı")
            bugun_df = df_aktif[df_aktif["Tarih"] == bugun_str].reset_index(drop=True)
            if bugun_df.empty and not df_aktif.empty:
                bugun_df = df_aktif[df_aktif["Tarih"] == df_aktif["Tarih"].iloc[0]].reset_index(drop=True)
            radar_df = cached_radar(df_gecmis, bugun_df)
            for i, r in radar_df.iterrows():
                o_txt = f" · Oran: ***{r['Oran']:.2f}***" if pd.notna(r["Oran"]) and r["Oran"] else ""
                st.markdown(
                    f"**{i+1}. {r['Mac_Adi']}** (`{r['Saat']}`)<br>🎯 ***{r['Tercih']}*** — **%{r['Ihtimal_%']}**{o_txt}",
                    unsafe_allow_html=True,
                )
                if st.button("Maça Git", key=f"rad_{i}", use_container_width=True):
                    if not api_key:
                        st.error("API anahtarı gir!")
                    else:
                        with st.spinner("Analiz ediliyor..."):
                            analiz_calistir(api_key, df_gecmis, bugun_df.iloc[int(r["Row_Index"])].to_dict())
                        st.session_state["hedef_sayfa_gecis"] = MENULER[2]
                        st.rerun()
                st.divider()

# 2. BANKOLARIM
elif sayfa == MENULER[1]:
    st.title("🔥 Bankolarım — Yüksek İhtimalli Fırsatlar")
    if df_aktif.empty:
        st.warning("Aktif maç yok.")
    else:
        b1, b2, b3, b4 = st.columns([1, 1, 1, 1.4])
        gun = b1.selectbox("📅 Gün", list(dict.fromkeys(df_aktif["Tarih"].tolist())))
        min_y = b2.slider("Min. İhtimal (%)", 80, 95, 80)
        min_o = b3.number_input("Min. Oran", 1.25, 5.0, 1.25, 0.05)
        lig_f = b4.selectbox("Lig", ["Tümü", "5 Büyük Lig + Süper Lig"])
        kat_f = st.multiselect(
            "Tür",
            ["Taraf", "Çifte Şans", "Gol Alt/Üst", "KG Var/Yok", "İlk Yarı"],
            default=["Taraf", "Çifte Şans", "Gol Alt/Üst", "KG Var/Yok", "İlk Yarı"],
        )

        g_df = df_aktif[df_aktif["Tarih"] == gun].reset_index(drop=True)
        if lig_f == "5 Büyük Lig + Süper Lig":
            g_df = g_df[g_df["Bes_Buyuk_TR"] == True].reset_index(drop=True)
        bdf = cached_bankolar(df_gecmis, g_df, float(min_y), float(min_o))
        if not bdf.empty and kat_f:
            bdf = bdf[bdf["Kategori"].isin(kat_f)].reset_index(drop=True)

        if bdf.empty:
            st.info("Kriterlere uygun banko bulunamadı.")
        else:
            st.success(f"🎯 **{len(bdf)}** adet banko fırsat listelendi.")
            for idx, r in bdf.head(60).iterrows():
                with st.container(border=True):
                    c1, c2, c3, c4, c5 = st.columns([1.2, 2.7, 2.3, 1.6, 1.2])
                    c1.markdown(
                        f"**⏰ {r['Saat']}**<br><span style='color:#94a3b8;font-size:12px;'>{r['Lig']}</span>",
                        unsafe_allow_html=True,
                    )
                    c2.markdown(
                        f"**{r['Mac_Adi']}**<br><span style='color:#94a3b8;font-size:12px;'>{r['MS_Oranlar']}</span>",
                        unsafe_allow_html=True,
                    )
                    c3.markdown(
                        f"📌 ***{r['Banko_Tercih']}***<br>`{r['Kategori']}` · Oran: ***{r['Iddaa_Orani']:.2f}***",
                        unsafe_allow_html=True,
                    )
                    rz = "rozet-90" if r["Ihtimal_%"] >= 90 else "rozet-80"
                    c4.markdown(
                        f"<span class='{rz}'>%{r['Ihtimal_%']} İhtimal</span><br>"
                        f"<span style='font-size:11px;color:#94a3b8;'>Büro: %{r['Buro_Ima_%']} | Value: {r['Value_Fark']:+.1f}%</span>",
                        unsafe_allow_html=True,
                    )
                    if c5.button("🔍 Analiz", key=f"bg_{idx}", use_container_width=True):
                        if not api_key:
                            st.error("API anahtarı gir!")
                        else:
                            with st.spinner("Analiz ediliyor..."):
                                analiz_calistir(api_key, df_gecmis, g_df.iloc[int(r["Row_Index"])].to_dict())
                            st.session_state["hedef_sayfa_gecis"] = MENULER[2]
                            st.rerun()

# 3. MAÇ ANALİZ ODASI
elif sayfa == MENULER[2]:
    st.title("📊 Derin Maç Analiz Odası")
    with st.expander("✍️ Başka Bir Maç Seç veya Manuel Oran Gir", expanded=("son_rapor" not in st.session_state)):
        kaynak = st.radio("Kaynak:", ["Aktif Bültenden Seç", "Manuel Giriş"], horizontal=True)
        if kaynak == "Aktif Bültenden Seç" and not df_aktif.empty:
            etk = [
                f"{r['Tarih']} {r['Saat']} | {r['Mac_Adi']} ({r['Oran_1']}/{r['Oran_X']}/{r['Oran_2']})"
                for _, r in df_aktif.iterrows()
            ]
            sec_m = df_aktif.iloc[st.selectbox("Maç:", range(len(etk)), format_func=lambda i: etk[i])].to_dict()
        else:
            m1, m2, m3 = st.columns([2, 2, 1.5])
            ev_i = m1.text_input("Ev", "Galatasaray")
            dep_i = m2.text_input("Deplasman", "Fenerbahçe")
            lig_i = m3.text_input("Lig", "Türkiye Süper Lig")
            o1, o2, o3, o4, o5 = st.columns(5)
            sec_m = {
                "Kod": "",
                "Tarih": simdi_tr().strftime("%d.%m.%Y"),
                "Saat": "20:00",
                "Lig": lig_i,
                "Ev": ev_i,
                "Dep": dep_i,
                "Mac_Adi": f"{ev_i} - {dep_i}",
                "Oran_1": o1.number_input("MS 1", 1.25, 50.0, 2.15, 0.05),
                "Oran_X": o2.number_input("MS X", 1.25, 50.0, 3.45, 0.05),
                "Oran_2": o3.number_input("MS 2", 1.25, 50.0, 3.05, 0.05),
                "Oran_Ust25": o4.number_input("2.5 Üst", 1.25, 20.0, 1.62, 0.05),
                "Oran_KG_Var": o5.number_input("KG Var", 1.25, 20.0, 1.52, 0.05),
            }
        not_i = st.text_input("Özel Not (İsteğe bağlı)")
        if st.button("🚀 Analizi Başlat", type="primary", use_container_width=True):
            if not api_key:
                st.error("API anahtarı gir!")
            else:
                with st.spinner("Bütünsel sentez yapılıyor..."):
                    analiz_calistir(api_key, df_gecmis, sec_m, not_i)
                st.rerun()

    if "son_rapor" in st.session_state:
        rp, oz, mb = st.session_state["son_rapor"], st.session_state["son_ozet"], st.session_state["son_mac_bilgisi"]
        st.header(f"⚽ {mb['Mac_Adi']}")
        st.caption(f"🏆 {mb.get('Lig', '')} | 📅 {mb.get('Tarih', '')} {mb.get('Saat', '')}")
        cols = st.columns(5)
        for c, k, v in zip(
            cols,
            ["MS 1", "MS X", "MS 2", "2.5 Üst", "KG Var"],
            [mb["Oran_1"], mb["Oran_X"], mb["Oran_2"], mb.get("Oran_Ust25") or "-", mb.get("Oran_KG_Var") or "-"],
        ):
            c.metric(k, f"{v}")

        st.markdown(
            f"<div class='hikaye-kutu'><b>📖 MAÇ HİKAYESİ & BÜTÜNSEL SENTEZ</b>{html_formatla(rp['hikaye'])}</div>",
            unsafe_allow_html=True,
        )
        c_b, c_s, c_k = st.columns([1.45, 1.0, 1.0])
        c_b.markdown(
            f"<div class='banko-kutu'><b>🛡️ 1. / 2. / 3. BANKO TERCİHLER</b>{html_formatla(rp['banko'])}</div>",
            unsafe_allow_html=True,
        )
        c_s.markdown(
            f"<div class='surpriz-kutu'><b>💣 BEKLENEN SÜRPRİZ</b>{html_formatla(rp['surpriz'])}</div>",
            unsafe_allow_html=True,
        )
        arsiv = " | ".join([f"{s} (%{p})" for s, p in oz.get("En_Sik_2_Skor", [])])
        c_k.markdown(
            f"<div class='skor-kutu'><b>🎯 EN YÜKSEK İHTİMALLİ 2 SKOR</b>{html_formatla(rp.get('skorlar', ''))}"
            f"<div style='font-size:12px;color:#bae6fd;'>Arşiv Top 2: {arsiv}</div></div>",
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        g1, g2 = st.columns(2)
        with g1.container(border=True):
            st.markdown("#### 🏆 MS & İY/MS")
            st.caption(f"MS1 %{oz['MS']['Gercek_1_%']} | MSX %{oz['MS']['Gercek_X_%']} | MS2 %{oz['MS']['Gercek_2_%']}")
            st.markdown(md_temizle(rp["ms"]))
        with g2.container(border=True):
            st.markdown(f"#### ⚽ Gol (Ort: {oz['Gol']['Ort_Toplam_Gol']})")
            st.caption(f"1.5Ü %{oz['Gol']['MS_15_Ust_%']} | 2.5Ü %{oz['Gol']['MS_25_Ust_%']} | 2.5A %{oz['Gol']['MS_25_Alt_%']}")
            st.markdown(md_temizle(rp["gol"]))

        g3, g4 = st.columns(2)
        with g3.container(border=True):
            st.markdown("#### ⏱️ İlk Yarı / 2. Yarı")
            st.markdown(md_temizle(rp["iy"]))
        with g4.container(border=True):
            st.markdown("#### 🤝 KG Var / Yok")
            st.caption(f"KG Var %{oz['KG']['KG_Var_%']} | KG Yok %{oz['KG']['KG_Yok_%']}")
            st.markdown(md_temizle(rp["kg"]))

        g5, g6 = st.columns(2)
        with g5.container(border=True):
            st.markdown(f"#### 🚩 Korner (Ort: {oz['Korner'].get('Ort_Toplam_Korner', '-')})")
            st.markdown(md_temizle(rp["korner"]))
        with g6.container(border=True):
            st.markdown(f"#### 🟨 Kart (Ort: {oz['Kart'].get('Ort_Toplam_Kart', '-')})")
            st.markdown(md_temizle(rp["kart"]))

        with st.expander("📊 Benzer Maçlar & Açık İddaa Marketleri"):
            st.dataframe(st.session_state["son_benzer_df"], use_container_width=True, hide_index=True)
            if st.session_state.get("son_tum_marketler"):
                st.dataframe(
                    pd.DataFrame(st.session_state["son_tum_marketler"])[["Market", "Secenekler"]],
                    use_container_width=True,
                    hide_index=True,
                )

# 4. GÜNÜN KUPONLARI
elif sayfa == MENULER[3]:
    st.title("🏆 Günün Kupon Merkezi")
    if df_aktif.empty:
        st.warning("Aktif maç bulunamadı.")
    else:
        kt1, kt2 = st.tabs(["🏆 5 Büyük Lig + Süper Lig", "🌍 Tüm Dünya Bülteni"])
        with kt1:
            ana_b = df_aktif[df_aktif["Bes_Buyuk_TR"] == True].reset_index(drop=True)
            st.info(f"Havuzda **{len(ana_b)}** aktif maç var.")
            if st.button("⚡ 5 Büyük Lig + Süper Lig Kuponlarını Oluştur", type="primary", use_container_width=True):
                if not api_key:
                    st.error("API anahtarı gir!")
                else:
                    with st.spinner("Kuponlar oluşturuluyor..."):
                        st.session_state["kup_ana"] = bolgesel_kuponlar_uret(
                            api_key, df_gecmis, ana_b, "5 Büyük Lig + Türkiye Süper Lig"
                        )
            if "kup_ana" in st.session_state:
                with st.container(border=True):
                    st.markdown(md_temizle(st.session_state["kup_ana"]))
        with kt2:
            st.info(f"Havuzda **{len(df_aktif)}** aktif maç var.")
            if st.button("🌍 Tüm Dünya Kuponlarını Oluştur", type="primary", use_container_width=True):
                if not api_key:
                    st.error("API anahtarı gir!")
                else:
                    with st.spinner("Kuponlar oluşturuluyor..."):
                        st.session_state["kup_dun"] = bolgesel_kuponlar_uret(
                            api_key, df_gecmis, df_aktif, "Tüm Dünya Bülteni"
                        )
            if "kup_dun" in st.session_state:
                with st.container(border=True):
                    st.markdown(md_temizle(st.session_state["kup_dun"]))

# === SON ===