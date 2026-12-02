import os
import json
import re
from datetime import datetime, timezone, timedelta
import streamlit as st
import pandas as pd
from bulten_cek import iddaa_bulten_getir

try:
    from bulten_cek import mac_detay_marketleri_getir, GUN_ISIMLERI, KOLONLAR
except ImportError:
    GUN_ISIMLERI = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
    KOLONLAR = [
        "Kod", "Iddaa_ID", "Mac_Zamani", "Tarih", "Gun_Adi", "Saat",
        "Lig", "Bes_Buyuk_TR", "Ev", "Dep", "Mac_Adi",
        "Oran_1", "Oran_X", "Oran_2", "Oran_Ust25", "Oran_Acik", "Nesine_Marketler",
    ]
    def mac_detay_marketleri_getir(mac_bilgisi):
        m = mac_bilgisi.get("Nesine_Marketler") if isinstance(mac_bilgisi, dict) else {}
        return {k: round(float(v), 2) for k, v in m.items() if float(v) >= 1.25} if isinstance(m, dict) else {}

from istatistik_motoru import takim_normalize
from veri_guncelleyici import havuzu_guncelle_ve_birlestir
from analiz_motoru import (
    veritabani_yukle,
    benzer_maclari_analiz_et,
    gunun_bankolarini_tara,
    gunun_geri_donus_radari,
    gemini_mac_analizi,
    sansli_mac_oner,
    bolgesel_kuponlar_uret,
)

KULLANICILAR = {"akcan": "1234", "arkadas1": "mac2026", "arkadas2": "analiz2026"}
AYAR_DOSYASI = "ayarlar.json"
HAZIR_BULTEN_DOSYASI = "hazir_bulten.json"
TR_TZ = timezone(timedelta(hours=3))

st.set_page_config(page_title="APEX BET-INTEL | VIP Maç İstihbarat", page_icon="⚡", layout="wide")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');
html, body, [class*='css'] { font-family: 'Plus Jakarta Sans', sans-serif; }
#MainMenu, footer { visibility: hidden; }
[data-testid='stVerticalBlockBorderWrapper'] {
  background: linear-gradient(160deg, rgba(20,26,38,.96), rgba(13,17,26,.99));
  border: 1px solid rgba(56,189,248,.2) !important; border-radius: 14px !important; padding: 16px !important;
}
.giris-kutu { max-width: 440px; margin: 45px auto 20px; padding: 32px; background: #0f172a; border: 1px solid #38bdf8; border-radius: 18px; text-align: center; }
.mack-kart { background: linear-gradient(135deg, #0b132b, #1c2541); border: 1px solid #06b6d4; border-left: 6px solid #22d3ee; padding: 14px 18px; border-radius: 12px; margin-bottom: 14px; color: #e2e8f0; font-size: 13.5px; line-height: 1.65; }
.hikaye-kutu { background: linear-gradient(145deg, #0f172a, #172554); border: 1px solid #3b82f6; border-left: 7px solid #38bdf8; padding: 20px; border-radius: 14px; margin-bottom: 16px; line-height: 1.7; color: #f1f5f9; }
.banko-kutu { background: linear-gradient(135deg, #064e3b, #047857); border: 1px solid #10b981; border-left: 7px solid #34d399; padding: 18px; border-radius: 14px; color: #fff; height: 100%; }
.surpriz-kutu { background: linear-gradient(135deg, #4c1d95, #6d28d9); border: 1px solid #a855f7; border-left: 7px solid #f59e0b; padding: 18px; border-radius: 14px; color: #fff; height: 100%; }
.skor-kutu { background: linear-gradient(135deg, #0c4a6e, #0369a1); border: 1px solid #38bdf8; border-left: 7px solid #7dd3fc; padding: 18px; border-radius: 14px; color: #fff; height: 100%; }
.sansli-kart { background: linear-gradient(135deg, #1e1b4b, #312e81 50%, #065f46); border: 2px solid #34d399; padding: 20px; border-radius: 16px; color: #fff; margin: 14px 0 20px; }
.rozet-90 { background: #10b981; color: #fff; padding: 3px 10px; border-radius: 20px; font-weight: 800; font-size: 13px; display: inline-block; }
.rozet-80 { background: #0284c7; color: #fff; padding: 3px 10px; border-radius: 20px; font-weight: 800; font-size: 13px; display: inline-block; }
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
    metin = re.sub(r"\*\*\*(.+?)\*\*\*", r"<span style='font-weight:800;font-style:italic;color:#fde047;'>\1</span>", metin)
    metin = re.sub(r"\*\*(.+?)\*\*", r"<span style='font-weight:800;font-style:italic;color:#fff;'>\1</span>", metin)
    metin = re.sub(r"\*(.+?)\*", r"<i>\1</i>", metin).replace("*", "").replace("###", "").replace("##", "")
    return "".join(
        f"<div style='margin:6px 0;'>• {s.strip()[2:]}</div>" if s.strip().startswith("- ")
        else f"<div style='margin:6px 0;'>{s.strip()}</div>"
        for s in metin.splitlines() if s.strip()
    )


def md_temizle(metin):
    if not metin:
        return ""
    return re.sub(r"\*\*(.+?)\*\*", r"***\1***", re.sub(r"\*\*\*(.+?)\*\*\*", r"***\1***", metin))


if not st.session_state.get("giris_yapildi"):
    st.markdown("<div class='giris-kutu'><h2>⚡ APEX BET-INTEL</h2><p style='color:#94a3b8;'>İddaa Merkezi Resmi Oranlar (1.25+) • ESPN + İç/Dış Saha + Edge Motoru</p></div>", unsafe_allow_html=True)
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


@st.cache_data(show_spinner="Tarihsel veritabanı yükleniyor...")
def cached_veritabani(zorla_yenile=False):
    ana_df = veritabani_yukle("mac_veritabani.parquet")
    df_birlesik, eklenen = havuzu_guncelle_ve_birlestir(ana_df, zorla_yenile=zorla_yenile)
    if not df_birlesik.empty:
        if "Ev_Norm" not in df_birlesik.columns:
            df_birlesik["Ev_Norm"] = df_birlesik["Ev"].astype(str).map(takim_normalize)
        if "Dep_Norm" not in df_birlesik.columns:
            df_birlesik["Dep_Norm"] = df_birlesik["Dep"].astype(str).map(takim_normalize)
    return df_birlesik, eklenen


@st.cache_data(ttl=300, show_spinner="İddaa Merkezi resmi bülten çekiliyor...")
def cached_bulten(gun_anahtari):
    if os.path.exists(HAZIR_BULTEN_DOSYASI):
        try:
            yas_sn = datetime.now().timestamp() - os.path.getmtime(HAZIR_BULTEN_DOSYASI)
            if yas_sn < 10800:
                df_h = pd.read_json(HAZIR_BULTEN_DOSYASI, orient="records")
                if not df_h.empty and "Mac_Zamani" in df_h.columns:
                    df_h["Mac_Zamani"] = pd.to_datetime(df_h["Mac_Zamani"], errors="coerce")
                    return df_h
        except Exception:
            pass
    df_canli = iddaa_bulten_getir()
    if not df_canli.empty:
        try:
            df_canli.to_json(HAZIR_BULTEN_DOSYASI, orient="records", date_format="iso", force_ascii=False)
        except Exception:
            pass
    return df_canli


@st.cache_data(ttl=300, show_spinner="İddaa 1.25+ açık oranlar + ESPN + Havuz taranıyor...")
def cached_bankolar(df_g, df_b, min_y):
    return gunun_bankolarini_tara(df_g, df_b, min_yuzde=min_y)


@st.cache_data(ttl=300)
def cached_radar(df_g, df_b):
    return gunun_geri_donus_radari(df_g, df_b)


def haftalik_gunleri_olustur():
    bugun = simdi_tr().replace(hour=0, minute=0, second=0, microsecond=0)
    gunler = []
    for i in range(7):
        g = bugun + timedelta(days=i)
        t_str = g.strftime("%d.%m.%Y")
        kisa = g.strftime("%d.%m")
        if i == 0:
            etiket = f"📅 Bugün ({kisa})"
        elif i == 1:
            etiket = f"📅 Yarın ({kisa})"
        else:
            etiket = f"📅 {GUN_ISIMLERI[g.weekday()]} ({kisa})"
        gunler.append((t_str, etiket))
    return gunler


def aktif_maclar(df):
    if df is None or df.empty or "Mac_Zamani" not in df.columns:
        return pd.DataFrame(columns=KOLONLAR)
    d = df.copy()
    d["Mac_Zamani"] = pd.to_datetime(d["Mac_Zamani"], errors="coerce")
    if getattr(d["Mac_Zamani"].dt, "tz", None) is not None:
        d["Mac_Zamani"] = d["Mac_Zamani"].dt.tz_localize(None)
    return d[d["Mac_Zamani"] > simdi_tr()].sort_values("Mac_Zamani").reset_index(drop=True)


def bolumleri_ayir(metin):
    desenler = {
        "hikaye": r"###\s*📖\s*MAÇ HİKAYESİ.*",
        "banko": r"###\s*🛡️\s*BANKO TERCİH.*",
        "surpriz": r"###\s*💣\s*BEKLENEN TAKTİK.*",
        "skorlar": r"###\s*🎯\s*BEKLENEN EN YÜKSEK.*",
        "ms": r"###\s*🏆\s*TARAF\s*&\s*HANDİKAP.*",
        "gol": r"###\s*⚽\s*ALT/ÜST,\s*GOLLER.*",
        "iy": r"###\s*⏱️\s*DEVRE.*",
        "kg": r"###\s*🤝\s*KARŞILIKLI GOL.*",
        "korner": r"###\s*🚩\s*KORNER.*",
        "kart": r"###\s*🟨\s*OYUNCU PERFORMANSI.*",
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


def analiz_calistir(api_key, df_g, mac_b, nereden, not_txt="", gorseller=None):
    if "analiz_cache" not in st.session_state:
        st.session_state["analiz_cache"] = {}

    cache_anahtar = f"{mac_b.get('Mac_Adi')}|{mac_b.get('Tarih')}|{mac_b.get('Saat')}|{not_txt.strip()}"
    if not gorseller and cache_anahtar in st.session_state["analiz_cache"]:
        kayitli = st.session_state["analiz_cache"][cache_anahtar]
        st.session_state.update({
            "son_ozet": kayitli["ozet"],
            "son_benzer_df": kayitli["benzer_df"],
            "son_rapor": kayitli["rapor"],
            "son_mac_bilgisi": kayitli["mac_b"],
            "onceki_sayfa": nereden,
        })
        return

    mac_b = dict(mac_b)
    detay_m = mac_detay_marketleri_getir(mac_b)
    mac_b["Nesine_Marketler"] = detay_m or {}
    mac_b["Oran_1"] = detay_m.get("MS 1")
    mac_b["Oran_X"] = detay_m.get("MS 0")
    mac_b["Oran_2"] = detay_m.get("MS 2")
    mac_b["Oran_Ust25"] = detay_m.get("2.5 Gol Üst")

    ozet, benzer_df = benzer_maclari_analiz_et(
        df_g, mac_b.get("Oran_1"), mac_b.get("Oran_X"), mac_b.get("Oran_2"), ekstra_oranlar=mac_b
    )
    rapor_ham = gemini_mac_analizi(api_key, mac_b, ozet, gorsel_baytlari=gorseller, kullanici_notu=not_txt)
    rapor_bolumler = bolumleri_ayir(rapor_ham)

    if not gorseller and not rapor_ham.startswith("Analiz sırasında"):
        st.session_state["analiz_cache"][cache_anahtar] = {
            "ozet": ozet,
            "benzer_df": benzer_df,
            "rapor": rapor_bolumler,
            "mac_b": mac_b,
        }

    st.session_state.update({
        "son_ozet": ozet,
        "son_benzer_df": benzer_df,
        "son_rapor": rapor_bolumler,
        "son_mac_bilgisi": mac_b,
        "onceki_sayfa": nereden,
    })


MENULER = [
    "🏠 Haftalık Maç Programı (Bugün / Yarın)",
    "🔥 Bankolarım (Akıllı İddaa Tercihleri)",
    "📊 Maç Analiz Odası",
    "🏆 Günün Kuponları",
]
if st.session_state.get("nav_sayfa") not in MENULER:
    st.session_state["nav_sayfa"] = MENULER[0]
if "hedef_sayfa_gecis" in st.session_state:
    st.session_state["nav_sayfa"] = st.session_state.pop("hedef_sayfa_gecis")

bugun_anahtar = simdi_tr().strftime("%Y-%m-%d")
df_gecmis, eklenen_mac = cached_veritabani(False)
ham_bulten = cached_bulten(bugun_anahtar)
df_aktif = aktif_maclar(ham_bulten)
haftalik_gunler = haftalik_gunleri_olustur()

with st.sidebar:
    st.markdown("### ⚡ APEX BET-INTEL")
    st.caption(f"👤 **{st.session_state['aktif_kullanici']}** · 🕒 TSİ (UTC+3)")
    st.info(f"📚 Tam Havuz: **{len(df_gecmis):,}** maç (+{eklenen_mac:,} güncel)\n\n📡 Veri: **İddaa API (1.25+) + ESPN API** · Kilit: **Sıfır Sahte Oran**")
    sayfa = st.radio("📌 Menü", MENULER, key="nav_sayfa")
    st.divider()
    kayitli_key = api_key_yukle()
    api_key = st.text_input("Gemini API Anahtarı", value=kayitli_key, type="password")
    if api_key and api_key != kayitli_key:
        api_key_kaydet(api_key)
        st.success("Kaydedildi!")
    b_sol, b_sag = st.columns(2)
    if b_sol.button("🔄 Bülten Yenile", use_container_width=True):
        if os.path.exists(HAZIR_BULTEN_DOSYASI):
            try:
                os.remove(HAZIR_BULTEN_DOSYASI)
            except Exception:
                pass
        st.session_state.pop("analiz_cache", None)
        cached_bulten.clear()
        cached_bankolar.clear()
        cached_radar.clear()
        st.rerun()
    if b_sag.button("📥 Havuzu Güncelle", use_container_width=True):
        cached_veritabani.clear()
        cached_veritabani(True)
        st.rerun()
    if st.button("🚪 Çıkış Yap", use_container_width=True):
        st.session_state["giris_yapildi"] = False
        st.rerun()

if sayfa == MENULER[0]:
    u1, u2 = st.columns([2.4, 1.3])
    u1.title("🏠 Haftalık Maç Programı & 2/1-1/2 Radarı")
    u1.caption(f"⏱️ Türkiye Saati: **{simdi_tr().strftime('%d.%m.%Y %H:%M')}** · İddaa Merkezi Bülten: **{len(df_aktif)}** maç")
    with u2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🍀 Bugün Şanslı Hissediyorum!", type="primary", use_container_width=True):
            if not api_key:
                st.error("Sol menüden API Anahtarını gir!")
            elif df_aktif.empty:
                st.warning("Bülten henüz yüklenmedi.")
            else:
                bugun_t = haftalik_gunler[0][0]
                havuz = df_aktif[(df_aktif["Tarih"] == bugun_t) & (df_aktif["Bes_Buyuk_TR"] == True)].reset_index(drop=True)
                if havuz.empty:
                    havuz = df_aktif[df_aktif["Tarih"] == bugun_t].reset_index(drop=True)
                if havuz.empty:
                    havuz = df_aktif.copy()
                with st.spinner("İddaa 1.25+ resmi oranlar + ESPN + tüm havuz taranıyor..."):
                    sm, sy = sansli_mac_oner(api_key, df_gecmis, havuz)
                    if sm is None:
                        st.warning(sy)
                    else:
                        st.session_state.update({"sansli_mac": sm, "sansli_yorum": sy})

    if st.session_state.get("sansli_mac") and st.session_state.get("sansli_yorum"):
        sm = st.session_state["sansli_mac"]
        st.markdown(
            f"<div class='sansli-kart'><b>🍀 GÜNÜN ŞANSLI SEÇİMİ: {sm['Mac_Adi']} ({sm['Lig']} • {sm['Tarih']} {sm['Saat']})</b>"
            f"{html_formatla(st.session_state['sansli_yorum'])}</div>",
            unsafe_allow_html=True,
        )

    sol, sag = st.columns([2.25, 1.15])
    with sol:
        if df_aktif.empty:
            st.warning("Aktif maç bulunamadı. Sol menüdeki '🔄 Bülten Yenile' butonuna basabilirsin.")
        else:
            f_lig, f_ara, f_oran = st.columns([1.2, 1.4, 1.1])
            lig_kapsam = f_lig.radio(
                "Lig Filtresi:",
                ["🏆 5 Büyük + TR & UEFA", "🌍 Tüm Bülten"],
                index=1,
                horizontal=True,
                key="ana_lig_sec",
            )
            arama_txt = f_ara.text_input("🔎 Takım veya Lig Ara", placeholder="Örn: Galatasaray, Arsenal...", key="ana_ara")
            sadece_oranli = f_oran.checkbox("🟢 Sadece 1.25+ Oranı Açık Maçlar", value=False, key="ana_oran_filtre")

            baz_df = df_aktif[df_aktif["Bes_Buyuk_TR"] == True] if lig_kapsam.startswith("🏆") else df_aktif
            if sadece_oranli and "Oran_Acik" in baz_df.columns:
                baz_df = baz_df[baz_df["Oran_Acik"] == True]
            if arama_txt.strip():
                q = arama_txt.strip()
                baz_df = baz_df[
                    baz_df["Mac_Adi"].str.contains(q, case=False, na=False)
                    | baz_df["Lig"].str.contains(q, case=False, na=False)
                ]

            sekme_etiketleri = [
                f"{etiket} ({len(baz_df[baz_df['Tarih'] == t_str])})"
                for t_str, etiket in haftalik_gunler
            ]
            gun_sekmeleri = st.tabs(sekme_etiketleri)

            for g_idx, (t_str, etiket) in enumerate(haftalik_gunler):
                with gun_sekmeleri[g_idx]:
                    gun_df = baz_df[baz_df["Tarih"] == t_str].reset_index(drop=True)
                    if gun_df.empty:
                        st.info(f"**{etiket}** için seçili filtrede kalan maç bulunmuyor.")
                    else:
                        h1, h2, h3, h4 = st.columns([1.0, 2.1, 3.3, 1.3])
                        h1.markdown("**Saat (TSİ)**")
                        h2.markdown("**Lig**")
                        h3.markdown("**Karşılaşma**")
                        h4.markdown("**İşlem**")
                        st.markdown("---")
                        for idx, r in gun_df.iterrows():
                            c1, c2, c3, c4 = st.columns([1.0, 2.1, 3.3, 1.3])
                            c1.markdown(f"**⏰ {r['Saat']}**")
                            c2.markdown(f"<span style='color:#94a3b8;font-size:13px;'>{r['Lig']}</span>", unsafe_allow_html=True)
                            oran_rozet = "🟢" if r.get("Oran_Acik") else "⏳"
                            c3.markdown(f"{oran_rozet} **{r['Mac_Adi']}**")
                            if c4.button("⚡ İncele", key=f"inc_{g_idx}_{idx}_{r['Kod']}", use_container_width=True):
                                if not api_key:
                                    st.error("Sol menüden API Anahtarını gir!")
                                else:
                                    with st.spinner(f"{r['Mac_Adi']} analiz ediliyor..."):
                                        analiz_calistir(api_key, df_gecmis, r.to_dict(), MENULER[0])
                                    st.session_state["hedef_sayfa_gecis"] = MENULER[2]
                                    st.rerun()

    with sag:
        with st.container(border=True):
            st.markdown("### 🔄 Günün 2/1 & 1/2 Radarı")
            if df_aktif.empty:
                st.info("Bülten yüklendiğinde radar otomatik aktif olur.")
            else:
                radar_gun = st.selectbox(
                    "Gün Seçin:",
                    haftalik_gunler,
                    format_func=lambda x: x[1],
                    key="radar_gun_sec",
                )[0]
                r_df = df_aktif[df_aktif["Tarih"] == radar_gun].reset_index(drop=True)
                radar_sonuc = cached_radar(df_gecmis, r_df)
                if radar_sonuc.empty:
                    st.info("Bu gün için 1.25+ resmi oranlı radar verisi bulunamadı.")
                else:
                    for i, r in radar_sonuc.iterrows():
                        st.markdown(
                            f"**{i+1}. {r['Mac_Adi']}** (`{r['Saat']}`)\n\n"
                            f"<span style='color:#94a3b8;font-size:11px;'>{r['Lig']}</span>\n\n"
                            f"🎯 ***{r['Tercih']}*** — **%{r['Ihtimal_%']}** *(2/1: %{r['2/1_%']} | 1/2: %{r['1/2_%']})*",
                            unsafe_allow_html=True,
                        )
                        if st.button("Maça Git", key=f"rad_{radar_gun}_{i}", use_container_width=True):
                            if not api_key:
                                st.error("API anahtarı gir!")
                            else:
                                with st.spinner("Analiz ediliyor..."):
                                    analiz_calistir(api_key, df_gecmis, r_df.iloc[int(r["Row_Index"])].to_dict(), MENULER[0])
                                st.session_state["hedef_sayfa_gecis"] = MENULER[2]
                                st.rerun()
                        st.divider()

elif sayfa == MENULER[1]:
    st.title("🔥 Bankolarım — Pozitif Değerli (Edge) Ana Tercihler")
    st.caption(f"Kaynak: **İddaa Merkezi Resmi API (1.25 – 2.15) + ESPN + Tüm {len(df_gecmis):,} Maçlık Havuz** · Oran açılmamış maçlar otomatik elenir.")

    if df_aktif.empty:
        st.warning("Aktif maç bulunamadı.")
    else:
        b1, b2, b3 = st.columns([1.2, 1.0, 1.4])
        sec_gun_t = b1.selectbox("📅 Gün Seçin", haftalik_gunler, format_func=lambda x: x[1], key="banko_gun_s")[0]
        min_y = b2.slider("Min. Model İhtimali (%)", 65, 92, 70, key="banko_min_y")
        lig_f = b3.selectbox("Lig Kapsamı", ["🌍 Tüm Bülten", "🏆 5 Büyük Lig + Süper Lig & UEFA"], key="banko_lig_s")
        kat_f = st.multiselect(
            "İddaa Market Sekmesi Filtresi",
            ["Kombo", "Takım", "Alt/Üst", "Goller", "Taraf", "Devre", "Korner/Kart"],
            default=["Kombo", "Takım", "Alt/Üst", "Goller", "Taraf", "Devre", "Korner/Kart"],
        )

        g_df = df_aktif[df_aktif["Tarih"] == sec_gun_t].reset_index(drop=True)
        if lig_f.startswith("🏆"):
            g_df = g_df[g_df["Bes_Buyuk_TR"] == True].reset_index(drop=True)

        bdf = cached_bankolar(df_gecmis, g_df, float(min_y))
        if not bdf.empty:
            bdf = bdf[(bdf["Oran"] >= 1.25) & (bdf["Oran"] <= 2.15)].reset_index(drop=True)
        if not bdf.empty and kat_f:
            bdf = bdf[bdf["Kategori"].isin(kat_f)].reset_index(drop=True)

        if bdf.empty:
            st.info("Seçili gün ve filtrede İddaa'da 1.25+ oranı açılmış ve kriterlere uyan banko bulunamadı.")
        else:
            st.success(f"🎯 **{len(bdf)}** adet resmi İddaa oranlı (1.25 – 2.15) banko bulundu.")
            for idx, r in bdf.head(60).iterrows():
                with st.container(border=True):
                    c1, c2, c3, c4, c5 = st.columns([1.1, 2.6, 2.5, 1.5, 1.2])
                    c1.markdown(f"**⏰ {r['Saat']}**<br><span style='color:#94a3b8;font-size:12px;'>{r['Lig']}</span>", unsafe_allow_html=True)
                    c2.markdown(f"**{r['Mac_Adi']}**<br><span style='color:#38bdf8;font-size:12px;'>📊 {r.get('Mackolik_Ozet', '')}</span>", unsafe_allow_html=True)
                    c3.markdown(f"📌 ***{r['Banko_Tercih']}*** — Resmi Oran: **{r['Oran']:.2f}**<br>`{r['Kategori']}`", unsafe_allow_html=True)
                    rz = "rozet-90" if r["Ihtimal_%"] >= 82 else "rozet-80"
                    c4.markdown(f"<span class='{rz}'>%{r['Ihtimal_%']} ({r.get('Edge_%', 0):+.1f}% Edge)</span>", unsafe_allow_html=True)
                    if c5.button("🔍 İncele", key=f"bg_{sec_gun_t}_{idx}", use_container_width=True):
                        if not api_key:
                            st.error("API anahtarı gir!")
                        else:
                            with st.spinner("Derin analiz hazırlanıyor..."):
                                analiz_calistir(api_key, df_gecmis, g_df.iloc[int(r["Row_Index"])].to_dict(), MENULER[1])
                            st.session_state["hedef_sayfa_gecis"] = MENULER[2]
                            st.rerun()

elif sayfa == MENULER[2]:
    ust_geri, ust_baslik = st.columns([1.2, 4.5])
    with ust_geri:
        if st.button("⬅️ Geri Dön", type="secondary", use_container_width=True):
            st.session_state["hedef_sayfa_gecis"] = st.session_state.get("onceki_sayfa", MENULER[0])
            st.rerun()
    with ust_baslik:
        st.title("📊 Derin Maç Analiz Odası")

    with st.expander("✍️ Başka Bir Maç Seç veya Nesine / İddaa Görseli Yükle", expanded=("son_rapor" not in st.session_state)):
        kaynak = st.radio("Kaynak:", ["İddaa Bülteninden Seç", "Manuel Giriş"], horizontal=True)
        if kaynak == "İddaa Bülteninden Seç" and not df_aktif.empty:
            etk = [f"{'🟢' if r.get('Oran_Acik') else '⏳'} {r['Tarih']} ({r['Gun_Adi']}) {r['Saat']} | {r['Lig']} — {r['Mac_Adi']}" for _, r in df_aktif.iterrows()]
            sec_m = df_aktif.iloc[st.selectbox("Maç Seçin:", range(len(etk)), format_func=lambda i: etk[i])].to_dict()
        else:
            m1, m2, m3 = st.columns([2, 2, 1.5])
            ev_i = m1.text_input("Ev Sahibi", "Beşiktaş")
            dep_i = m2.text_input("Deplasman", "Galatasaray")
            lig_i = m3.text_input("Lig", "Türkiye Süper Lig")
            sec_m = {
                "Kod": "",
                "Tarih": simdi_tr().strftime("%d.%m.%Y"),
                "Saat": "20:00",
                "Lig": lig_i,
                "Ev": ev_i,
                "Dep": dep_i,
                "Mac_Adi": f"{ev_i} - {dep_i}",
            }

        yuklenen_gorseller = st.file_uploader(
            "📸 İddaa / Nesine Market Ekran Görüntüsü Yükle (İsteğe Bağlı)",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
        )
        not_i = st.text_input("Özel Not / Saha Dışı Bilgi (İsteğe bağlı)", placeholder="Örn: Deplasman takımı eksik kadroyla çıkıyor")
        if st.button("🚀 Bütünsel Analizi Başlat", type="primary", use_container_width=True):
            if not api_key:
                st.error("API anahtarı gir!")
            else:
                gorsel_paket = []
                if yuklenen_gorseller:
                    for dosya in yuklenen_gorseller:
                        gorsel_paket.append((dosya.type or "image/png", dosya.read()))
                with st.spinner("İddaa Resmi API + ESPN + İç/Dış Saha + Tüm Havuz sentezleniyor..."):
                    analiz_calistir(
                        api_key,
                        df_gecmis,
                        sec_m,
                        st.session_state.get("onceki_sayfa", MENULER[0]),
                        not_i,
                        gorseller=gorsel_paket if gorsel_paket else None,
                    )
                st.rerun()

    if "son_rapor" in st.session_state:
        rp, oz, mb = st.session_state["son_rapor"], st.session_state["son_ozet"], st.session_state["son_mac_bilgisi"]
        mk = oz.get("Mackolik") or {}
        acik_m_sayisi = len(oz.get("Acik_Marketler") or {})
        orneklem_n = oz.get("Orneklem_Sayisi", len(st.session_state["son_benzer_df"]))
        toplam_h = oz.get("Toplam_Havuz", len(df_gecmis))

        o1_g = f"{oz['Nesine_Oran_1']:.2f}" if oz.get("Nesine_Oran_1") else "Kapalı (<1.25)"
        ox_g = f"{oz['Nesine_Oran_X']:.2f}" if oz.get("Nesine_Oran_X") else "Kapalı (<1.25)"
        o2_g = f"{oz['Nesine_Oran_2']:.2f}" if oz.get("Nesine_Oran_2") else "Kapalı (<1.25)"
        ms_ozet_txt = (
            f"İddaa MS (1.25+): 1 (**{o1_g}**) · 0 (**{ox_g}**) · 2 (**{o2_g}**)"
            if acik_m_sayisi > 0
            else "İddaa Oran Durumu: **Henüz 1.25+ resmi oran açılmadı**"
        )

        st.markdown("---")
        st.header(f"⚽ {mb['Mac_Adi']}")
        st.caption(
            f"🏆 {mb.get('Lig', '')} | 📅 {mb.get('Tarih', '')} · ⏰ {mb.get('Saat', '')} (TSİ) | "
            f"{ms_ozet_txt} | Açık Market (1.25+): **{acik_m_sayisi}** | Eşleşen Havuz: **{orneklem_n:,}** / {toplam_h:,}"
        )

        karne_parcalari = [f"<b>📡 {mk.get('kaynak', 'CANLI KARNE')} (%55 Ağırlık):</b>"]
        if mk.get("ev_sira") or mk.get("dep_sira"):
            karne_parcalari.append(f"Sıra/Puan: <b>{mk.get('ev_sira') or '?'}. ({mk.get('ev_puan') or '?'}p)</b> vs <b>{mk.get('dep_sira') or '?'}. ({mk.get('dep_puan') or '?'}p)</b>")
        if mk.get("ev_form") or mk.get("dep_form"):
            karne_parcalari.append(f"Form: <b>{mk.get('ev_form') or '-'}</b> vs <b>{mk.get('dep_form') or '-'}</b>")
        karne_parcalari.append(
            f"İç/Dış Saha Ort: Ev <b>{mk.get('ev_atilan_ort')}</b> attı / <b>{mk.get('ev_yenilen_ort')}</b> yedi · "
            f"Dep <b>{mk.get('dep_atilan_ort')}</b> attı / <b>{mk.get('dep_yenilen_ort')}</b> yedi "
            f"(xG: <b>{mk.get('lambda_ev')} - {mk.get('lambda_dep')}</b>)"
        )
        karne_parcalari.append(f"Dinlenme: <b>{mk.get('yorgunluk_notu')}</b>")
        st.markdown(f"<div class='mack-kart'>{' &nbsp;|&nbsp; '.join(karne_parcalari)}</div>", unsafe_allow_html=True)

        st.markdown(
            f"<div class='hikaye-kutu'><b>📖 MAÇ HİKAYESİ & DETAYLI GEREKÇELENDİRME</b>{html_formatla(rp['hikaye'])}</div>",
            unsafe_allow_html=True,
        )

        b1 = oz.get("Kilitli_Banko_1")
        b2 = oz.get("Kilitli_Banko_2")
        k_skor = oz.get("Kilitli_Skorlar") or []

        kilit_satirlar = []
        if b1:
            kilit_satirlar.append(
                f"🔒 <b>1. Banko:</b> <span style='color:#fde047;font-weight:800;'>{b1['tercih']}</span> — Resmi Oran: <b>{b1['oran']:.2f}</b> (%{b1['ihtimal']} | Edge: {b1['edge']:+.1f}%)"
            )
        if b2:
            kilit_satirlar.append(
                f"🔒 <b>2. Banko:</b> <span style='color:#fde047;font-weight:800;'>{b2['tercih']}</span> — Resmi Oran: <b>{b2['oran']:.2f}</b> (%{b2['ihtimal']} | Edge: {b2['edge']:+.1f}%)"
            )
        if not kilit_satirlar:
            kilit_satirlar.append("⚠️ İddaa resmi bülteninde bu maç için henüz 1.25 – 2.15 bandında açık oran bulunmuyor (uydurma oran üretilmedi).")

        kilit_html = f"<div style='background:rgba(0,0,0,0.28);padding:10px;border-radius:10px;margin-bottom:8px;'>{'<br>'.join(kilit_satirlar)}</div>"

        skor_kilit_html = ""
        if len(k_skor) >= 2:
            skor_kilit_html = (
                f"<div style='background:rgba(0,0,0,0.28);padding:10px;border-radius:10px;margin-bottom:8px;'>"
                f"🔒 <b>1. Skor:</b> <span style='color:#fde047;font-weight:800;'>{k_skor[0][0]}</span> (%{k_skor[0][1]})<br>"
                f"🔒 <b>2. Skor:</b> <span style='color:#fde047;font-weight:800;'>{k_skor[1][0]}</span> (%{k_skor[1][1]})"
                f"</div>"
            )

        c_b, c_s, c_k = st.columns([1.45, 1.0, 1.0])
        c_b.markdown(
            f"<div class='banko-kutu'><b>🛡️ 1. & 2. BANKO TERCİHLER (RESMİ ORAN KİLİTLİ)</b>{kilit_html}{html_formatla(rp['banko'])}</div>",
            unsafe_allow_html=True,
        )
        c_s.markdown(
            f"<div class='surpriz-kutu'><b>💣 BEKLENEN TAKTİK SÜRPRİZ</b>{html_formatla(rp['surpriz'])}</div>",
            unsafe_allow_html=True,
        )
        c_k.markdown(
            f"<div class='skor-kutu'><b>🎯 BANKOYLA %100 UYUMLU 2 SKOR</b>{skor_kilit_html}{html_formatla(rp.get('skorlar', ''))}</div>",
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        g1, g2 = st.columns(2)
        with g1.container(border=True):
            st.markdown("#### 🏆 Taraf & Handikap")
            st.caption(f"Harmanlanmış -> MS1 %{oz['MS']['Gercek_1_%']} | MSX %{oz['MS']['Gercek_X_%']} | MS2 %{oz['MS']['Gercek_2_%']}")
            st.markdown(md_temizle(rp["ms"]))
        with g2.container(border=True):
            st.markdown(f"#### ⚽ Alt/Üst, Goller, Takım & Kombo (Beklenti: {oz['Gol']['Ort_Toplam_Gol']})")
            st.caption(f"Harmanlanmış -> 1.5Ü %{oz['Gol']['MS_15_Ust_%']} | 2.5Ü %{oz['Gol']['MS_25_Ust_%']} | Gol 2-3 %{oz['Gol']['Gol_2_3_%']}")
            st.markdown(md_temizle(rp["gol"]))

        g3, g4 = st.columns(2)
        with g3.container(border=True):
            st.markdown("#### ⏱️ Devre (İY / 2Y) & İY/MS")
            st.caption(f"Harmanlanmış -> İY 0.5Ü %{oz['IY_Gol']['IY_05_Ust_%']}")
            st.markdown(md_temizle(rp["iy"]))
        with g4.container(border=True):
            st.markdown("#### 🤝 Karşılıklı Gol & Özel Market")
            st.caption(f"Harmanlanmış -> KG Var %{oz['KG']['KG_Var_%']} | KG Yok %{oz['KG']['KG_Yok_%']}")
            st.markdown(md_temizle(rp["kg"]))

        g5, g6 = st.columns(2)
        with g5.container(border=True):
            st.markdown("#### 🚩 Korner / Kart & Oyun Baskısı")
            st.markdown(md_temizle(rp["korner"]))
        with g6.container(border=True):
            st.markdown("#### 🟨 Oyuncu Performansı & Golcü")
            st.markdown(md_temizle(rp["kart"]))

        benzer_tablo = st.session_state["son_benzer_df"]
        with st.expander(f"📊 Tam Havuz ({toplam_h:,} Maç) Taranarak Bulunan En Benzer {len(benzer_tablo):,} Maç (%40 Bileşen)"):
            st.dataframe(benzer_tablo, use_container_width=True, hide_index=True, height=440)

elif sayfa == MENULER[3]:
    st.title("🏆 Günün Kupon Merkezi")
    if df_aktif.empty:
        st.warning("Aktif maç bulunamadı.")
    else:
        sec_periyot = st.selectbox(
            "📅 Kupon Dönemi Seçin:",
            [("BUGUN", haftalik_gunler[0][1]), ("YARIN", haftalik_gunler[1][1]), ("HAFTA", "📆 Tüm Haftalık Program (7 Gün)")],
            format_func=lambda x: x[1],
        )[0]

        if sec_periyot == "BUGUN":
            periyot_df = df_aktif[df_aktif["Tarih"] == haftalik_gunler[0][0]].reset_index(drop=True)
        elif sec_periyot == "YARIN":
            periyot_df = df_aktif[df_aktif["Tarih"] == haftalik_gunler[1][0]].reset_index(drop=True)
        else:
            periyot_df = df_aktif.copy()

        kt1, kt2 = st.tabs(["🏆 5 Büyük Lig + Süper Lig & UEFA", "🌍 Tüm Bülten"])
        with kt1:
            ana_b = periyot_df[periyot_df["Bes_Buyuk_TR"] == True].reset_index(drop=True)
            st.info(f"Seçili dönemde **{len(ana_b)}** aktif maç bulunuyor (yalnızca 1.25+ resmi oranlı maçlar kupona alınır).")
            if st.button("⚡ 5 Büyük Lig + Süper Lig & UEFA Kuponlarını Oluştur", type="primary", use_container_width=True):
                if not api_key:
                    st.error("API anahtarı gir!")
                else:
                    with st.spinner("Resmi 1.25+ oranlı kuponlar hazırlanıyor..."):
                        st.session_state[f"kup_ana_{sec_periyot}"] = bolgesel_kuponlar_uret(
                            api_key, df_gecmis, ana_b, "5 Büyük Lig + Süper Lig & UEFA"
                        )
            if f"kup_ana_{sec_periyot}" in st.session_state:
                with st.container(border=True):
                    st.markdown(md_temizle(st.session_state[f"kup_ana_{sec_periyot}"]))

        with kt2:
            st.info(f"Seçili dönemde tüm bültenden **{len(periyot_df)}** aktif maç bulunuyor (yalnızca 1.25+ resmi oranlı maçlar kupona alınır).")
            if st.button("🌍 Tüm Bülten Kuponlarını Oluştur", type="primary", use_container_width=True):
                if not api_key:
                    st.error("API anahtarı gir!")
                else:
                    with st.spinner("Resmi 1.25+ oranlı kuponlar hazırlanıyor..."):
                        st.session_state[f"kup_dun_{sec_periyot}"] = bolgesel_kuponlar_uret(
                            api_key, df_gecmis, periyot_df, "Tüm Bülten"
                        )
            if f"kup_dun_{sec_periyot}" in st.session_state:
                with st.container(border=True):
                    st.markdown(md_temizle(st.session_state[f"kup_dun_{sec_periyot}"]))
