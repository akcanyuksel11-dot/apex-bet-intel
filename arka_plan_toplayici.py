from bulten_cek import iddaa_bulten_getir

if __name__ == "__main__":
    df = iddaa_bulten_getir()
    if not df.empty:
        df.to_json("hazir_bulten.json", orient="records", date_format="iso", force_ascii=False)
        print(f"Basarili: {len(df)} mac hazir_bulten.json dosyasina kaydedildi.")