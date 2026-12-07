
# ============================================================
# YAPAY ZEKA DESTEKLI KURUMSAL RAG BILGI SISTEMI
# Proje: RAG Projesi
# ============================================================

import os
import re
from datetime import datetime

from dotenv import load_dotenv
from google import genai
from google.genai import types

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ------------------------------------------------------------
# 1. AYARLAR
# ------------------------------------------------------------

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

BELGE_DOSYASI = "kurum_belgesi.txt"
LOG_DOSYASI = "rag_log.txt"

MIN_BENZERLIK = 0.10
PARCA_SAYISI = 3


# ------------------------------------------------------------
# 2. BELGEYI PARCALAMA
# ------------------------------------------------------------

def belgeyi_parcala(metin, parca_boyutu=2):
    """
    Kurum belgesini anlamli kucuk parcalara ayirir.
    Her parca iki cumleden olusur.
    """

    cumleler = re.split(r'(?<=[.!?])\s+', metin.strip())

    parcalar = []

    for i in range(0, len(cumleler), parca_boyutu):
        parca = " ".join(cumleler[i:i + parca_boyutu])

        if parca.strip():
            parcalar.append(parca.strip())

    return parcalar


# ------------------------------------------------------------
# 3. KELIMELERE AYIRMA
# ------------------------------------------------------------

def kelimelere_ayir(metin):
    """
    Metni kucuk harfe cevirir, noktalama isaretlerini temizler
    ve kelimelere ayirir.
    """

    metin = metin.lower()

    kelimeler = re.findall(
        r'[a-zA-ZçğıöşüÇĞİÖŞÜ0-9]+',
        metin
    )

    return kelimeler


# ------------------------------------------------------------
# 4. BENZERLIK HESAPLAMA
# ------------------------------------------------------------

def benzerlik_hesapla(soru, parca):
    """
    TF-IDF ve Cosine Similarity kullanarak
    soru ile belge parcasi arasindaki benzerligi hesaplar.
    """

    try:
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            strip_accents="unicode"
        )

        matris = vectorizer.fit_transform([soru, parca])

        puan = cosine_similarity(
            matris[0:1],
            matris[1:2]
        )[0][0]

        return float(puan)

    except ValueError:
        return 0.0


# ------------------------------------------------------------
# 5. ILGILI PARCALARI GETIRME (RETRIEVAL)
# ------------------------------------------------------------

def ilgili_parcalari_getir(soru, parcalar):
    """
    Tum belge parcalarini puanlar.
    En ilgili en fazla 3 parcayi getirir.
    """

    sonuclar = []

    for i, parca in enumerate(parcalar):

        puan = benzerlik_hesapla(soru, parca)

        if puan >= MIN_BENZERLIK:

            sonuclar.append({
                "numara": i + 1,
                "metin": parca,
                "puan": puan
            })

    sonuclar.sort(
        key=lambda x: x["puan"],
        reverse=True
    )

    return sonuclar[:PARCA_SAYISI]


# ------------------------------------------------------------
# 6. GEMINI API ILE CEVAP URETME (GENERATION)
# ------------------------------------------------------------

def geminiye_sor(soru, ilgili_parcalar, client):
    """
    Yalnizca retrieval sonucunda bulunan parcalari
    Gemini modeline gonderir.
    """

    baglam = "\n\n".join(
        [
            f"Kaynak Parca {p['numara']}: {p['metin']}"
            for p in ilgili_parcalar
        ]
    )

    sistem_mesaji = """
    Sen bir kurum bilgi asistanisin.

    SADECE sana verilen kurum belgesi bilgilerini kullan.

    Kurum belgesinde bulunmayan bilgileri tahmin etme.
    Genel bilgilerini kullanarak cevap tamamlama.
    Yeni bilgi uretme.

    Eger sorunun cevabi verilen baglamda bulunmuyorsa
    aynen su cevabi ver:

    Bu bilgi kurum belgesinde bulunmamaktadir.

    Cevaplarini Turkce, kisa ve anlasilir yaz.
    """

    kullanici_mesaji = f"""
    KURUM BELGESINDEN BULUNAN KAYNAKLAR:

    {baglam}

    KULLANICI SORUSU:
    {soru}

    Yalnizca yukaridaki kaynaklara dayanarak cevap ver.
    """

    try:

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=kullanici_mesaji,
            config=types.GenerateContentConfig(
                system_instruction=sistem_mesaji,
                temperature=0
            )
        )

        if not response.text:
            return "Modelden bos cevap alindi."

        return response.text.strip()

    except Exception as hata:

        print("\nGemini API hatasi:", hata)

        return "Gemini API baglantisinda hata olustu."


# ------------------------------------------------------------
# 7. SORGUYU KAYDETME
# ------------------------------------------------------------

def sorguyu_kaydet(soru, cevap, kaynaklar):
    """
    Soru, cevap, tarih ve kullanilan kaynaklari
    rag_log.txt dosyasina kaydeder.
    """

    tarih = datetime.now().strftime(
        "%d.%m.%Y %H:%M:%S"
    )

    with open(
        LOG_DOSYASI,
        "a",
        encoding="utf-8"
    ) as dosya:

        dosya.write("\n" + "=" * 60 + "\n")

        dosya.write(f"Tarih: {tarih}\n")
        dosya.write(f"Soru: {soru}\n")
        dosya.write(f"Cevap: {cevap}\n")

        dosya.write("Kullanilan kaynaklar:\n")

        for kaynak in kaynaklar:

            dosya.write(
                f"Parca {kaynak['numara']} "
                f"- Benzerlik: {kaynak['puan']:.4f}\n"
            )

        dosya.write("=" * 60 + "\n")


# ------------------------------------------------------------
# 8. ANA RAG SISTEMI
# ------------------------------------------------------------

def rag_sistemi_calistir():

    print("\n" + "=" * 60)
    print("YAPAY ZEKA DESTEKLI KURUMSAL RAG BILGI SISTEMI")
    print("=" * 60)

    # API anahtarini kontrol et

    if not API_KEY:

        print("\nHATA: GEMINI_API_KEY bulunamadi.")
        print(".env dosyanizi kontrol edin.")
        return

    # Gemini istemcisini olustur

    try:

        client = genai.Client(api_key=API_KEY)

    except Exception as hata:

        print("Gemini istemcisi olusturulamadi:", hata)
        return

    # Kurum belgesini oku

    try:

        with open(
            BELGE_DOSYASI,
            "r",
            encoding="utf-8"
        ) as dosya:

            metin = dosya.read()

    except FileNotFoundError:

        print("Kurum belgesi bulunamadi!")
        client.close()
        return

    # Belgeyi parcalara ayir

    parcalar = belgeyi_parcala(metin)

    print("\nKurum belgesi basariyla yuklendi.")
    print("Toplam belge parcasi:", len(parcalar))

    print("\nSoru sormaya baslayabilirsiniz.")
    print("Cikmak icin q tusuna basin.")

    try:

        while True:

            print("\n" + "-" * 60)

            soru = input("\nSorunuz: ").strip()

            if soru.lower() == "q":
                print("\nRAG sistemi kapatiliyor.")
                break

            if not soru:
                print("Lutfen bir soru girin.")
                continue

            print("\n[1] Retrieval islemi baslatildi...")

            ilgili_parcalar = ilgili_parcalari_getir(
                soru,
                parcalar
            )

            print("\nBulunan kaynak parcasi sayisi:",
                  len(ilgili_parcalar))

            # Kaynaklari ekrana yazdir

            if not ilgili_parcalar:

                cevap = (
                    "Bu bilgi kurum belgesinde bulunmamaktadir."
                )

                print("\nCEVAP:")
                print(cevap)

                sorguyu_kaydet(
                    soru,
                    cevap,
                    ilgili_parcalar
                )

                continue

            for kaynak in ilgili_parcalar:

                print("\nKaynak Parca:",
                      kaynak["numara"])

                print("Benzerlik Puani:",
                      round(kaynak["puan"], 4))

                print("Icerik:",
                      kaynak["metin"])

            # Generation islemi

            print("\n[2] Gemini cevap uretiyor...")

            cevap = geminiye_sor(
                soru,
                ilgili_parcalar,
                client
            )

            print("\n" + "=" * 60)
            print("GEMINI TARAFINDAN URETILEN CEVAP")
            print("=" * 60)

            print(cevap)

            # Log kaydi

            sorguyu_kaydet(
                soru,
                cevap,
                ilgili_parcalar
            )

            print("\nSorgu rag_log.txt dosyasina kaydedildi.")

    except KeyboardInterrupt:

        print("\nProgram kullanici tarafindan durduruldu.")

    except Exception as hata:

        print("\nBeklenmeyen sistem hatasi:", hata)

    finally:

        client.close()


# ------------------------------------------------------------
# 9. PROGRAMI BASLAT
# ------------------------------------------------------------

if __name__ == "__main__":

    rag_sistemi_calistir()
