
# Yapay Zeka Destekli Kurumsal RAG Bilgi Sistemi

## Proje Amacı

Bu projede kurum belgeleri üzerinde çalışan
Gemini API destekli bir RAG sistemi geliştirilmiştir.

Sistem, kullanıcının sorusunu belge içerisindeki
ilgili parçalarla karşılaştırarak cevap üretir.

## Kullanılan Teknolojiler

- Python 3.13
- Google Gemini API
- google-genai
- python-dotenv
- scikit-learn
- TF-IDF
- Cosine Similarity

## Sistem Nasıl Çalışır?

1. Kurum belgesi okunur.
2. Belge küçük parçalara ayrılır.
3. Kullanıcıdan soru alınır.
4. Benzerlik puanları hesaplanır.
5. En ilgili 3 parça seçilir.
6. Seçilen parçalar Gemini API'ye gönderilir.
7. Cevap ve kaynaklar ekranda gösterilir.
8. Soru ve cevap rag_log.txt dosyasına kaydedilir.

## Çalıştırma

Gerekli kütüphaneler yüklenir:

pip install google-genai python-dotenv scikit-learn

.env dosyasına Gemini API anahtarı eklenir.

Program şu komutla çalıştırılır:

python main.py

## Kullanılan Model

GEMINI_MODEL ortam değişkeninde tanımlanan Gemini modeli.

## Güvenlik

API anahtarı .env dosyasında tutulmaktadır.
API anahtarı kaynak kod içerisinde paylaşılmaz.
