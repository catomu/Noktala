# ✍️ Noktala — Bağlam Duyarlı Türkçe Karakter Düzeltici (Bi-LSTM)

**Öğrenci:** Çağrı Şahinkaya — Kayseri Üniversitesi, Bilgisayar Mühendisliği  
**Ders:** Makine Öğrenmesine Giriş *(Özel Konu: LSTM — Long Short-Term Memory)*

İngilizce klavyeyle veya hızlı yazışmada Türkçe karakterler (`ç, ğ, ı, İ, ö, ş, ü`) eksik/yanlış yazılmış metinleri, cümlenin hem sol hem sağ bağlamını **Çift Yönlü Bi-LSTM** hücre hafızasıyla okuyarak doğru Türkçe harflere dönüştüren makine öğrenmesi projesi.

---

## 🚀 Hızlı Başlatma (Windows Tek Tık)

* **Sunum arayüzünü açmak için:** `baslat.bat` dosyasına çift tıklayın (veya `.venv\Scripts\streamlit run app.py`).
* **Arka plan sunucusunu kapatmak için:** `kapat.bat` dosyasına çift tıklayın.
* **Birim ve arayüz testlerini çalıştırmak için:** `.\.venv\Scripts\pytest -q`
* **Ana eğitimi RTX 4070 (CUDA) üzerinde çalıştırmak için:** `.\.venv\Scripts\python -u -m src.train_eval`
* **5 model ek bilimsel kıyaslama deneylerini çalıştırmak için:** `.\.venv\Scripts\python -u -m src.ek_deneyler`

---

## 📊 5 Model × Kapsamlı Deneysel Karne (`320.000` Derlem — `15.000` Ana Test + `6.798` Dış Üniversite UD)

Kayıp ve metrikler sahte doğruluk şişmesini önlemek için **yalnızca aday harfler (`{c, g, i, o, s, u}`)** üzerinde ölçülmüştür *(1.420.554 temiz cümlelik havuzdan 320.000 cümle seçilmiş: 290.000 Eğitim / 15.000 Doğrulama / 15.000 Test)*:

| Model | Parametre | Aday Harf (%) | F1 (%) | Tam Hatasız Cümle (%) | OOV Yeni Kelime (%) | Doğal İkizler (%) | Kör 100 Sağ-Bağlam | Dış UD (6.798 cümle) | Sıfır-Nokta FPR (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Sözlük (Ezber) | 247.496 | 97,52 | 96,59 | 68,61 | 47,25 | 50,00 | 50/100 | %94,09 *(C:%62,05)* | **0,92** |
| 2. Sabit Pencere (`±10`) | 148.193 | 98,75 | 98,32 | 77,83 | 87,03 | 75,95 | 63/100 | %97,51 *(C:%73,23)* | 2,26 |
| 3. Prof. Deniz Yüret | Hazır Kural | 98,72 | 98,28 | 79,11 | 89,29 | 60,82 | 51/100 | %98,82 *(C:%88,67)* | 0,99 |
| 4. Tek Yönlü LSTM (Eşit) | 2.234.661 | 94,64 | 92,73 | 32,05 | 79,44 | 67,51 | 48/100 | %91,04 *(C:%29,89)* | 6,36 |
| **5. Çift Yönlü Bi-LSTM** | **2.240.129** | **99,64** | **99,52** | **93,27** | **94,04** | **91,12** | **78/100** | **%99,08 *(C:%90,28)*** | 1,41 |

---

## 📁 Proje Dosya Yapısı

* `src/text_utils.py` — Türkçe `I/İ/ı/i` birebir dönüşüm tabloları, 1-to-1 maskeleme ve 5 kurallı veri hijyen filtresi.
* `src/data_loader.py` — UD Türkçe Ağaçbankaları (BOUN + IMST), Tatoeba ve Wikipedia veri hazırlama ve `DataLoader`.
* `src/lstm_models.py` — Sözlük, Sabit Pencere (`±10`), Deniz Yüret (`YuretDeasciifier`), Tek Yönlü LSTM (`2,23M`), Bi-LSTM (`2,24M`) ve Kelime Etkisi (`Word Occlusion`).
* `src/train_eval.py` — CUDA AMP eğitim döngüsü ve temel değerlendirme modülü.
* `src/ek_deneyler.py` — 5 model kapsamlı kıyaslama, 100 kör sağ-bağlam testi, 400 cümle yanlış alarm kontrolü ve 6.798 dış üniversite UD sıfır-sızıntı testi.
* `app.py` — Emojisiz, DeepL tarzı 5 model yan yana karşılaştırmalı ve Karmaşıklık Matrisli Streamlit arayüzü.
* `tests/test_sanity.py` — Birim ve Streamlit arayüz doğrulama testleri (`pytest`).
* `ProjeRaporu.md` — Akademik Türkçe proje raporu.
* `SorularVeCevaplari.md` — Sözlü sunum soru-cevap ve savunma rehberi.
