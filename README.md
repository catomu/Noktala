# ✍️ Noktala — Bağlam Duyarlı Türkçe Karakter Düzeltici (Bi-LSTM)

**Öğrenci:** Çağrı Şahinkaya — Kayseri Üniversitesi, Bilgisayar Mühendisliği  
**Ders:** Makine Öğrenmesine Giriş *(Özel Konu: LSTM — Long Short-Term Memory)*

İngilizce klavyeyle veya hızlı yazışmada Türkçe karakterler (`ç, ğ, ı, İ, ö, ş, ü`) kullanılmadan yazılmış metinleri, cümlenin hem sol hem sağ bağlamını **Çift Yönlü Bi-LSTM** hücre hafızasıyla okuyarak doğru Türkçe harflere dönüştüren makine öğrenmesi projesi.

---

## 🚀 Hızlı Başlatma (Windows Tek Tık)

* **Sunum arayüzünü açmak için:** `baslat.bat` dosyasına çift tıklayın (veya terminalden `.venv\Scripts\streamlit run app.py`).
* **Arka plan sunucusunu kapatmak için:** `kapat.bat` dosyasına çift tıklayın.
* **Birim ve arayüz testlerini çalıştırmak için:**
  ```powershell
  .\.venv\Scripts\pytest -q
  ```
* **Modelleri RTX 4070 (CUDA) üzerinde sıfırdan eğitmek için:**
  ```powershell
  .\.venv\Scripts\python -u -m src.train_eval
  ```

---

## 📊 Deneysel Özet Karne (10.800 Gerçek Test Cümlesi)

Kayıp ve başarı metrikleri, değişmeyen sabit harflerin yarattığı sahte doğruluk şişmesini önlemek için **yalnızca aday harfler (`{c, g, i, o, s, u}`)** üzerinde ölçülmüştür:

| Model | Aday Harf (%) | Aday Harf F1 (%) | OOV Yeni/Eklemeli Kelime (%) | Doğal İkiz Kelimeler Dengeli (%) | Sağ-Bağlam Düellosu |
|---|---:|---:|---:|---:|---:|
| 1. Sözlük (Kelime Ezberi) | 96,01 | 94,41 | 45,99 | 50,00 | 14/28 (%50,0) |
| 2. Tek Yönlü LSTM | 93,71 | 91,42 | 78,99 | 61,11 | 14/28 (%50,0) |
| 3. Sabit Pencere (`±5` Harf) | 97,93 | 97,21 | 84,95 | 73,60 | 15/28 (%53,6) |
| **4. Çift Yönlü Bi-LSTM (Noktala)** | **99,39** | **99,18** | **94,06** | **82,86** | **21/28 (%75,0)** |

---

## 📁 Sade ve Modüler Proje Yapısı (< 900 Satır)

* `src/text_utils.py` — Türkçe `I/İ/ı/i` birebir dönüşüm tabloları, 1-to-1 maskeleme ve kirli veri hijyen filtresi.
* `src/data_loader.py` — UD Türkçe Ağaçbankaları (BOUN + IMST), Tatoeba ve Wikipedia veri hazırlama ve `DataLoader`.
* `src/lstm_models.py` — Sözlük, Sabit Pencere (`±5`), Tek Yönlü LSTM, Çift Yönlü Bi-LSTM ve Kelime Etkisi (`Word Occlusion`).
* `src/train_eval.py` — CUDA AMP eğitim döngüsü ve 3 dilimli bilimsel değerlendirme modülü.
* `app.py` — Canlı ikiz kelime düellosu, 4 model yan yana fark görünümü ve kelime etkisi grafikli Streamlit arayüzü.
* `tests/test_sanity.py` — Türkçe büyük/küçük harf, hijyen filtresi, model boyutları ve Streamlit arayüz doğrulama testleri.
* `ProjeRaporu.md` — Akademik Türkçe proje raporu.
* `SorularVeCevaplari.md` — Sözlü sunum soru-cevap ve savunma rehberi.
