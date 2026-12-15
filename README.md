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

## 📊 Deneysel Özet Karne (15.000 Gerçek Test Cümlesi — 320k Derlem)

Kayıp ve başarı metrikleri, değişmeyen sabit harflerin yarattığı sahte doğruluk şişmesini önlemek için **yalnızca aday harfler (`{c, g, i, o, s, u}`)** üzerinde ölçülmüştür *(toplam 1.420.554 temiz cümlelik havuzdan 320.000 cümle seçilmiş: 290.000 Eğitim / 15.000 Doğrulama / 15.000 Test)*:

| Model | Aday Harf (%) | Aday Harf F1 (%) | OOV Yeni/Eklemeli Kelime (%) | Doğal İkiz Kelimeler Dengeli (%) | Sağ-Bağlam Düellosu |
|---|---:|---:|---:|---:|---:|
| 1. Sözlük (Kelime Ezberi) | 97,52 | 96,59 | 47,25 | 50,00 | 14/28 (%50,0) |
| 2. Tek Yönlü LSTM | 94,42 | 92,43 | 78,92 | 66,28 | 14/28 (%50,0) |
| 3. Sabit Pencere (`±5` Harf) | 98,28 | 97,68 | 84,17 | 73,94 | 17/28 (%60,7) |
| **4. Çift Yönlü Bi-LSTM (Noktala)** | **99,64** | **99,52** | **94,04** | **91,12** | **21/28 (%75,0)** |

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
