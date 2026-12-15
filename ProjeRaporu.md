# Bağlam Duyarlı Türkçe Karakter Geri Kazanımı İçin Çift Yönlü Uzun Kısa Süreli Bellek (Bi-LSTM) Mimarisi: *Noktala*

**Öğrenci:** Çağrı Şahinkaya  
**Kurum:** Kayseri Üniversitesi, Mühendislik, Mimarlık ve Tasarım Fakültesi, Bilgisayar Mühendisliği Bölümü  
**Ders:** Makine Öğrenmesine Giriş — Dönem Projesi *(Özel Konu: LSTM — Long Short-Term Memory)*  
**Donanım Ortamı:** NVIDIA GeForce RTX 4070 Laptop GPU (CUDA 12.4, PyTorch 2.6 AMP)  
**Tarih:** Aralık 2026

---

## 1. Özet ve Problem Tanımı

İngilizce tuş dizilimine sahip klavyelerde veya hızlı dijital yazışmalarda Türkçe'ye özgü karakterlerin (`ç, ğ, ı, İ, ö, ş, ü`) ASCII karşılıklarıyla (`c, g, i, I, o, s, u`) yazılması Türkçe doğal dil işlemede yaygın bir bilgi kaybı problemidir. Bu çalışmada, noktasız (ASCII) veya kısmen Türkçe yazılmış cümleleri bağlamına göre doğru Türkçe karakterlere dönüştüren **Noktala** sistemi geliştirilmiştir.

Problem iki temel dilbilimsel nedenden ötürü sabit sözlüklerle çözülememektedir:
1. **Sondan Eklemeli Morfoloji (OOV — Eğitimde Görülmemiş Kelimeler):** Türkçe'de bir kök sözcükten yüzlerce çekimli biçim (`çözümleyemeyeceklermiş` vb.) türetilebildiği için sabit sözlükler yeni kelimelerde başarısız kalmaktadır.
2. **Bağlamsal İkiz Kelimeler (Belirsizlik):** Aynı ASCII yazılışa sahip fakat cümle içindeki bağlama göre farklı anlam ve Türkçe harf taşıyan kelimeler (`oldu/öldü`, `acı/açı`, `gol/göl`, `köy/koy`, `on/ön`, `üç/uç`, `duş/düş`, `taş/tas`, `yaş/yas`, `baş/bas`, `kaş/kas`, `sık/şık`, `diş/dış`, `don/dön` vb.) yalnızca cümle boyu bağlam hafızasıyla çözülebilir.

Giriş dizisi $X = (x_1, \dots, x_T)$ ile çıkış dizisi $Y = (y_1, \dots, y_T)$ aynı karakter uzunluğuna sahip olduğundan problem, harf yutma/kaydırma riski taşıyan üretici `Seq2Seq` yapıları yerine **Birebir Dizi Etiketleme (`1-to-1 Sequence Tagging`)** ve **Aday Harf İkili Sınıflandırması** olarak modellenmiştir.

---

## 2. Veri Derlemi, Ön İşleme ve Hijyen Mühendisliği

### 2.1. Açık Türkçe Veri Kaynakları
Eğitim havuzu için %100 insan yazımı dört açık kaynak birleştirilmiştir:
1. **Boğaziçi & ODTÜ-Sabancı Türkçe Ağaçbankaları (`UD_Turkish-BOUN` + `UD_Turkish-IMST`):** 15.396 ham cümle (**10.921** temiz).
2. **Tatoeba Resmi Türkçe Cümle Arşivi (`tatoeba.org`):** 400.000 ham günlük konuşma cümlesi.
3. **Türkçe Wikipedia Seçkisi (`Alaeddin/wikipedia-turkish`):** 250.000 ham Wikipedia paragrafı.
4. **Genel Türkçe Cümle Derlemi (`NumanKaanKaratas/turkish-sentences`):** 550.000 ham Türkçe cümle.

### 2.2. Veri Hijyen Filtresi ve ASCII Zehirlenmesini Önleme
İnternet metinlerindeki üşenilerek noktasız yazılmış kirli cümlelerin (`"cok guzel film"`) eğitim setini zehirlemesini önlemek için `src/text_utils.py` içinde beş sezgisel kural uygulanmıştır:
* Uzunluk (`20 <= len(text) <= 220` — GPU `padding` maliyetini sınırlar) ve en az 3 kelime şartı.
* URL, `ISBN`, `Kategori:`, `(İngilizce: ...)` şablonları ve Latin-Türkçe dışı alfabelerin elenmesi; şapkalı harflerin (`â→a, î→i, û→u`) standartlaştırılması.
* Büyük harf oranı `> %45` olan başlıkların elenmesi (`I/İ` bozukluklarını önler).
* Aday harflerdeki Türkçe karakter oranının `%15–%85` arasında olması ve en az 1 tane `ç, ğ, ö, ş, ü` içermesi (ASCII zehirlenme filtresi).
* ASCII karşılığına göre tam tekilleştirme (`seen_ascii` — veri sızıntısı önleme).

Temizlenen **1.420.554 tekil Türkçe cümlelik (18.358.699 kelime)** havuzdan ikiz kelime dengesi korunarak **320.000 cümle (4.170.807 kelime)** seçilmiş *(geriye 1.100.554 temiz cümle / 14.187.892 kelime kullanılmamış yedek bırakılmıştır)* ve model kurulumundan önce ayrılmıştır:
* **Eğitim (`train`):** `290.000` cümle (`247.496` tekil ASCII kelime)
* **Doğrulama (`val`):** `15.000` cümle
* **Test (`test`):** `15.000` cümle (`6.192` eğitimde hiç görülmemiş OOV aday kelime)

### 2.3. Sıfır-Sızıntılı Dış Üniversite Doğrulama Kaynağı
Tatoeba'daki benzer kalıp cümlelerin (`"Tom eve geldi / Tom okula gitti"`) test skorunu yapay şişirme ihtimalini tamamen ortadan kaldırmak için, eğitimde **tek bir satırı dahi kullanılmamış** üç ayrı resmi üniversite ağaçbankası (`UD_Turkish-FrameNet`, `UD_Turkish-Kenet`, `UD_Turkish-Atis`) indirilmiş, eğitimle 0 örtüşme doğrulanarak **6.798 cümlelik Kaynaklar Arası Test (Cross-Domain)** seti oluşturulmuştur.

### 2.4. Türkçe `I / İ / ı / i` Birebir Harf Koruması
Python'un standart `.lower()` metodu Türkçe `'İ'` karakterini iki Unicode bileşenine bölerek 1-to-1 hizayı bozar. Projede `str.maketrans` tabanlı **32 harflik birebir Türkçe dönüşüm tablosu** (`I ↔ ı`, `İ ↔ i`) kullanılmıştır.

---

## 3. Yöntem ve Karşılaştırılan 5 Model Ailesi

1. **Sözlük Yöntemi (`DictionaryDeasciifier`):** Eğitimdeki 247.496 tekil ASCII kelimenin en sık Türkçe yazılışını ezberleyen bağlamsız referans çıtası.
2. **Sabit Pencere (`FixedWindowModel`, `±10` Harf, `148.193` param):** `Conv1d(kernel_size=21, padding=10)` ile yalnızca sağ-sol 10 harfe bakan hafızasız yerel model.
3. **Prof. Dr. Deniz Yüret (`turkish-deasciifier`):** Literatürdeki en bilinen karar listesi tabanlı hazır Türkçe düzeltici (dış referans).
4. **Tek Yönlü LSTM (`CharLSTMModel(hidden_dim=420, bidirectional=False)`, `2.234.661` param):** Bi-LSTM ile **%99,76 eşit parametre kapasitesinde** kurulan, yalnızca soldan sağa okuyan kontrol modeli.
5. **Çift Yönlü Bi-LSTM (*Noktala*, `hidden_dim=256, num_layers=2, dropout=0.25`, `2.240.129` param):** İleri ($\overrightarrow{h}_t$) ve geri ($\overleftarrow{h}_t$) LSTM gizli durumlarını ($\mathbb{R}^{512}$) birleştiren ana modelimiz.

### Maskeli Kayıp Fonksiyonu ve Açıklanabilirlik
Kayıp (`BCEWithLogitsLoss`) ve tüm metrikler yalnızca aday harf kümesi $M = \{t \mid x_t \in \{c,g,i,o,s,u\}\}$ üzerinde hesaplanır. Karar açıklanabilirliği için ek parametre getirmeden diğer kelimeleri `<UNK>` ile maskeleyip güven düşüşünü ölçen **Kelime Etkisi (`Word Occlusion`)** uygulanmıştır.

---

## 4. Deneysel Bulgular

Tüm sinir ağı modelleri aynı `290k / 15k / 15k` ayrımı üzerinde **NVIDIA GeForce RTX 4070 Laptop GPU** kullanılarak `epochs=8`, `batch_size=384`, `AdamW(lr=2.5e-3, weight_decay=1e-4)`, `CosineAnnealingLR`, `AMP` karma hassasiyet ve en iyi `val_loss` ağırlık seçimiyle eğitilmiştir.

### 4.1. 5 Model × Kapsamlı Ana Test Karnesi (`15.000` Test Cümlesi, `384.820` Aday Harf)

| Model Ailesi | Parametre | Aday Harf (%) | Kesinlik / Duyarlılık / F1 (%) | Tam Hatasız Cümle (%) | OOV Yeni Kelime (6.192) | Doğal İkizler (Dengeli) | Doğal İlk-2-Kelime İkiz (314) | Kör 100 Sağ-Bağlam | Çıkarım (ms/cümle) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **1. Sözlük (Ezber)** | 247.496 | 97,52 | 99,24 / 94,07 / 96,59 | 68,61 | 47,25 | 50,00 | 50,00 | 50/100 | 0,019 |
| **2. Sabit Pencere (`±10`)** | 148.193 | 98,75 | 98,72 / 97,92 / 98,32 | 77,83 | 87,03 | 75,95 | 74,84 | 63/100 | 0,153 |
| **3. Prof. Deniz Yüret** | Hazır Kural | 98,72 | 98,24 / 98,32 / 98,28 | 79,11 | 89,29 | 60,82 | 52,89 | 51/100 | 0,508 |
| **4. Tek Yönlü LSTM (Eşit)** | **2.234.661** | 94,64 | 93,90 / 91,59 / 92,73 | **32,05** | 79,44 | 67,51 | 56,68 | 48/100 | 0,236 |
| **5. Çift Yönlü Bi-LSTM** | **2.240.129** | **99,64** | **99,50 / 99,54 / 99,52** | **93,27** | **94,04** | **91,12** | **90,19** | **78/100** | **0,236** |

* **Bi-LSTM Karmaşıklık Matrisi (15.000 test cümlesi / 384.820 aday harf):** `TP = 142.922`, `TN = 240.511`, `FP = 724`, `FN = 663`.
* **Bi-LSTM Doğrulama Kaybı:** Epoch 1 `0,0243` → **Epoch 6 `0,0130` (en iyi)** (Tek Yönlü 2,23M LSTM en iyi Val Loss: `0,1293`; Sabit Pencere ±10 en iyi Val Loss: `0,0363`).

### 4.2. Sıfır-Sızıntılı Dış Üniversite Testi ve 400 Cümlelik Filtre Eğilimi Kontrolü

| Model Ailesi | Dış Üniversite UD — Aday Harf (`6.798` cümle) | Dış Üniversite UD — Tam Hatasız Cümle | 200 Sıfır-Nokta Cümle — Yanlış Alarm (`FPR`, düşük=iyi) | 200 Sıfır-Nokta — Tam Hatasız Cümle | 200 Sadece-`ı` Cümle — Aday Harf | 200 Sadece-`ı` — Tam Hatasız Cümle |
|---|---:|---:|---:|---:|---:|---:|
| **1. Sözlük (Ezber)** | %94,09 | %62,05 | **%0,92** *(13 FP)* | %95,5 | %94,89 | %75,0 |
| **2. Sabit Pencere (`±10`)** | %97,51 | %73,23 | %2,26 *(32 FP)* | %90,0 | %98,54 | %90,0 |
| **3. Prof. Deniz Yüret** | %98,82 | %88,67 | %0,99 *(14 FP)* | **%95,5** | %98,42 | %92,5 |
| **4. Tek Yönlü LSTM (2,23M)** | %91,04 | %29,89 | %6,36 *(90 FP)* | %65,5 | %93,43 | %57,5 |
| **5. Çift Yönlü Bi-LSTM** | **%99,08** | **%90,28** | %1,41 *(20 FP)* | %94,0 | **%99,33** | **%96,5** |

### 4.3. Doğal İkiz Kelime Aileleri Bazında Bi-LSTM Dengeli Başarısı
Sözlük yönteminin tüm ailelerde tam `%50,00` aldığı test kümesinde Bi-LSTM'in dengeli makro başarıları: `sık/şık %96,54`, `on/ön %96,53`, `gol/göl %96,31`, `köy/koy %93,00`, `baş/bas %92,82`, `don/dön %92,82`, `duş/düş %91,80`, `oldu/öldü %91,77`, `üç/uç %89,42`, `kaş/kas %88,39`, `acı/açı %83,33`, `yaş/yas %80,77`.

---

## 5. Bilimsel Tartışma, Kapsam Sınırları ve Gelecek Çalışmalar

1. **Parametre Eşitliği Kanıtı (Boyut Değil, Çift Yönlülük Kazandırıyor):** Tek Yönlü LSTM'i Bi-LSTM ile birebir aynı kapasiteye (`2,23M` vs `2,24M` parametre) büyüttüğümüzde dahi aday harf doğruluğu `%94,64`, tam cümle doğruluğu ise yalnızca **`%32,05`** seviyesinde kalmıştır. Aynı kapasitedeki Bi-LSTM'in **`%99,64`** harf ve **`%93,27`** tam cümle başarısına ulaşması, Türkçe'de hem kelime içi sağ ünlü uyumunun (`öğrenciler`, `Sınavına`) hem cümle boyu sağ-bağlamın (`Ön sırada`, `Şık giyinmeyi`) yalnızca çift yönlü hücre hafızasıyla çözülebildiğini kesin olarak kanıtlar.
2. **Prof. Deniz Yüret ile Dürüst Kıyaslama:** Yüret'in karar listesi genel metinde (`%98,72`) ve özellikle hiç nokta gerektirmeyen 200 cümlede (`%0,99` FPR vs Bi-LSTM `%1,41` FPR) son derece güçlü ve muhafazakârdır. Ancak uzak bağlamlı ikiz kelimelerde (`%60,82` vs **`%91,12`**), doğal ilk-2-kelime sağ-bağlam ikizlerinde (`%52,89` vs **`%90,19`**), 100 kör sağ-bağlam testinde (`51/100` vs **`78/100`**) ve tam hatasız cümle oranında (`%79,11` vs **`%93,27`**) Bi-LSTM açık ara üstündür; üstelik RTX 4070 üzerinde cümle başına 2 kat daha hızlıdır (`0,236 ms` vs `0,508 ms`).
3. **Sıfır-Sızıntılı Genelleme & Filtre Kontrolü:** Eğitimde tek satırı görülmemiş 6.798 dış üniversite cümlesinde Bi-LSTM **`%99,08`** harf ve **`%90,28`** tam cümle başarısıyla liderliğini korumuştur (Tatoeba kalıp ezberi değil gerçek dil genellemesi). 400 cümlelik filtre kontrolünde ise sıfır-nokta yanlış alarmı `%1,41` ile çok düşük, sadece-`ı` cümle başarısı ise **`%99,33`** (#1) bulunmuştur.
4. **Bağımsız Karar Verme Sınırı (`oldüm` Melezi) ve Gelecek Çalışma (`Bi-LSTM + CRF`):** Son katman her harfte bağımsız `>= %50` eşiği uyguladığı için, mecazi `"heyecandan oldum resmen"` gibi kararsız ifadelerde `o` (`%37,24 < %50`) ve `u` (`%51,43 > %50`) bağımsız karar verip Türkçede olmayan `"oldüm"` melezini üretebilmektedir. Gelecek çalışma olarak Bi-LSTM tepesine **CRF (Conditional Random Field)** katmanı eklenerek kelime içi ünlü uyumu tutarlılığı garanti edilebilir.
5. **Yazım Hatası (Typo) ve Alan Sınırı:** Sistem 1-to-1 karakter geri kazandırıcı olduğundan harf ekleme/silme (`kaplumaga → kaplumağa`) yapmaz ve akademik/temiz derlemlerle eğitildiği için küfür/argo kapsam dışındadır.
