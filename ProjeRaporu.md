# Bağlam Duyarlı Türkçe Karakter Geri Kazanımı İçin Çift Yönlü Uzun Kısa Süreli Bellek (Bi-LSTM) Mimarisi: *Noktala*

**Öğrenci:** Çağrı Şahinkaya  
**Kurum:** Kayseri Üniversitesi, Mühendislik, Mimarlık ve Tasarım Fakültesi, Bilgisayar Mühendisliği Bölümü  
**Ders:** Makine Öğrenmesine Giriş — Dönem Projesi *(Özel Konu: LSTM — Long Short-Term Memory)*  
**Donanım Ortamı:** NVIDIA GeForce RTX 4070 Laptop GPU (CUDA 12.4, PyTorch 2.6 AMP)  
**Tarih:** Aralık 2026

---

## 1. Özet ve Problem Tanımı

İngilizce tuş dizilimine sahip klavyelerde veya hızlı dijital yazışmalarda Türkçe'ye özgü karakterlerin (`ç, ğ, ı, İ, ö, ş, ü`) ASCII karşılıklarıyla (`c, g, i, I, o, s, u`) yazılması Türkçe doğal dil işlemede yaygın bir bilgi kaybı problemidir. Bu çalışmada, noktasız (ASCII) veya kısmen Türkçe yazılmış cümleleri bağlamına göre doğru Türkçe karakterlere dönüştüren **Noktala** sistemi geliştirilmiştir.

Problem iki temel dilbilimsel nedenden ötürü basit kelime eşleme (sözlük) yöntemleriyle çözülememektedir:
1. **Sondan Eklemeli Morfoloji (OOV — Eğitimde Görülmemiş Kelimeler):** Türkçe'de bir kök sözcükten yüzlerce çekimli biçim (`çözümleyemeyeceklermiş` vb.) türetilebildiği için sabit sözlükler yeni türetilmiş kelimelerde başarısız kalmaktadır.
2. **Bağlamsal İkiz Kelimeler (Belirsizlik):** Aynı ASCII yazılışa sahip fakat cümle içindeki bağlama göre bambaşka anlamlar taşıyan çok sayıda kelime çifti bulunmaktadır:
   * `"Trafik kazasinda iki kisi oldu"` → **`öldü`** | `"Sinav sonuclari bugun belli oldu"` → **`oldu`**
   * `"Dik acisi doksan derecedir"` → **`açısı`** | `"Dis agrisi cok kotu aci veriyor"` → **`diş ... acı`**
   * `"Sicak bir dus alip uyudum"` → **`duş`** | `"Gece korkunc bir dus gordum"` → **`düş`**
   * `"Bir tas sicak corba ictim"` → **`tas`** | `"Suya yassi bir tas attim"` → **`taş`**
   * `"On sirada oturan uc ogrenci"` → **`Ön ... üç`** | `"On dakika icinde uc kismina dokundu"` → **`on ... uç`**

Giriş dizisi $X = (x_1, x_2, \dots, x_T)$ ile çıkış dizisi $Y = (y_1, y_2, \dots, y_T)$ aynı karakter uzunluğuna sahip olduğundan problem, harf yutma ve hiza kayması riski taşıyan üretici `Seq2Seq` yapıları yerine **Birebir Dizi Etiketleme (`1-to-1 Sequence Tagging`)** ve **Aday Harf İkili Sınıflandırması** olarak modellenmiştir.

---

## 2. Veri Derlemi, Ön İşleme ve Hijyen Mühendisliği

### 2.1. Açık Türkçe Veri Kaynakları
Modelin hem edebi/ansiklopedik dili hem de doğal günlük konuşma dilini öğrenebilmesi için %100 insan yazımı üç açık kaynak birleştirilmiştir:
1. **Universal Dependencies Türkçe Ağaçbankaları (`UD_Turkish-BOUN` ve `UD_Turkish-IMST`):** Dilbilimciler tarafından doğrulanmış gazete, roman, deneme ve günlük metin cümleleri (**10.921** temiz cümle).
2. **Tatoeba Türkçe Derlemi (`tatoeba.org`):** Günlük konuşma ve diyalog cümleleri.
3. **Türkçe Wikipedia Seçkisi ve Genel Türkçe Cümle Derlemi:** Ansiklopedik, bilimsel ve güncel Türkçe metinler.

### 2.2. Veri Hijyen Filtresi ve ASCII Zehirlenmesini Önleme
İnternet kaynaklı Türkçe metinlerde kullanıcıların üşenerek noktasız yazdığı cümlelerin (`"cok guzel bir filmdi"`) eğitim setine "doğru etiket" olarak sızması modeli doğrudan zehirlemektedir. Bunu önlemek için `src/text_utils.py` içinde şu filtreler uygulanmıştır:
* Cümledeki aday harf konumlarının (`{c, g, i, o, s, u}`) Türkçe karaktere dönüşüm oranı doğal Türkçe alt eşiğinin (**%15**) altındaysa veya açık Türkçe karakter içermiyorsa cümle elenmiştir.
* Şapkalı harfler (`â→a, î→i, û→u`) standartlaştırılmış; Wikipedia yabancı dil şablonları (`(İngilizce: ...)`), URL'ler ve tamamı büyük harfli başlıklar çıkarılmıştır.
* Tüm cümleler ASCII karşılıklarına göre tekilleştirilerek **hiçbir cümlenin hem eğitim hem test kümesine sızmaması** garanti altına alınmıştır.

Temizlenen toplam **120.000 gerçek Türkçe cümle** sabit tohumla (`seed=42`) model kurulumundan önce ayrılmıştır:
* **Eğitim Kümesi (Train):** `98.400` cümle (`140.669` tekil ASCII kelime)
* **Doğrulama Kümesi (Validation):** `10.800` cümle
* **Test Kümesi (Test):** `10.800` cümle *(eğitimde hiç görülmemiş `8.187` yeni/eklemeli OOV aday kelime içerir)*

### 2.3. Türkçe `I / İ / ı / i` Birebir Harf Koruması
Python'un standart `.lower()` metodu Türkçe `'İ'` karakterini iki Unicode bileşenine bölerek dizi uzunluğunu bozmakta ve `'I'` harfini `'i'` yapmaktadır. Projede `str.maketrans` tabanlı **32 harflik birebir Türkçe dönüşüm tablosu** (`I ↔ ı`, `İ ↔ i`) kurulmuş; büyük harf konumları `is_upper` maskesinde saklanarak çıkışta kayıpsız geri yüklenmiştir.

---

## 3. Yöntem ve LSTM Mimarisi

### 3.1. LSTM Hücre Hafızası ve Kapı Mekanizması
Her karakter adımı $t \in \{1, \dots, T\}$ için karakter kimliği $e_t \in \mathbb{R}^{64}$ yoğun gömülme (embedding) vektörüne dönüştürülür. Bir LSTM hücresi, uzun mesafeli bağlamı **Hücre Durumu ($c_t$)** üzerinden taşır:

$$f_t = \sigma(W_f [h_{t-1}, e_t] + b_f) \quad \text{(Unutma Kapısı)}$$

$$i_t = \sigma(W_i [h_{t-1}, e_t] + b_i), \quad \tilde{c}_t = \tanh(W_c [h_{t-1}, e_t] + b_c) \quad \text{(Giriş Kapısı ve Aday Hafıza)}$$

$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t \quad \text{(Hücre Hafızası Güncellemesi)}$$

$$o_t = \sigma(W_o [h_{t-1}, e_t] + b_o), \quad h_t = o_t \odot \tanh(c_t) \quad \text{(Çıkış Kapısı ve Gizli Durum)}$$

**Çift Yönlü Bi-LSTM** mimarisinde iki katmanlı (`num_layers=2`, `hidden_dim=256`, `dropout=0.2`) ileri ($\overrightarrow{h}_t$) ve geri ($\overleftarrow{h}_t$) gizli durumlar birleştirilerek ($\mathbb{R}^{512}$) doğrusal karar katmanına aktarılır:

$$\hat{p}_t = \sigma\bigl(w^\top [\overrightarrow{h}_t ; \overleftarrow{h}_t] + b\bigr)$$

### 3.2. Sahte "%98 Doğruluk" Tuzağından Kaçınma ve Maskeli Kayıp Fonksiyonu
Türkçe metinlerdeki karakterlerin yaklaşık %73'ü (`a, b, d, e, k, l, m, n, r, t, boşluk...`) hiçbir zaman Türkçe nokta almaz. Tüm karakterler üzerinden doğruluk hesaplamak yanıltıcı derecede yüksek skor üretir. Bu çalışmada kayıp fonksiyonu (**`BCEWithLogitsLoss`**) ve tüm doğruluk/F1 metrikleri **yalnızca aday harf kümesi $M = \{t \mid x_t \in \{c,g,i,o,s,u\}\}$** üzerinde hesaplanmıştır:

$$\mathcal{L} = -\frac{1}{|M|} \sum_{t \in M} \Bigl[ y_t \log \hat{p}_t + (1 - y_t)\log(1 - \hat{p}_t) \Bigr]$$

### 3.3. Sıfır Ek Parametreli Açıklanabilirlik: Kelime Etkisi (Word Occlusion)
Modeli ağırlaştırmadan kararların hangi bağlam kelimesine dayandığını göstermek için **Kelime Etkisi (`explain_word_occlusion`)** uygulanmıştır: Cümledeki her yardımcı kelime sırayla `<UNK>` belirteciyle maskelenir ve hedef kelimenin karar güvenindeki düşüş ($\Delta \text{güven}$) ölçülür.

---

## 4. Deneysel Bulgular

Tüm sinir ağı modelleri aynı eğitim/doğrulama ayrımı üzerinde **NVIDIA GeForce RTX 4070 Laptop GPU** kullanılarak `AdamW (lr=2.5e-3, weight_decay=1e-4)`, `CosineAnnealingLR`, gradyan kırpma (`max_norm=1.0`), `AMP` karma hassasiyet ve en düşük doğrulama kaybına göre ağırlık seçimiyle 10 epoch eğitilmiştir.

### 4.1. 4 Model × 3 Test Dilimi + Sağ-Bağlam Düellosu Sonuç Tablosu

| Model Ailesi | Parametre / Kayıt | Eğitim Süresi | Aday Harf Doğruluğu | Aday Harf F1 | Tüm Aday Kelimeler | OOV Yeni Kelimeler (8.187 kelime) | Doğal İkiz Kelimeler (Dengeli) | Sağ-Bağlam Düellosu (28 cümle) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Sözlük (Kelime Ezberi)** | 140.669 kelime | 5,5 sn | %96,01 | %94,41 | %94,54 | **%45,99** | **%50,00** | 14/28 (%50,0) |
| **2. Tek Yönlü LSTM** | 859.521 | 200,2 sn | %93,71 | %91,42 | %86,66 | %78,99 | %61,11 | 14/28 (%50,0) |
| **3. Sabit Pencere (`±5` Harf)** | 86.753 | 73,3 sn | %97,93 | %97,21 | %95,80 | %84,95 | %73,60 | 15/28 (%53,6) |
| **4. Çift Yönlü Bi-LSTM (*Noktala*)** | **2.240.129** | **410,2 sn** | **%99,39** | **%99,18** | **%98,81** | **%94,06** | **%82,86** | **21/28 (%75,0)** |

*(Bi-LSTM çıkarım hızı RTX 4070 üzerinde cümle başına ortalama **0,245 milisaniye**dir.)*

### 4.2. Eğitim ve Doğrulama Kaybı Yakınsaması
* **Tek Yönlü LSTM:** En düşük doğrulama kaybı `0,15239` (Epoch 7).
* **Sabit Pencere (`±5` harf):** En düşük doğrulama kaybı `0,05648` (Epoch 10).
* **Çift Yönlü Bi-LSTM:** Daha **1. epoch sonunda** doğrulama kaybını `0,04508`'e düşürerek diğer tüm modellerin 10 epoch'luk nihai başarısını geride bırakmış; **5. epoch'ta `0,02208`** en iyi doğrulama kaybına ulaşmıştır.

### 4.3. Doğal Test Setinde İkiz Kelime Aileleri Bazında Bi-LSTM Başarısı
Sözlük yönteminin bağlam körlüğü nedeniyle her ikiz ailede tam **%50,00** (çoğunluk anlamda %100, azınlık anlamda %0) aldığı doğal test kümesinde Bi-LSTM'in dengeli makro başarıları:
* `baş / bas`: **%94,44**
* `sık / şık`: **%93,28**
* `duş / düş`: **%92,47**
* `taş / tas`: **%92,29**
* `gol / göl`: **%91,82**
* `köy / koy`: **%91,71**
* `oldu / öldü`: **%90,65**
* `on / ön`: **%87,36**
* `üç / uç`: **%86,64**
* `yaş / yas`: **%84,59**
* `işin / ışın`: **%79,17**

---

## 5. Bilimsel Tartışma ve Kapsam Sınırları

1. **Önemli Bulgu — Tek Yönlü LSTM Neden Türkçe'de Sabit Pencerenin Gerisinde Kaldı?**  
   Deneylerde en dikkat çekici bilimsel sonuç, **Tek Yönlü LSTM'in (%93,71)** genel aday harflerde **Sabit Pencere (`±5` harf, %97,93)** modelinin gerisinde kalması, buna karşılık **Çift Yönlü Bi-LSTM'in (%99,39)** her ikisini de açık farkla geçmesidir. Bunun nedeni Türkçe'nin ses bilgisidir: `"öğrenciler"` (`ogrenciler`) veya `"ölçüldü"` (`olculdu`) gibi kelimelerin ilk harfindeki `o → ö` dönüşümü, kelimenin ilerisinde gelen ince ünlülere (`e, ü`) bağlıdır. Soldan sağa okuyan Tek Yönlü LSTM ilk harfe karar verirken kelimenin sağındaki ünlüleri henüz görmemiştir; `±5` harflik Sabit Pencere ise 5 harf sağa bakabildiği için kelime içi ünlü uyumunu yakalar. Ancak ipucu kelime 15–40 harf uzakta olduğunda (`"trafik kazasında ... öldü"`, `"yas ilan edilince bayraklar yarıya indirildi"`) Sabit Pencerenin görüş alanı biter; **Bi-LSTM** hem kelime içi sağ ünlüleri hem de cümle boyu sağ-sol anlamsal bağlamı hücre hafızasında birleştirerek en yüksek doğruluğa ulaşır.
2. **Nadir İkiz Anlamlar (Doğal Öncül Dağılım Etkisi):**  
   Doğal Türkçe metinlerde `saç` kelimesi metal anlamındaki `sac` kelimesinden ~25 kat, `kuş` kelimesi ise yalın `küs` kelimesinden ~35 kat daha sık geçtiği için çok güçlü karşıt bağlam olmadıkça istatistiksel modeller doğal olarak yüksek frekanslı anlama meyleder.
3. **Kapsam Sınırı (Yazım Hataları / Typo):**  
   Noktala harf sayısını birebir koruyan bir karakter geri kazandırıcıdır; harf sırası kayması veya eksik harf (`"ptojesi"` vb.) içeren yazım hatalarını düzeltmek sistemin kapsamı dışındadır ve gelecek çalışmalarda model önüne hafif bir yazım denetleyici katman eklenerek genişletilebilir.
