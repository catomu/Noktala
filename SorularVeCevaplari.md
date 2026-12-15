# 🎤 Sözlü Sunum Soru–Cevap ve Savunma Rehberi (`SorularVeCevaplari.md`)

**Öğrenci:** Çağrı Şahinkaya — Kayseri Üniversitesi, Bilgisayar Mühendisliği  
**Ders:** Makine Öğrenmesine Giriş (Özel Konu: **LSTM — Long Short-Term Memory**)  
**Proje:** **Noktala** — Bağlam Duyarlı Türkçe Karakter Düzeltici (Bi-LSTM)

> **Sunum İpucu:** Bu rehber ezberlemen için değil, jüri/hoca soru sorduğunda mantığını kendi cümlelerinle 20–30 saniyede net anlatabilmen için hazırlandı.

---

### S1. Neden Borsa veya Hava Durumu değil de "Noktala" problemini seçtin?
**Cevap:** Hocam üç temel mühendislik sebebi var:
1. **Gerçek ve gürültüsüz etiket (Self-Supervised):** Doğru yazılmış gerçek Türkçe cümlelerin noktalarını kodla sildiğimizde girdi, orijinal cümle ise %100 kesin cevap anahtarı oluyor.
2. **Türkçe'nin yapısı LSTM'i zorunlu kılıyor:** Türkçe sondan eklemeli olduğu için sabit sözlük yeni kelimelerde (`çözümleyemeyeceklermiş` — OOV) çöker (`%47,25`). Ayrıca `oldu/öldü`, `acı/açı`, `duş/düş`, `taş/tas`, `on/ön` gibi **ikiz kelimeler** yalnızca cümlenin uzun bağlam hafızasıyla çözülebilir.
3. **Tekrarlanabilir canlı test:** Model her denemede kararlı çalışır; istediğiniz cümleyi şu an canlı yazıp test edebiliriz.

---

### S2. LSTM hücresinin içindeki 3 kapı (Forget, Input, Output Gate) bu problemde somut olarak ne iş yapıyor?
**Cevap:** LSTM'in kalbi **Hücre Durumu ($c_t$ — kesintisiz uzun hafıza bandı)** ve onu yöneten 3 vanadır:
* **Unutma Kapısı ($f_t$ — Forget Gate):** Cümle bittiğinde eski bağlamı siler; aynı cümle içindeyken `"trafik kazasında"` veya `"heyecandan"` bilgisini sönümlenmeden korur.
* **Giriş Kapısı ($i_t$ — Input Gate):** `"kazasında"`, `"heyecandan"`, `"doksan derece"`, `"çorba"` gibi anlam belirleyici ipucu kelimeler geldiğinde bu bilgiyi hafıza bandına ($c_t$) yazar.
* **Çıkış Kapısı ($o_t$ — Output Gate):** Aday harfe (`c, g, i, o, s, u`) gelindiğinde yerel ünlü uyumu ile hücre hafızasındaki bağlamı birleştirip `0` (düz) veya `1` (Türkçe) kararını üretir.

---

### S3. Bi-LSTM'in parametre sayısı Tek Yönlü LSTM'den fazla olduğu için mi kazandı?
**Cevap:** Hayır hocam, bunu bizzat kontrol ettik! Başlangıçta Tek Yönlü LSTM (`hidden=256`) `0,86M` parametre, Bi-LSTM ise `2,24M` parametreydi. Karşılaştırmanın tamamen adil olması için Tek Yönlü LSTM'in gizli katman boyutunu **`420`'ye** büyütüp **2.234.661 parametreye** (Bi-LSTM `2.240.129` ile **%99,76 eşit kapasite**) çıkardık ve birebir aynı 290.000 cümleyle eğittik. Eşit boyuttaki Tek Yönlü LSTM aday harfte **`%94,64`**, tam hatasız cümlede ise sadece **`%32,05`** alabildi; aynı boyuttaki Bi-LSTM **`%99,64`** harf ve **`%93,27`** tam cümle başarısı aldı. Yani farkı yaratan büyüklük değil, **çift yönlü okuma**dır.

---

### S4. Türkiye'de bu işin en meşhur hazır aracı olan Prof. Deniz Yüret (`turkish-deasciifier`) ile kıyasladın mı?
**Cevap:** Evet hocam, hem gerçek `turkish-deasciifier` paketini hem de kendi verimizle eğittiğimiz `±10` harf Sabit Pencere modelini aynı 15.000 test cümlesinde yarıştırdık. Dürüstçe söylemek gerekirse Deniz Yüret'in aracı genel metinde (`%98,72` harf) ve hiç nokta gerektirmeyen 200 cümlede (`%0,99` yanlış alarm vs bizim `%1,41`) son derece güçlü ve muhafazakâr çıktı. **Ancak** cümle boyu hafızası olmadığı için uzak bağlamlı ikiz kelimelerde (`%60,82` vs bizim **`%91,12`**), doğal ilk-2-kelime sağ-bağlam ikizlerinde (`%52,89` vs **`%90,19`**), 100 cümlelik kör sağ-bağlam testinde (`51/100` vs **`78/100`**) ve tam hatasız cümle oranında (`%79,11` vs **`%93,27`**) Bi-LSTM açık farkla önde. Üstelik RTX 4070 üzerinde 2 kat daha hızlı (`0,236 ms` vs `0,508 ms`).

---

### S5. Neden Tek Yönlü LSTM sadece sağ-bağlam cümlelerinde değil, genel harflerde bile Sabit Pencere'nin (`±10`) gerisinde kaldı?
**Cevap:** Türkçe'nin ses bilgisinden hocam! `"öğrenciler"` (`ogrenciler`) veya `"Sınavına"` (`Sinavina`) kelimelerinin **ilk harfinin** `ö/o` veya `ı/i` olacağını bilmek için kelimenin *sağındaki* ünlü harflere bakmak gerekir. Soldan sağa okuyan Tek Yönlü LSTM ilk harfe karar verirken kelimenin devamını henüz görmemiştir (`%94,64`); `±10` harflik Sabit Pencere 10 harf sağa bakabildiği için kelime içi ünlü uyumunu yakalar (`%98,75`) ama 15–40 harf ötedeki cümle bağlamını kaçırır. **Bi-LSTM** ikisini birden yapar (`%99,64`).

---

### S6. Verileri nereden aldın, nasıl temizledin ve "hijyen filtresi" modele önyargı (yanlış alarm) vermedi mi?
**Cevap:** %100 insan yazımı 4 açık kaynaktan (`UD_Turkish-BOUN`, `UD_Turkish-IMST`, `Tatoeba` Türkçe, `Hugging Face` Wikipedia ve Türkçe cümleler) toplam 1,21 milyon ham satır çektik; temizlenince **1.420.554 tekil cümle (18,3 milyon kelime)** çıktı, bunun **320.000'ini** (`290k` eğitim / `15k` doğrulama / `15k` test) kullandık.
* **Hijyen filtresi 5 kural:** Uzunluk `20–220` (GPU dolgu/padding israfını keser), en az `3` kelime, Wikipedia/URL/yabancı alfabe temizliği, `> %45` büyük harf başlık eleme ve ASCII zehirlenme filtresi (aday harflerin `%15–%85`'i Türkçe olacak + en az 1 `ç,ğ,ö,ş,ü`).
* **Önyargı kontrolü:** *"Filtre yüzünden model hiç Türkçe harf gerektirmeyen cümlelere gereksiz nokta uyduruyor mu?"* diye eğitimde görmediği **200 sıfır-nokta** ve **200 sadece-`ı`** dilbilimci onaylı UD cümlesinde test ettik: Sıfır-nokta yanlış alarm oranı yalnızca **`%1,41`** (cümlelerin `%94,0`'ü tertemiz), sadece-`ı` cümle başarısı ise **`%99,33`** (#1) çıktı. Yani filtre önyargı yaratmamış.

---

### S7. Tatoeba'da birbirine benzeyen kalıp cümleler (`Tom eve geldi / Tom okula gitti`) teste sızıp skoru şişirmiş olabilir mi?
**Cevap:** Bunu özellikle test ettik hocam! Eğitimde **tek bir satırını bile kullanmadığımız** üç ayrı resmi üniversite ağaçbankasını (`UD_Turkish-FrameNet`, `UD_Turkish-Kenet`, `UD_Turkish-Atis`) indirip eğitimle 0 örtüşmeli **6.798 cümlelik Kaynaklar Arası Test** yaptık. Bi-LSTM orada da **`%99,08`** aday harf ve **`%90,28`** tam hatasız cümle başarısıyla Deniz Yüret'i (`%98,82` / `%88,67`) ve diğer tüm modelleri geçti. Yani model kalıp ezberlememiş, gerçekten Türkçe öğrenmiş.

---

### S8. Harf bazında `%99,64` çok yüksek ama cümlelerin yüzde kaçı SIFIR hatayla düzeliyor?
**Cevap:** Bunu dürüstçe ayrı sütun olarak ölçtük hocam: 15.000 gerçek test cümlesinde Bi-LSTM'in tek bir harf bile hata yapmadan tamamen doğru çıkardığı cümle oranı **`%93,27`** (dış üniversite testinde **`%90,28`**). Kıyaslamak için: Prof. Deniz Yüret **`%79,11`**, Sabit Pencere ±10 **`%77,83`**, Sözlük **`%68,61`**, eşit parametreli Tek Yönlü LSTM ise yalnızca **`%32,05`**.

---

### S9. Neden tüm harfler üzerinden "%99,9 doğruluk" raporlamadın ve neden `BCEWithLogitsLoss` kullandın?
**Cevap:** Türkçe metindeki harflerin ~%73'ü (`a, b, d, e, k, l, m, n, r, t, boşluk...`) zaten hiç değişmez. Onları hesaba katmak sahte yüksek skor verir. Biz aday olmayan harflere `-1` maskesi verip hem kaybı (`BCEWithLogitsLoss` — ikili sınıflandırma için sayısal kararlı çapraz entropi) hem tüm doğruluk / F1 / Karmaşıklık Matrisi (`TP=142.922, TN=240.511, FP=724, FN=663`) metriklerini yalnızca 6 aday harf ailesinde (`{c, g, i, o, s, u}`) hesapladık.

---

### S10. Türkçe `I / İ / ı / i` büyük-küçük harf hatasını nasıl çözdün?
**Cevap:** Python'un standart `.lower()` fonksiyonu `'İ'` harfini 2 karaktere bölerek 1-to-1 dizi hizasını bozar ve `'I'` harfini `'i'` yapar. Biz `str.maketrans` ile 32 harflik birebir Türkçe tablosu (`I ↔ ı`, `İ ↔ i`) kurduk ve büyük harf konumlarını `is_upper` maskesinde saklayarak çıkışta kayıpsız geri yükledik.

---

### S11. Modelin bir kararı hangi kelimeden anladığını nasıl görüyorsun? Attention katmanı mı var?
**Cevap:** Ek parametre getiren ağır Attention katmanı yerine sıfır-parametreli **Kelime Etkisi (Word Occlusion)** kullandık: Cümledeki diğer kelimeleri tek tek `<UNK>` ile gizleyip hedef kelimenin karar güvenindeki düşüşü ölçüyoruz. Örneğin `'kendisini "heyecandan oldu" olarak tanımlıyordu'` cümlesinde `"heyecandan"` kelimesi gizlendiğinde `"öldü"` güveni tek başına **%96,51** düşüyor; yani model `-dan/-den + öldü` Türkçe dilbilgisi örüntüsünü gerçekten öğrenmiş.

---

### S12. Modelinin bildiğin zayıf yönleri / kapsam sınırları neler?
**Cevap:** Üç dürüst sınırımız var hocam:
1. **Bağımsız Karar Verme Sınırı (`oldüm` melezi):** Son katman her harfte bağımsız `>= %50` eşiği uyguladığı için mecazi `"heyecandan oldum resmen"` gibi kararsız bir cümlede `o` (`%37,24`) ve `u` (`%51,43`) harfleri anlaşamayıp Türkçede olmayan `"oldüm"` kelimesini üretebiliyor. Gelecek çalışmada Bi-LSTM üstüne **CRF (Conditional Random Field)** katmanı eklenerek kelime içi ünlü uyumu ortak olasılıkla garanti edilebilir.
2. **Yazım Hataları (Typo):** Harf sayısı sabit (`1-to-1`) olduğu için harf ekleme/silme (`kaplumaga → kaplumağa`) yapmaz; yazım denetleyici değildir.
3. **Alan Sınırı:** Akademik ve temiz Türkçe derlemlerle eğitildiği için küfür ve sokak argosu kapsam dışındadır.

---

### S13. Melez kelimeler (`oldüm`, `durümcu`) için "CRF katmanı çözer" dedin — CRF nedir ve madem öyle neden eklemedin?
**Cevap:** Hocam **CRF (*Conditional Random Field* — Koşullu Rastgele Alan)**, Bi-LSTM'in tepesine takılan klasik olasılıksal bir geçiş tablosudur; harflere tek tek değil, arka arkaya gelen harflerin ortak uyum puanına göre (Viterbi algoritmasıyla) toplu karar verir. İki bilinçli sebeple eklemedim:
1. **Saf LSTM odağı:** Dersin özel konusu LSTM olduğu için ek karmaşık katmanlar (Attention, CRF, Transformer) eklemeden saf Bi-LSTM'in kendi kapasitesini (`%99,64` harf, `%93,27` tam cümle) kontrollü ölçmek istedim.
2. **Maliyet–kazanç dengesi:** Karakter seviyesinde CRF, Python döngüsüyle çalıştığı için eğitimi 3–4 kat yavaşlatır ve `o-l-d-u-m` gibi sessiz harf atlayan ünlü uyumu için standart yan-yana CRF tek başına yetmez. Bu yüzden akademik usule uygun olarak **Gelecek Çalışma** olarak raporladım.

---

### S14. Çok cümleli `"Neden düşük not aldın? — Heyecandan oldu hocam. Üzgünüm."` diyaloğunda neden `"öldü"` yaptı?
**Cevap:** İki net sebebi var hocam: (1) Türkçe'de `"-dan/-den + oldu"` kalıbı (`heyecandan öldü`, `korkudan öldü`) ve hemen arkasındaki `"Üzgünüm."` kelimesi istatistiksel olarak çok güçlü bir ölüm/üzüntü sinyali taşır. (2) Buradaki gerçek özne (*"[Düşük not almam] heyecandan oldu"*) 2 cümle yukarıda gizlidir. Bizim 2,24 milyon parametreli karakter Bi-LSTM'imiz tekil cümleler (`20–220` harf) üzerinde eğitildiği için çok-turlu diyaloglarda gizli özne takibi ve dünya bilgisi (cansız bir notun ölemeyeceği) büyük dil modellerinin (LLM) kapsamına girer.

