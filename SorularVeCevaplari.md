# 🎤 Sözlü Sunum Soru–Cevap ve Savunma Rehberi (`SorularVeCevaplari.md`)

**Öğrenci:** Çağrı Şahinkaya — Kayseri Üniversitesi, Bilgisayar Mühendisliği  
**Ders:** Makine Öğrenmesine Giriş (Özel Konu: **LSTM — Long Short-Term Memory**)  
**Proje:** **Noktala** — Bağlam Duyarlı Türkçe Karakter Düzeltici (Bi-LSTM)

> **Sunum İpucu:** Bu rehber ezberlemen için değil, jüri/hoca soru sorduğunda mantığını kendi cümlelerinle 20–30 saniyede net anlatabilmen için hazırlandı. Parantez içleri terimlerin günlük Türkçe karşılığıdır.

---

### S1. Neden Borsa veya Hava Durumu değil de "Noktala" problemini seçtin?
**Cevap:** Hocam üç temel mühendislik sebebi var:
1. **Gerçek ve gürültüsüz etiket (Self-Supervised — kendi kendini etiketleyen veri):** Doğru yazılmış gerçek Türkçe cümlelerin noktalarını sildiğimizde girdi, orijinal cümle ise %100 kesin cevap anahtarı oluyor.
2. **Türkçe'nin yapısı LSTM'i zorunlu kılıyor:** Türkçe sondan eklemeli bir dil olduğu için sabit sözlük yeni türetilmiş kelimelerde (OOV — eğitimde görülmemiş kelimeler) çöker. Ayrıca `oldu/öldü`, `acı/açı`, `duş/düş`, `taş/tas`, `ışın/işin` gibi ASCII yazılışı aynı olan **ikiz kelimeler** yalnızca cümlenin uzun bağlam hafızasıyla çözülebilir.
3. **Tekrarlanabilir canlı test:** Model her denemede deterministik (aynı girdiye aynı kararlı çıktı) çalışır; istediğiniz cümleyi şu an canlı yazıp test edebiliriz.

---

### S2. LSTM hücresinin içindeki 3 kapı (Forget, Input, Output Gate) bu problemde somut olarak ne iş yapıyor?
**Cevap:** LSTM'in kalbi **Hücre Durumu ($c_t$ — uzun süreli hafıza bandı)** ve onu yöneten 3 kapıdır:
* **Unutma Kapısı ($f_t$ — Forget Gate):** Cümle bittiğinde veya bağlam değiştiğinde eski bilgiyi siler; aynı cümle içindeyken `"trafik kazasında"` bilgisini 25–30 harf boyunca unutmadan taşır.
* **Giriş Kapısı ($i_t$ — Input Gate):** `"kazasında"`, `"doksan derece"`, `"mercimek çorbası"` gibi anlam çözücü ipucu kelimeler okunduğunda bu bilgiyi hafıza bandına ($c_t$) yazar.
* **Çıkış Kapısı ($o_t$ — Output Gate):** Sıra aday harfe (`c, g, i, o, s, u`) geldiğinde hem yerel ünlü uyumunu hem hücre hafızasındaki cümle anlamını birleştirip *"nokta koy (`1`) veya düz bırak (`0`)"* kararını üretir.

---

### S3. Tek Yönlü LSTM varken neden Çift Yönlü (Bi-LSTM) kullandın? Gerçekten fark ediyor mu?
**Cevap:** Tek bir örnekle kanıtlayabiliriz hocam:
* `"Aci cekiyorum doktor bey"` → **`Acı`**
* `"Aci doksan derece olarak olculdu"` → **`Açı`**

Burada belirsiz olan `aci` kelimesi **cümlenin en başında**! Tek yönlü LSTM soldan sağa okuduğu için `aci` kelimesinin `c` harfine geldiğinde henüz sağ taraftaki `çekiyorum` veya `doksan derece` kelimesini görmemiştir; mecbur tahminde yanılır. **Bi-LSTM** ise ikinci bir LSTM katmanıyla cümleyi sağdan sola da okuduğu için gelecekteki ipucunu başa taşır ve ikisini de doğru ayırır. Sağ-bağlam düello testimizde bu fark sayısal olarak doğrudan görünüyor.

---

### S4. Neden Seq2Seq (Encoder-Decoder) üretici model yerine 1-to-1 dizi etiketleme kullandın?
**Cevap:** Çünkü bu problemde girdi harf sayısı ile çıktı harf sayısı **birebir eşittir** (`1-to-1 Sequence Tagging`). Cümleyi sıfırdan üreten Seq2Seq modelleri uzun cümlelerde harf yutabilir veya boşluk kaydırabilir. Biz değişmeyen harfleri (`a, b, k, m, r, t, boşluk...`) aynen kopyalayıp sinir ağını yalnızca dönüşme ihtimali olan **6 aday harf ailesine (`c/ç, g/ğ, i/ı, o/ö, s/ş, u/ü`)** odakladık. Hem hız arttı hem de karakter kayması riski sıfıra indi.

---

### S5. Neden tüm harfler üzerinden "%98–99 doğruluk" raporlamadın?
**Cevap:** Bilimsel dürüstlük için hocam. Türkçe bir metindeki karakterlerin yaklaşık **%72–75'i zaten hiç Türkçe nokta almaz**. Hiçbir düzeltme yapmayan boş bir kod bile tüm harfler üzerinden ölçülürse sahte bir ~%85+ başarı alır. Bu yüzden biz hem kayıp fonksiyonunu (loss) hem de doğruluk/F1 metriklerini **yalnızca aday harfler (`{c, g, i, o, s, u}`)** üzerinde hesapladık.

---

### S6. Kayıp fonksiyonu olarak neden `BCEWithLogitsLoss` kullandın?
**Cevap:** Her aday harf için problemimiz ikili sınıflandırmadır (`0` = ASCII kalsın, `1` = Türkçe harfe dönüşsün). `BCEWithLogitsLoss` (Logitli İkili Çapraz Entropi), Sigmoid olasılık dönüşümü ile logaritmik kaybı tek matematiksel adımda birleştirerek sayısal taşmaları önler. Aday olmayan harflere `-1` maskesi verip kayıp hesabının dışında tuttuk; böylece model tüm kapasitesini sadece gerçek karar noktalarına harcadı.

---

### S7. Sabit Pencere (`±5` harf) modeli genel kelimelerde yüksek puan alırken nerede kaybediyor?
**Cevap:** Türkçe'de kelimelerin büyük kısmında (`turkce → türkçe`, `bilgisayar → bilgisayar`) kelime içi ünlü uyumu tek başına yeterlidir; bu yüzden sağ-sol 5 harfe bakan hafızasız Sabit Pencere genel metinde gayet güçlüdür. Ancak **bağlamsal ikiz kelimelerde** (`oldu/öldü`, `göl/gol`, `duş/düş`, `taş/tas`) anlamı çözen ipucu kelime genellikle 15–40 harf uzaktadır. Sabit pencerenin görüş alanı 5 harfle sınırlı olduğu için o ipucunu göremez; Bi-LSTM ise hücre hafızasıyla cümle boyu taşır.

---

### S8. İnternetten alınan verilerde insanların üşenip noktasız yazdığı kirli cümleleri nasıl engelledin?
**Cevap:** Eğitimden önce sıkı bir **Veri Hijyen Filtresi** (`is_clean_turkish_sentence`) kurduk:
1. Bir cümledeki aday harflerin Türkçe karaktere dönüşme oranı doğal Türkçe eşiğinin (%15) altındaysa, o cümleyi *"üşenilerek noktasız yazılmış kirli veri"* kabul edip veri setinden attık.
2. Wikipedia'daki yabancı dil parantezlerini (`(İngilizce: ...)`), URL'leri, tamamı büyük harfli bozuk başlıkları ve şapkalı harf tutarsızlıklarını (`â→a, î→i, û→u`) temizledik.
3. Eğitim, doğrulama ve test ayrımını sözlük veya model kurulmadan **önce**, ASCII kopyaları tekilleştirerek yaptık (veri sızıntısı yok).

---

### S9. Türkçe'deki meşhur `I / İ / ı / i` büyük-küçük harf hatasını nasıl çözdün?
**Cevap:** Python'un standart `.lower()` fonksiyonu Türkçe `'İ'` harfini iki karaktere (`i` + birleşen nokta) bölüp harf sırasını kaydırır, `'I'` harfini de `'ı'` yerine İngilizce `'i'` yapar. Biz standart `.lower()` kullanmak yerine `str.maketrans` ile **32 harflik birebir Türkçe dönüşüm tablosu** yazdık. Girişte büyük harflerin yerini `is_upper` maskesinde saklayıp çıkışta `i → İ` ve `ı → I` kuralıyla hatasız geri giydirdik.

---

### S10. Arayüzdeki "Model Kararı Nereden Anladı?" grafiği nasıl çalışıyor? Attention (Dikkat) katmanı mı var?
**Cevap:** Hayır hocam, modeli karmaşıklaştırmamak için ek parametre getiren Attention katmanı koymadık. Onun yerine **Kelime Etkisi (Word Occlusion)** yöntemi kullandık: Cümledeki diğer kelimeleri sırayla `<UNK>` (bilinmeyen karakter) ile kapatıp Bi-LSTM'in hedef kelimedeki (örneğin `öldü`) güven olasılığının ne kadar düştüğünü ölçüyoruz. Hangi kelime kapatılınca modelin güveni en çok düşüyorsa, model kararı o kelimeden anlamıştır.

---

### S11. Kullanıcı harf sırasını yanlış yazarsa (örneğin `"ptojesi"` gibi yazım hatası / typo) model düzeltir mi?
**Cevap:** Düzeltmez hocam; bunu kapsam sınırı olarak özellikle belirttik. Noktala bir yazım denetleyici (spell-checker) değil, harf sayısını sabit tutan bir **karakter geri kazandırıcıdır (diacritic restoration)**. Harf ekleme/silme yapmaz. Gelecek çalışma olarak modelin önüne hafif bir yazım düzeltme katmanı eklenebilir.

---

### S12. Aşırı öğrenmeyi (Overfitting) önlemek için hangi teknikleri kullandın?
**Cevap:** Beş standart önlem kullandık:
1. Katmanlar arası **Dropout (`0.2`)** (rastgele nöron kapatarak ezberi bozma),
2. **AdamW** optimizasyonunda ağırlık çürümesi (`weight_decay=1e-4`),
3. **Gradyan Kırpma (`clip_grad_norm_ = 1.0`)** (uzun dizilerde gradyan patlamasını önleme),
4. **CosineAnnealingLR** (öğrenme hızını yumuşakça azaltma),
5. Her epoch sonunda doğrulama kaybını (`val_loss`) izleyip **en iyi doğrulama ağırlığını kaydetme**.
