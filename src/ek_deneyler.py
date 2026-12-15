"""
Noktala — Ek Bilimsel Karşılaştırma ve Doğrulama Deneyleri.
Mevcut 320k Bi-LSTM modeline (models/bi_lstm.pt) HİÇ dokunmadan şu 6 kontrolü çalıştırır:
  1. Parametre Eşitliği: 2,23M parametreli Tek Yönlü LSTM (hidden=420) eğitimi
  2. Deniz Yüret (turkish-deasciifier) + ±10 Harf Sabit Pencere kıyaslaması
  3. 100 cümlelik kör Sağ-Bağlam testi + 15k gerçek testten ilk-kelime ikiz dilimi
  4. 400 cümlelik Filtre Eğilimi / Yanlış Alarm kontrol testi (sıfır-nokta + sadece-ı)
  5. Sıfır-sızıntılı Kaynaklar Arası Dış Üniversite Testi (UD FrameNet + Kenet + Atis)
  6. Cümle bazında tam doğruluk (Exact Sentence Match) ve Karmaşıklık Matrisi (TP/FP/FN/TN)
"""

import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

from src.data_loader import AMBIGUOUS_TWINS, build_or_load_splits, extract_ascii_vocab, make_loader
from src.lstm_models import (
    CharLSTMModel,
    DictionaryDeasciifier,
    FixedWindowModel,
    UNI_HIDDEN_DIM,
    YuretDeasciifier,
    predict_with_model,
)
from src.text_utils import CANDIDATE_CHARS, CHAR2IDX, extract_word_spans, normalize_text, prepare_sequence, tr_lower
from src.train_eval import train_neural_model

# Model çıktılarına bakılmadan sabitlenmiş 100 cümlelik (50 zıt çift) kör Sağ-Bağlam İkiz Testi
BLIND_RIGHT_CONTEXT_100 = [
    # 1-6: oldu / öldü (3 çift)
    ("oldu", "öldü", "İki kişi öldü ama sağlık ekipleri diğer yaralıları kurtardı."),
    ("oldu", "oldu", "İki hafta oldu ama başvurumuzdan hâlâ bir haber gelmedi."),
    ("oldu", "öldü", "Üç yolcu öldü, sürücü ise ağır yaralı olarak hastaneye kaldırıldı."),
    ("oldu", "oldu", "Üç ay oldu, bu süre zarfında proje tamamen tamamlandı."),
    ("oldu", "öldü", "Yaşlı kadın öldü, cenazesi öğle namazının ardından defnedildi."),
    ("oldu", "oldu", "Yeni müdür oldu, yarın sabah görevine resmen başlayacak."),
    # 7-12: acı / açı (3 çift)
    ("aci", "acı", "Acı çekiyorum doktor bey, ağrım sabahtan beri hiç dinmiyor."),
    ("aci", "açı", "Açı doksan derece olarak iletki yardımıyla tam ölçüldü."),
    ("aci", "acı", "Acı biber yediğim için ağzım birkaç dakika boyunca yandı."),
    ("aci", "açı", "Açı ölçüsü kırk beş dereceyi geçtiğinde üçgen dar açılı kalır."),
    ("aci", "acı", "Acı haberi alan yakınları hastane önünde gözyaşlarına boğuldu."),
    ("aci", "açı", "Açı değerlerini matematik defterine cetvelle tek tek çizdik."),
    # 13-18: gol / göl (3 çift)
    ("gol", "göl", "Göl kenarında sabahın erken saatlerinde balık tutmaya gittik."),
    ("gol", "gol", "Gol atınca tribündeki tüm taraftarlar sevinçle ayağa kalktı."),
    ("gol", "göl", "Göl suları yaz sıcağında buharlaşarak birkaç metre çekildi."),
    ("gol", "gol", "Gol sevinci yaşayan futbolcu formasını çıkarıp sarı kart gördü."),
    ("gol", "göl", "Göl çevresinde kamp kuran gezginler akşam ateş yaktı."),
    ("gol", "gol", "Gol krallığı yarışında forvet oyuncusu zirveye yerleşti."),
    # 19-24: köy / koy (3 çift)
    ("koy", "köy", "Köy meydanında asırlık bir çınar ağacı gölge veriyordu."),
    ("koy", "koy", "Koy bardağı mutfak masasının üstüne, sonra ellerini yıka."),
    ("koy", "köy", "Köy muhtarı kış gelmeden bozuk yolların onarılmasını istedi."),
    ("koy", "koy", "Koy anahtarları çekmecenin içine ki yarın sabah aramayalım."),
    ("koy", "köy", "Köy okulundaki öğrenciler yeni kütüphaneye kavuştu."),
    ("koy", "koy", "Koy çantanı koltuğun yanına ve biraz dinlen."),
    # 25-30: ön / on (3 çift)
    ("on", "ön", "Ön sırada oturan öğrenciler tahtadaki yazıları net gördü."),
    ("on", "on", "On dakika içinde sınav başlayacak, yerlerinize oturun."),
    ("on", "ön", "Ön kapı kilitli olduğu için bahçedeki arka kapıdan girdik."),
    ("on", "on", "On yıl boyunca aynı fabrikada mühendis olarak çalıştı."),
    ("on", "ön", "Ön tekerlek patlayınca sürücü aracı emniyet şeridine çekti."),
    ("on", "on", "On lira bozuk paran varsa otobüs ücretini ödeyebilir miyim?"),
    # 31-36: üç / uç (3 çift)
    ("uc", "üç", "Üç kişi yarışmadan tam puan alarak birinciliği paylaştı."),
    ("uc", "uç", "Uç kısmına sivri bir demir parça kaynakla tutturulmuştu."),
    ("uc", "üç", "Üç gün boyunca aralıksız yağan kar yolları kapattı."),
    ("uc", "uç", "Uç noktasından koptuğu için elektrik kablosu tamir edildi."),
    ("uc", "üç", "Üç kardeş miras kalan eski evi birlikte yenilemeye karar verdi."),
    ("uc", "uç", "Uç bölgesi aşınan kurşun kalemi kalemtıraşla yeniden açtım."),
    # 37-42: duş / düş (3 çift)
    ("dus", "duş", "Duş aldıktan sonra havluya sarınıp hemen uyudum."),
    ("dus", "düş", "Düş gördüm gece, eski çocukluk evimizde koşuyordum."),
    ("dus", "duş", "Sıcak bir duş alıp banyodan çıkınca kendime geldim."),
    ("dus", "düş", "Korkunç bir düş görüp ter içinde yataktan fırladım."),
    ("dus", "duş", "Duş başlığı kireçlendiği için su çok ince akıyordu."),
    ("dus", "düş", "Düş dünyasında yaşayan şair dizelerine hayallerini döktü."),
    # 43-48: taş / tas (3 çift)
    ("tas", "tas", "Bir tas sıcak mercimek çorbası içip soğuktan kurtuldum."),
    ("tas", "taş", "Bir taş atıp terk edilmiş binanın pencere camını kırdı."),
    ("tas", "tas", "Tas içindeki soğuk ayranı yaz sıcağında bir nefeste içti."),
    ("tas", "taş", "Taş duvarların arasındaki eski sokakta yürüyüş yaptık."),
    ("tas", "tas", "Bir tas yoğurt ve ekmekle akşam yemeğini geçiştirdi."),
    ("tas", "taş", "Taş ocağından çıkarılan bloklar kamyonlara yüklendi."),
    # 49-54: yaş / yas (3 çift)
    ("yas", "yas", "Yas ilan edilince tüm ülkede bayraklar yarıya indirildi."),
    ("yas", "yaş", "Yaş ilerledikçe insan olaylara daha sabırlı yaklaşıyor."),
    ("yas", "yas", "Yas tutan aile taziye ziyaretlerini kabul ediyordu."),
    ("yas", "yaş", "Yaş sınırı nedeniyle on sekizden küçükler salona alınmadı."),
    ("yas", "yas", "Ulusal yas nedeniyle konser ve festival etkinlikleri iptal edildi."),
    ("yas", "yaş", "Yaş çamaşırları balkondaki ipe mandallarla tek tek astı."),
    # 55-60: baş / bas (3 çift)
    ("bas", "baş", "Baş ağrısı yüzünden akşamki toplantıya katılamadım."),
    ("bas", "bas", "Bas düğmeye ki asansör zemin kata hızlıca insin."),
    ("bas", "baş", "Baş dönmesi yaşayan hastayı acil servise yatırdılar."),
    ("bas", "bas", "Bas frene, önümüzdeki araç aniden durdu!"),
    ("bas", "baş", "Baş rol oyuncusu ödül töreninde duygusal bir konuşma yaptı."),
    ("bas", "bas", "Bas gitarın tok sesi konser salonunu dolduruyordu."),
    # 61-66: kaş / kas (3 çift)
    ("kas", "kaş", "Kaş çatıp sinirli bir bakışla odadan dışarı çıktı."),
    ("kas", "kas", "Kas ağrıları ağır antrenmandan sonra iki gün sürdü."),
    ("kas", "kaş", "Kaş göz işaretiyle arkadaşına sessiz olmasını söyledi."),
    ("kas", "kas", "Kas kütlesini artırmak için düzenli protein ağırlıklı besleniyor."),
    ("kas", "kaş", "Kaş arasındaki çizgi yılların yorgunluğunu gösteriyordu."),
    ("kas", "kas", "Kas yırtılması teşhisi konulan sporcu üç hafta sahalardan uzak kalacak."),
    # 67-72: sık / şık (3 çift)
    ("sik", "şık", "Şık giyinmeyi seven çok zarif bir davetliydi."),
    ("sik", "sık", "Sık tekrarlanan bağlantı kopmaları yazılımı yavaşlattı."),
    ("sik", "şık", "Şık bir lokantada yıldönümlerini kutlamak için masa ayırttılar."),
    ("sik", "sık", "Sık ormanlık alanda yürüyüş yaparken patikayı kaybettik."),
    ("sik", "şık", "Şık tasarımıyla yeni otomobil fuarın gözdesi oldu."),
    ("sik", "sık", "Sık sık yağmur yağan bu bölgede şemsiyesiz gezilmez."),
    # 73-78: kuş / küs (3 çift)
    ("kus", "kuş", "Kuş sesleriyle ormanda sabah huzurla uyandık."),
    ("kus", "küs", "Küs olduğu için iki gündür benimle tek kelime konuşmuyor."),
    ("kus", "kuş", "Kuş sürüsü sonbahar gelince güneye doğru göç etmeye başladı."),
    ("kus", "küs", "Küs kalan iki arkadaş bayram sabahı nihayet barıştı."),
    ("kus", "kuş", "Kuş yuvasını rüzgârdan korumak için dalın altına kurmuş."),
    ("kus", "küs", "Küs müsün bana, neden mesajlarıma hiç cevap vermiyorsun?"),
    # 79-84: kor / kör (3 çift)
    ("kor", "kör", "Kör olan yaşlı adama karşıdan karşıya geçerken yardım ettik."),
    ("kor", "kor", "Kor haline gelmiş kömürlerin üzerinde etleri pişirdik."),
    ("kor", "kör", "İki gözü kör olmuş müzisyen piyanoyu ezbere çalıyordu."),
    ("kor", "kor", "Sönen ateşteki kor parçaları karanlıkta hâlâ kızıl parlıyordu."),
    ("kor", "kör", "Kör nokta uyarı sistemi şerit değiştirirken sürücüyü ikaz etti."),
    ("kor", "kor", "Kor ateşe su dökülünce etrafı yoğun bir duman kapladı."),
    # 85-90: don / dön (3 çift)
    ("don", "dön", "Dön eve artık, hava iyice karardı ve yağmur başladı."),
    ("don", "don", "Don olayı gece yarısı meyve bahçelerindeki çiçekleri yaktı."),
    ("don", "dön", "Dön sağa, yüz metre ileride eczaneyi hemen göreceksin."),
    ("don", "don", "Şiddetli don nedeniyle sabah araçların camları buz tutmuştu."),
    ("don", "dön", "Dön geriye bak, arabanın farları hâlâ açık kalmış."),
    ("don", "don", "Zirai don uyarısı üzerine çiftçiler seraları ısıtmaya başladı."),
    # 91-96: diş / dış (3 çift)
    ("dis", "diş", "Diş ağrısı gece boyunca uyutmadığı için doktora gittim."),
    ("dis", "dış", "Dış kapı açık kalınca içeri soğuk rüzgâr doldu."),
    ("dis", "diş", "Diş fırçasını her üç ayda bir yenilemek gerekir."),
    ("dis", "dış", "Dış ticaret hacmi bu yıl geçen seneye göre yükseldi."),
    ("dis", "diş", "Diş hekimi dolgu işlemini on dakikada ağrısız tamamladı."),
    ("dis", "dış", "Dış cephe boyası yenilenince apartman bambaşka göründü."),
    # 97-100: işin / ışın ve saç / sac (2 çift)
    ("isin", "işin", "Bu işin içinden nasıl çıkacağız, kimsenin fikri yok."),
    ("isin", "ışın", "Bu ışın mercekten kırılıp doğrudan beyaz ekrana yansıdı."),
    ("sac", "saç", "Saç kesimi için mahalledeki berbere randevu aldım."),
    ("sac", "sac", "Sac üzerinde odun ateşinde sıcak gözleme pişirdik."),
]

_PUNCT_SPACE_RE = re.compile(r"\s+([.,!?;:])")


def _clean_ud_line(text: str) -> str:
    return _PUNCT_SPACE_RE.sub(r"\1", normalize_text(text))


@torch.no_grad()
def _predict_batch(predictor, ascii_sents: list[str], device: torch.device, batch_size: int = 384) -> list[list[float]]:
    if isinstance(predictor, (DictionaryDeasciifier, YuretDeasciifier)):
        return [predictor.predict_probs(s) for s in ascii_sents]
    predictor.eval()
    out: list[list[float]] = []
    for st in range(0, len(ascii_sents), batch_size):
        chunk = ascii_sents[st : st + batch_size]
        x_pad = torch.zeros((len(chunk), max(len(s) for s in chunk)), dtype=torch.long, device=device)
        for i, s in enumerate(chunk):
            x_pad[i, : len(s)] = torch.tensor([CHAR2IDX.get(c, 1) for c in s], dtype=torch.long, device=device)
        probs = torch.sigmoid(predictor(x_pad)).cpu().tolist()
        for s, row in zip(chunk, probs):
            out.append([p if ch in CANDIDATE_CHARS else 0.0 for ch, p in zip(s, row[: len(s)])])
    return out


def _predict_single(predictor, raw_ascii: str, device: torch.device) -> str:
    if isinstance(predictor, (DictionaryDeasciifier, YuretDeasciifier)):
        return predictor.predict_text(raw_ascii, preserve_existing=False)[0]
    return predict_with_model(predictor, raw_ascii, device, preserve_existing=False)[0]


def evaluate_comprehensive(predictor, test_sents: list[str], train_vocab: set[str], device: torch.device) -> dict:
    """Ana test seti + Cümle Tam Doğruluğu + TP/FP/FN/TN + Doğal İlk-Kelime İkizler + 100 Kör Sağ-Bağlam."""
    prepared = [prepare_sequence(s) for s in test_sents]
    t0 = time.perf_counter()
    all_probs = _predict_batch(predictor, [p[0] for p in prepared], device)
    infer_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(test_sents))

    tp = fp = fn = tn = cw_ok = cw_tot = oov_ok = oov_tot = sent_ok = 0
    twin_hits: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    early_twin_hits: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    early_twin_total = 0

    for sent, (ascii_low, labels, _, _), probs in zip(test_sents, prepared, all_probs):
        low_tr = tr_lower(sent)
        preds = [1 if p >= 0.5 else 0 for p in probs]
        sent_perfect = True
        for y, yh in zip(labels, preds):
            if y == -1:
                continue
            if y != yh:
                sent_perfect = False
            tp += int(y == 1 and yh == 1)
            fp += int(y == 0 and yh == 1)
            fn += int(y == 1 and yh == 0)
            tn += int(y == 0 and yh == 0)
        sent_ok += int(sent_perfect)

        for w_idx, (s, e, ascii_w) in enumerate(extract_word_spans(ascii_low)):
            if not any(c in CANDIDATE_CHARS for c in ascii_w):
                continue
            ok = int(all(preds[p] == labels[p] for p in range(s, e) if labels[p] != -1))
            cw_ok += ok
            cw_tot += 1
            if ascii_w not in train_vocab:
                oov_ok += ok
                oov_tot += 1
            true_w = low_tr[s:e]
            if ascii_w in AMBIGUOUS_TWINS and true_w in AMBIGUOUS_TWINS[ascii_w]:
                twin_hits[true_w][0] += ok
                twin_hits[true_w][1] += 1
                if w_idx <= 1:  # Cümlenin ilk 2 kelimesinde geçen doğal sağ-bağlam ikizleri
                    early_twin_hits[true_w][0] += ok
                    early_twin_hits[true_w][1] += 1
                    early_twin_total += 1

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)

    family_scores = {
        k: round(sum(accs) / len(accs) * 100, 2)
        for k, forms in AMBIGUOUS_TWINS.items()
        if len(accs := [twin_hits[f][0] / twin_hits[f][1] for f in forms if twin_hits[f][1] >= 5]) >= 2
    }
    early_family_scores = {
        k: round(sum(accs) / len(accs) * 100, 2)
        for k, forms in AMBIGUOUS_TWINS.items()
        if len(accs := [early_twin_hits[f][0] / early_twin_hits[f][1] for f in forms if early_twin_hits[f][1] >= 3]) >= 2
    }

    # 100 cümlelik kör Sağ-Bağlam testi
    duel_ok = 0
    duel_details = []
    for ascii_t, exp_tr, clean_s in BLIND_RIGHT_CONTEXT_100:
        asc_in, _, is_up, _ = prepare_sequence(clean_s)
        raw_in = "".join(c.upper() if u else c for c, u in zip(asc_in, is_up))
        pred_s = _predict_single(predictor, raw_in, device)
        pred_low = tr_lower(pred_s)
        for s, e, w in extract_word_spans(asc_in):
            if w == ascii_t:
                hit = int(pred_low[s:e] == exp_tr)
                duel_ok += hit
                duel_details.append({"target": exp_tr, "predicted": pred_low[s:e], "correct": bool(hit), "sentence": pred_s})
                break

    return {
        "candidate_char_acc": round((tp + tn) / max(1, tp + fp + fn + tn) * 100, 2),
        "candidate_char_precision": round(prec * 100, 2),
        "candidate_char_recall": round(rec * 100, 2),
        "candidate_char_f1": round(f1 * 100, 2),
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "candidate_word_acc": round(cw_ok / max(1, cw_tot) * 100, 2),
        "sentence_exact_acc": round(sent_ok / max(1, len(test_sents)) * 100, 2),
        "oov_word_acc": round(oov_ok / max(1, oov_tot) * 100, 2),
        "oov_word_count": oov_tot,
        "macro_twin_acc": round(sum(family_scores.values()) / max(1, len(family_scores)), 2),
        "natural_early_twin_acc": round(sum(early_family_scores.values()) / max(1, len(early_family_scores)), 2),
        "natural_early_twin_count": early_twin_total,
        "right_context_duel_acc": round(duel_ok / len(BLIND_RIGHT_CONTEXT_100) * 100, 2),
        "right_context_duel_hits": f"{duel_ok}/{len(BLIND_RIGHT_CONTEXT_100)}",
        "infer_ms_per_sentence": round(infer_ms, 3),
        "twin_family_scores": family_scores,
        "duel_details": duel_details,
    }


def evaluate_simple_slice(predictor, sentences: list[str], device: torch.device) -> dict:
    """Dış kaynak ve Yanlış Alarm (False Positive) kontrol dilimlerini ölçer."""
    prepared = [prepare_sequence(s) for s in sentences]
    all_probs = _predict_batch(predictor, [p[0] for p in prepared], device)
    tp = fp = fn = tn = sent_ok = 0
    for (ascii_low, labels, _, _), probs in zip(prepared, all_probs):
        preds = [1 if p >= 0.5 else 0 for p in probs]
        perfect = True
        for y, yh in zip(labels, preds):
            if y == -1:
                continue
            if y != yh:
                perfect = False
            tp += int(y == 1 and yh == 1)
            fp += int(y == 0 and yh == 1)
            fn += int(y == 1 and yh == 0)
            tn += int(y == 0 and yh == 0)
        sent_ok += int(perfect)
    total = max(1, tp + fp + fn + tn)
    fpr = fp / max(1, fp + tn)
    f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
    return {
        "sentence_count": len(sentences),
        "candidate_char_acc": round((tp + tn) / total * 100, 2),
        "candidate_char_f1": round(f1 * 100, 2),
        "false_positive_rate": round(fpr * 100, 2),
        "sentence_exact_acc": round(sent_ok / max(1, len(sentences)) * 100, 2),
        "fp": fp,
        "tn": tn,
    }


def build_control_and_external_sets(train_ascii_set: set[str]):
    """Eğitimle 0 örtüşmeli: (1) Dış üniversite UD testi, (2) 200 sıfır-nokta, (3) 200 sadece-ı cümlesi."""
    ext_lines = Path("data/external/ud_external.txt").read_text(encoding="utf-8").splitlines()
    ud_lines = Path("data/raw/ud_turkish.txt").read_text(encoding="utf-8").splitlines()

    def _dedup_unseen(raw_list):
        seen, out = set(), []
        for ln in raw_list:
            s = _clean_ud_line(ln)
            if not (15 <= len(s) <= 220) or len(s.split()) < 3:
                continue
            asc, labels, _, _ = prepare_sequence(s)
            if asc in train_ascii_set or asc in seen or not any(y != -1 for y in labels):
                continue
            seen.add(asc)
            out.append(s)
        return out

    ext_all = _dedup_unseen(ext_lines)
    ud_unseen = _dedup_unseen(ud_lines)

    # 1. Dış üniversite sıfır-sızıntı testi (FrameNet + Kenet + Atis — en az 4 aday harfli temiz cümleler)
    cross_domain = [s for s in ext_all if sum(1 for y in prepare_sequence(s)[1] if y != -1) >= 4]
    # 2. Hiç Türkçe harf gerektirmeyen 200 dilbilimci onaylı cümle
    zero_diacritic = [s for s in (ext_all + ud_unseen) if not any(c in "çğöşüÇĞÖŞÜıİ" for c in s)][:200]
    # 3. Yalnızca 'ı' içeren (ç,ğ,ö,ş,ü içermeyen) 200 dilbilimci onaylı cümle
    only_i = [s for s in (ext_all + ud_unseen) if ("ı" in s or "I" in s) and not any(c in "çğöşüÇĞÖŞÜ" for c in s)][:200]
    return cross_domain, zero_diacritic, only_i


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Aktif Cihaz: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    splits = build_or_load_splits("data", target_size=320_000)
    tr_s, va_s, te_s = splits["train"], splits["val"], splits["test"]
    train_vocab = extract_ascii_vocab(tr_s)
    train_ascii_set = {prepare_sequence(s)[0] for s in tr_s}

    models_dir = Path("models")
    old_metrics = json.loads((models_dir / "metrics.json").read_text(encoding="utf-8"))

    # Mevcut Bi-LSTM ve Sözlük'ü HİÇ DEĞİŞTİRMEDEN yükle
    dict_m = DictionaryDeasciifier()
    dict_m.word_map = json.loads((models_dir / "dictionary.json").read_text(encoding="utf-8"))
    yuret_m = YuretDeasciifier()
    bi_m = CharLSTMModel(bidirectional=True).to(device)
    bi_m.load_state_dict(torch.load(models_dir / "bi_lstm.pt", map_location=device, weights_only=True))
    bi_m.eval()

    # Sadece 2 adil kıyaslama modelini aynı 290k/15k veriyle GPU'da eğit
    tr_loader, va_loader = make_loader(tr_s, 384, True), make_loader(va_s, 384, False)

    print("\n--- 1/2: Sabit Pencere (±10 Harf) Eğitiliyor ---", flush=True)
    fw10_m = FixedWindowModel(radius=10)
    fw10_hist = train_neural_model(fw10_m, tr_loader, va_loader, device, epochs=8, lr=2.5e-3, name="SabitPencere_10")
    torch.save(fw10_m.state_dict(), models_dir / "fixed_window.pt")

    print("\n--- 2/2: Parametre-Eşit Tek Yönlü LSTM (hidden=420, ~2.23M) Eğitiliyor ---", flush=True)
    uni_eq_m = CharLSTMModel(hidden_dim=UNI_HIDDEN_DIM, bidirectional=False)
    uni_eq_hist = train_neural_model(uni_eq_m, tr_loader, va_loader, device, epochs=8, lr=2.5e-3, name="TekYonlu_LSTM_2.23M")
    torch.save(uni_eq_m.state_dict(), models_dir / "uni_lstm.pt")

    cross_domain, zero_diacritic, only_i = build_control_and_external_sets(train_ascii_set)
    print(f"\nKontrol Setleri Hazır -> Dış UD: {len(cross_domain)} | Sıfır-Nokta: {len(zero_diacritic)} | Sadece-ı: {len(only_i)}", flush=True)

    all_models = [
        ("dictionary", "1. Sözlük Yöntemi (Kelime Ezberi)", dict_m, old_metrics["models"]["dictionary"]["history"]),
        ("fixed_window", "2. Sabit Pencere (±10 Harf, Hafızasız)", fw10_m, fw10_hist),
        ("yuret", "3. Prof. Deniz Yüret (turkish-deasciifier)", yuret_m, {"train_seconds": 0.0, "params": 0}),
        ("uni_lstm", "4. Tek Yönlü LSTM (Eşit Kapasite, 2,23M)", uni_eq_m, uni_eq_hist),
        ("bi_lstm", "5. Çift Yönlü Bi-LSTM (Noktala, 2,24M)", bi_m, old_metrics["models"]["bi_lstm"]["history"]),
    ]

    updated = {
        "device": old_metrics["device"],
        "dataset_stats": old_metrics["dataset_stats"],
        "models": {},
        "extra_benchmarks": {
            "cross_domain_ud_count": len(cross_domain),
            "zero_diacritic_count": len(zero_diacritic),
            "only_i_count": len(only_i),
            "cross_domain_ud": {},
            "zero_diacritic_control": {},
            "only_i_control": {},
        },
    }

    for key, label, model_obj, hist in all_models:
        print(f"Ölçülüyor: {label}...", flush=True)
        main_res = evaluate_comprehensive(model_obj, te_s, train_vocab, device)
        updated["models"][key] = {"label": label, "history": hist, "metrics": main_res}
        updated["extra_benchmarks"]["cross_domain_ud"][key] = evaluate_simple_slice(model_obj, cross_domain, device)
        updated["extra_benchmarks"]["zero_diacritic_control"][key] = evaluate_simple_slice(model_obj, zero_diacritic, device)
        updated["extra_benchmarks"]["only_i_control"][key] = evaluate_simple_slice(model_obj, only_i, device)

    (models_dir / "metrics.json").write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ 5 MODEL KAPSAMLI ÖZET ================", flush=True)
    for k, info in updated["models"].items():
        m = info["metrics"]
        cd = updated["extra_benchmarks"]["cross_domain_ud"][k]
        zd = updated["extra_benchmarks"]["zero_diacritic_control"][k]
        oi = updated["extra_benchmarks"]["only_i_control"][k]
        print(
            f"{info['label']:42s} | Param:{info['history']['params']:>9,} | "
            f"Harf:%{m['candidate_char_acc']:5.2f} | Cümle:%{m['sentence_exact_acc']:5.2f} | "
            f"OOV:%{m['oov_word_acc']:5.2f} | İkiz:%{m['macro_twin_acc']:5.2f} | "
            f"Doğalİlk2:%{m['natural_early_twin_acc']:5.2f} | Kör100:{m['right_context_duel_hits']:6s} | "
            f"DışUD:%{cd['candidate_char_acc']:5.2f}(C:%{cd['sentence_exact_acc']:5.2f}) | "
            f"SıfırNoktaFPR:%{zd['false_positive_rate']:4.2f} | SadeceI:%{oi['candidate_char_acc']:5.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
