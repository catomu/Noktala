"""
Noktala — GPU Eğitim Döngüsü ve 3 Dilimli Bilimsel Değerlendirme Modülü.
Sözlük, Sabit Pencere (±5 harf), Tek Yönlü LSTM ve Çift Yönlü Bi-LSTM modellerini
RTX 4070 (CUDA) üzerinde eğitir ve sonuçları models/ klasörüne kaydeder.
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn

from src.data_loader import AMBIGUOUS_TWINS, build_or_load_splits, extract_ascii_vocab, make_loader
from src.lstm_models import CharLSTMModel, DictionaryDeasciifier, FixedWindowModel, UNI_HIDDEN_DIM, predict_with_model
from src.text_utils import CANDIDATE_CHARS, CHAR2IDX, extract_word_spans, prepare_sequence, tr_lower

# Sağ taraftaki kelimeden anlamı çözülen 14 ikiz çift (28 tanısal cümle — eğitime girmez)
CHALLENGE_DUELS = [
    ("aci", "acı", "Acı çekiyorum doktor bey, ağrım dinmiyor."),
    ("aci", "açı", "Açı doksan derece olarak cetvelle ölçüldü."),
    ("oldu", "öldü", "İki kişi öldü ama doktorlar diğer yaralıları kurtardı."),
    ("oldu", "oldu", "İki hafta oldu hala başvurudan haber gelmedi."),
    ("dus", "duş", "Sıcak bir duş alıp hemen yatağa uzandım."),
    ("dus", "düş", "Korkunç bir düş görüp gece ter içinde uyandım."),
    ("tas", "tas", "Bir tas sıcak mercimek çorbası içip ısındım."),
    ("tas", "taş", "Bir taş atıp terk edilmiş binanın camını kırdı."),
    ("isin", "işin", "Bu işin içinden nasıl çıkacağız hiç bilmiyorum."),
    ("isin", "ışın", "Bu ışın mercekten kırılıp doğrudan ekrana yansıdı."),
    ("gol", "göl", "Göl kenarında sabah erkenden balık tutmaya gittik."),
    ("gol", "gol", "Gol atınca tüm stadyum sevinçle ayağa kalktı."),
    ("koy", "köy", "Köy meydanında asırlık bir çınar ağacı vardı."),
    ("koy", "koy", "Koy bardağı mutfak masasının üstüne lütfen."),
    ("kus", "kuş", "Kuş sesleriyle ormanda huzurla uyandık."),
    ("kus", "küs", "Küs olduğu için iki gündür benimle hiç konuşmuyor."),
    ("on", "ön", "Ön sırada oturan öğrenciler tahtayı çok net gördü."),
    ("on", "on", "On dakika içinde sınav başlayacak, yerlerinize geçin."),
    ("uc", "üç", "Üç kişi yarışmadan tam puan alarak birinci seçildi."),
    ("uc", "uç", "Uç kısmına sivri bir metal parça takılmıştı."),
    ("sik", "şık", "Şık giyinmeyi seven çok zarif bir davetliydi."),
    ("sik", "sık", "Sık tekrarlanan bağlantı hataları sistemi yavaşlattı."),
    ("yas", "yas", "Yas ilan edilince ülkedeki bayraklar yarıya indirildi."),
    ("yas", "yaş", "Yaş ilerledikçe insan olaylara daha sabırlı yaklaşıyor."),
    ("kor", "kör", "İki gözü kör olmuş yaşlı adama komşuları yardım etti."),
    ("kor", "kor", "Sönen ateşteki kor parçaları karanlıkta parlıyordu."),
    ("sac", "saç", "Uzun sarı saç modelleri bu yaz oldukça popüler."),
    ("sac", "sac", "İnce demir sac üzerinde odun ateşinde gözleme pişirdik."),
]


def _masked_bce(logits: torch.Tensor, targets: torch.Tensor, crit: nn.Module) -> torch.Tensor:
    mask = targets >= 0.0
    return crit(logits[mask], targets[mask])


def train_neural_model(model: nn.Module, train_loader, val_loader, device: torch.device, epochs: int = 10, lr: float = 2.5e-3, name: str = "Model") -> dict:
    """Modeli aday harf maskesi üzerinde BCEWithLogitsLoss ve AMP ile GPU'da eğitir."""
    model.to(device)
    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best_val, best_state = {"train_loss": [], "val_loss": []}, float("inf"), None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_sum = 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = _masked_bce(model(x), y, crit)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tr_sum += loss.item()
        sched.step()

        model.eval()
        va_sum = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    va_sum += _masked_bce(model(x), y, crit).item()

        tr_l, va_l = tr_sum / max(1, len(train_loader)), va_sum / max(1, len(val_loader))
        history["train_loss"].append(round(tr_l, 5))
        history["val_loss"].append(round(va_l, 5))
        print(f"[{name}] Epoch {ep:02d}/{epochs} | Train: {tr_l:.4f} | Val: {va_l:.4f}", flush=True)
        if va_l < best_val:
            best_val = va_l
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    history["train_seconds"] = round(time.perf_counter() - t0, 2)
    history["params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return history


@torch.no_grad()
def _batch_probs(predictor, ascii_sents: list[str], device: torch.device, batch_size: int = 256) -> list[list[float]]:
    if isinstance(predictor, DictionaryDeasciifier):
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


def evaluate_all_slices(predictor, test_sentences: list[str], train_vocab: set[str], device: torch.device) -> dict:
    """Genel Aday Harf/Kelime, OOV Yeni Kelimeler, Doğal İkizler ve Sağ-Bağlam Düellosunu ölçer."""
    prepared = [prepare_sequence(s) for s in test_sentences]
    t0 = time.perf_counter()
    all_probs = _batch_probs(predictor, [p[0] for p in prepared], device)
    infer_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(test_sentences))

    tp = fp = fn = tn = cw_ok = cw_tot = oov_ok = oov_tot = 0
    twin_hits: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    for sent, (ascii_low, labels, _, _), probs in zip(test_sentences, prepared, all_probs):
        low_tr = tr_lower(sent)
        preds = [1 if p >= 0.5 else 0 for p in probs]
        for y, yh in zip(labels, preds):
            if y == -1:
                continue
            tp += int(y == 1 and yh == 1)
            fp += int(y == 0 and yh == 1)
            fn += int(y == 1 and yh == 0)
            tn += int(y == 0 and yh == 0)

        for s, e, ascii_w in extract_word_spans(ascii_low):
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

    family_scores = {
        k: round(sum(accs) / len(accs) * 100, 2)
        for k, forms in AMBIGUOUS_TWINS.items()
        if len(accs := [twin_hits[f][0] / twin_hits[f][1] for f in forms if twin_hits[f][1] >= 5]) >= 2
    }

    duel_ok, duel_details = 0, []
    for ascii_t, exp_tr, clean_s in CHALLENGE_DUELS:
        asc_in, _, is_up, _ = prepare_sequence(clean_s)
        raw_in = "".join(c.upper() if u else c for c, u in zip(asc_in, is_up))
        pred_s, _ = predictor.predict_text(raw_in, False) if isinstance(predictor, DictionaryDeasciifier) else predict_with_model(predictor, raw_in, device, False)
        pred_low = tr_lower(pred_s)
        for s, e, w in extract_word_spans(asc_in):
            if w == ascii_t:
                hit = int(pred_low[s:e] == exp_tr)
                duel_ok += hit
                duel_details.append({"target": exp_tr, "predicted": pred_low[s:e], "correct": bool(hit), "sentence": pred_s})
                break

    return {
        "candidate_char_acc": round((tp + tn) / max(1, tp + fp + fn + tn) * 100, 2),
        "candidate_char_f1": round((2 * tp) / max(1, 2 * tp + fp + fn) * 100, 2),
        "candidate_word_acc": round(cw_ok / max(1, cw_tot) * 100, 2),
        "oov_word_acc": round(oov_ok / max(1, oov_tot) * 100, 2),
        "oov_word_count": oov_tot,
        "macro_twin_acc": round(sum(family_scores.values()) / max(1, len(family_scores)), 2),
        "right_context_duel_acc": round(duel_ok / len(CHALLENGE_DUELS) * 100, 2),
        "right_context_duel_hits": f"{duel_ok}/{len(CHALLENGE_DUELS)}",
        "infer_ms_per_sentence": round(infer_ms, 3),
        "twin_family_scores": family_scores,
        "duel_details": duel_details,
    }


def run_training_pipeline(epochs: int = 8, target_size: int = 320_000):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Aktif Cihaz: {device} ({dev_name})", flush=True)

    splits = build_or_load_splits("data", target_size=target_size)
    st = splits.get("stats", {})
    tr_s, va_s, te_s = splits["train"], splits["val"], splits["test"]
    print(
        f"Temiz Havuz: {st.get('pool_clean_sentences', 0):,} cümle ({st.get('pool_clean_words', 0):,} kelime) | "
        f"Seçilen: {len(tr_s) + len(va_s) + len(te_s):,} ({st.get('selected_words', 0):,} kelime) | "
        f"Kullanılmayan Yedek: {st.get('unused_clean_sentences', 0):,} cümle ({st.get('unused_clean_words', 0):,} kelime)",
        flush=True,
    )
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    train_vocab = extract_ascii_vocab(tr_s)

    t0 = time.perf_counter()
    dict_m = DictionaryDeasciifier().fit(tr_s)
    dict_sec = round(time.perf_counter() - t0, 2)
    (models_dir / "dictionary.json").write_text(json.dumps(dict_m.word_map, ensure_ascii=False), encoding="utf-8")

    tr_loader, va_loader = make_loader(tr_s, 384, True), make_loader(va_s, 384, False)
    specs = [
        ("fixed_window", "Sabit Pencere (±10 Harf, Hafızasız)", FixedWindowModel(radius=10)),
        ("uni_lstm", "Tek Yönlü LSTM (Eşit Kapasite, Soldan Sağa)", CharLSTMModel(hidden_dim=UNI_HIDDEN_DIM, bidirectional=False)),
        ("bi_lstm", "Çift Yönlü Bi-LSTM (Noktala)", CharLSTMModel(bidirectional=True)),
    ]
    report = {
        "device": dev_name,
        "dataset_stats": {"train_count": len(tr_s), "val_count": len(va_s), "test_count": len(te_s), "train_unique_ascii_words": len(train_vocab), **splits.get("stats", {})},
        "models": {"dictionary": {"label": "Sözlük Yöntemi (Kelime Ezberi)", "history": {"train_seconds": dict_sec, "params": len(dict_m.word_map)}, "metrics": evaluate_all_slices(dict_m, te_s, train_vocab, device)}},
    }
    for key, label, net in specs:
        hist = train_neural_model(net, tr_loader, va_loader, device, epochs=epochs, lr=2.5e-3, name=key)
        torch.save(net.state_dict(), models_dir / f"{key}.pt")
        report["models"][key] = {"label": label, "history": hist, "metrics": evaluate_all_slices(net, te_s, train_vocab, device)}

    (models_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for info in report["models"].values():
        m = info["metrics"]
        print(f"{info['label']:36s} | Harf: %{m['candidate_char_acc']:5.2f} | OOV: %{m['oov_word_acc']:5.2f} | İkiz: %{m['macro_twin_acc']:5.2f} | Düello: {m['right_context_duel_hits']}", flush=True)


if __name__ == "__main__":
    run_training_pipeline()
