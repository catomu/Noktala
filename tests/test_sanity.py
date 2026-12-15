"""
Noktala — Birim ve Bütünlük Testleri (pytest).
Türkçe I/İ/ı/i hizalamasını, kirli veri filtresini ve 4 modelin çıktı boyutlarını doğrular.
"""

import torch

from src.lstm_models import (
    CharLSTMModel,
    DictionaryDeasciifier,
    FixedWindowModel,
    UNI_HIDDEN_DIM,
    YuretDeasciifier,
    apply_word_locks,
    explain_word_occlusion,
    predict_with_model,
)
from src.text_utils import is_clean_turkish_sentence, prepare_sequence, reconstruct_text


def test_turkish_case_and_roundtrip():
    original = "İstanbul ve Isparta'da öğrencilerin sınav sonuçları açıklandı!"
    ascii_low, labels, is_upper, _ = prepare_sequence(original)
    assert len(ascii_low) == len(original) == len(labels) == len(is_upper)
    preds = [y if y != -1 else 0 for y in labels]
    restored = reconstruct_text(ascii_low, preds, is_upper)
    assert restored == original


def test_partial_turkish_locking():
    mixed = "çok uzgunum"
    ascii_low, _, is_upper, locked = prepare_sequence(mixed)
    # Model tüm harflere 0 dese bile kullanıcının yazdığı 'ç' korunmalı
    restored = reconstruct_text(ascii_low, [0] * len(ascii_low), is_upper, locked)
    assert restored.startswith("ç")


def test_hygiene_filter_blocks_unaccented_poison():
    assert not is_clean_turkish_sentence("cok guzel bir filmdi kesinlikle izleyin arkadaslar")
    assert not is_clean_turkish_sentence("Türkiye (İngilizce: Turkey) bir ülkedir.")
    assert is_clean_turkish_sentence("Trafik kazasında iki kişi öldü, ailesi çok üzgün.")


def test_all_models_and_word_occlusion():
    device = torch.device("cpu")
    train_sents = ["Trafik kazasında iki kişi öldü.", "Sınav sonuçları bugün belli oldu."]
    sample = "trafik kazasinda iki kisi oldu"

    dict_model = DictionaryDeasciifier().fit(train_sents)
    d_out, d_probs = dict_model.predict_text(sample)
    assert len(d_out) == len(sample) and len(d_probs) == len(sample)

    yuret_model = YuretDeasciifier()
    y_out, y_probs = yuret_model.predict_text(sample)
    assert len(y_out) == len(sample) and len(y_probs) == len(sample)

    for net in [
        FixedWindowModel(radius=10),
        CharLSTMModel(hidden_dim=UNI_HIDDEN_DIM, bidirectional=False),
        CharLSTMModel(bidirectional=True),
    ]:
        out, probs = predict_with_model(net, sample, device)
        assert len(out) == len(sample)
        assert all(0.0 <= p <= 1.0 for p in probs)

    bilstm = CharLSTMModel(bidirectional=True)
    impacts = explain_word_occlusion(bilstm, sample, target_word_idx=4, device=device)
    assert len(impacts) == 4
    assert all(item["impact"] >= 0.0 for item in impacts)


def test_word_lock_and_multiline_newline():
    orig = "töm eve geldi\nOgrencı cevap verdi"
    fake_out = "tom eve geldi\nÖğrenci cevap verdi"
    locked = apply_word_locks(orig, fake_out, {"töm"})
    assert locked.startswith("töm eve geldi\nÖğrenci")


def test_streamlit_app_renders_cleanly():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = str(Path(__file__).resolve().parents[1] / "app.py")
    at = AppTest.from_file(app_path, default_timeout=30).run()
    assert not at.exception
    assert at.text_area[0].value == ""
    # Örnek butonuna tıkla ve ardından Temizle butonuna tıkla
    at.button[2].click().run()
    assert not at.exception
    assert "oldu" in at.text_area[0].value
    at.button[1].click().run()
    assert not at.exception
    assert at.text_area[0].value == ""
    assert len(at.metric) == 4

