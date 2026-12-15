"""
Noktala — Bağlam Duyarlı Türkçe Karakter Düzeltici (Bi-LSTM).
Çalıştırmak için: baslat.bat (veya streamlit run app.py)
"""

import html
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from src.data_loader import AMBIGUOUS_TWINS
from src.lstm_models import (
    CharLSTMModel,
    DictionaryDeasciifier,
    FixedWindowModel,
    explain_word_occlusion,
    predict_with_model,
)
from src.text_utils import CANDIDATE_CHARS, extract_word_spans, prepare_sequence

st.set_page_config(page_title="Noktala — Türkçe Karakter Düzeltici", layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stToolbar"], [data-testid="stSidebar"], footer { display: none !important; }
    .block-container { max-width: 1080px; padding-top: 2rem; }
    .out-box {
        min-height: 132px; padding: 14px 16px; border-radius: 8px;
        background: #f8fafc; border: 1px solid #cbd5e1;
        font-size: 1.08rem; line-height: 1.65; color: #0f172a;
    }
    .out-placeholder { color: #94a3b8; font-size: 0.98rem; }
    .cmp-box {
        padding: 12px 14px; border-radius: 6px; background: #ffffff;
        border: 1px solid #e2e8f0; min-height: 76px; font-size: 0.96rem; line-height: 1.55;
    }
    .chg { color: #1d4ed8; font-weight: 600; border-bottom: 2px solid #93c5fd; }
    </style>
    """,
    unsafe_allow_html=True,
)

EXAMPLES = {
    "oldu / öldü": "Trafik kazasinda iki kisi oldu, ailesi cok uzgun. Sinav sonuclari ise bugun belli oldu.",
    "açısı / acı": "Dik acisi doksan derecedir ama dis agrisi cok kotu aci veriyor.",
    "ön / on ve üç / uç": "On sirada oturan uc ogrenci, on dakika icinde uc kismina dokundu.",
    "şık / sık ve uzun ek": "Sik giyinmeyi seven davetli, sik tekrarlanan hatalardan cozumleyemeyeceklermis gibi sikayet etti.",
    "duş / düş ve tas / taş": "Sicak bir dus alip uyudum, gece korkunc bir dus gordum. Bir tas sicak corba ictim, suya bir tas attim.",
}


@st.cache_resource
def load_all_models():
    models_dir = Path("models")
    if not (models_dir / "bi_lstm.pt").exists() or not (models_dir / "metrics.json").exists():
        return None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dict_m = DictionaryDeasciifier()
    dict_m.word_map = json.loads((models_dir / "dictionary.json").read_text(encoding="utf-8"))

    def _load(net, fname):
        net.load_state_dict(torch.load(models_dir / fname, map_location=device, weights_only=True))
        return net.to(device).eval()

    return {
        "device": device,
        "dict": dict_m,
        "fw": _load(FixedWindowModel(), "fixed_window.pt"),
        "uni": _load(CharLSTMModel(bidirectional=False), "uni_lstm.pt"),
        "bi": _load(CharLSTMModel(bidirectional=True), "bi_lstm.pt"),
        "metrics": json.loads((models_dir / "metrics.json").read_text(encoding="utf-8")),
    }


def format_diff(src: str, dst: str) -> str:
    parts = []
    for a, b in zip(src, dst):
        esc = html.escape(b)
        changed = a.lower() != b.lower() or (a in "Ii" and b in "İı")
        parts.append(f"<span class='chg'>{esc}</span>" if changed else esc)
    return "".join(parts)


st.markdown("## Noktala")
st.caption("Bağlam Duyarlı Türkçe Karakter Düzeltici (Bi-LSTM)")

bundle = load_all_models()
if bundle is None:
    st.error("Model dosyaları (`models/`) bulunamadı. Önce `python -m src.train_eval` komutunu çalıştırın.")
    st.stop()

device, metrics_data = bundle["device"], bundle["metrics"]
tab_app, tab_eval = st.tabs(["Metin Düzeltici", "Test Sonuçları"])

with tab_app:
    if "input_text" not in st.session_state:
        st.session_state.input_text = ""

    def _set_text(val: str):
        st.session_state.input_text = val

    left_col, right_col = st.columns(2, gap="large")
    with left_col:
        st.markdown("**Giriş (Noktasız Türkçe)**")
        user_text = st.text_area(
            "Giriş",
            key="input_text",
            height=132,
            label_visibility="collapsed",
            placeholder="Noktasız bir Türkçe cümle yazın. Örnek: kazada iki kisi oldu, cok uzgunum",
        )
        b1, b2, b3 = st.columns([2, 1.4, 3])
        b1.button("Düzelt", type="primary", use_container_width=True)
        b2.button("Temizle", on_click=_set_text, args=("",), use_container_width=True)
        preserve_tr = b3.checkbox("Yazılmış Türkçe harfleri koru", value=False)

    active_text = user_text.strip()
    bi_out, bi_probs = ("", [])
    if active_text:
        bi_out, bi_probs = predict_with_model(bundle["bi"], active_text, device, preserve_existing=preserve_tr)

    with right_col:
        st.markdown("**Düzeltilmiş Çıktı (Bi-LSTM)**")
        if active_text:
            st.markdown(f"<div class='out-box'>{format_diff(active_text, bi_out)}</div>", unsafe_allow_html=True)
        else:
            st.markdown(
                "<div class='out-box out-placeholder'>Sol kutuya cümle yazıp Düzelt butonuna basın veya aşağıdan bir test örneği seçin.</div>",
                unsafe_allow_html=True,
            )

    st.caption("Hazır test örnekleri (tıklayınca sol kutuya yüklenir):")
    for col, (lbl, txt) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        col.button(lbl, on_click=_set_text, args=(txt,), use_container_width=True)

    if active_text:
        st.divider()
        st.markdown("#### Diğer Modellerle Karşılaştırma")
        dict_out, _ = bundle["dict"].predict_text(active_text, preserve_existing=preserve_tr)
        fw_out, _ = predict_with_model(bundle["fw"], active_text, device, preserve_existing=preserve_tr)
        uni_out, _ = predict_with_model(bundle["uni"], active_text, device, preserve_existing=preserve_tr)

        for col, (title, out_txt) in zip(
            st.columns(4),
            [
                ("1. Sözlük (Bağlamsız)", dict_out),
                ("2. Sabit Pencere (±5 Harf)", fw_out),
                ("3. Tek Yönlü LSTM", uni_out),
                ("4. Çift Yönlü Bi-LSTM", bi_out),
            ],
        ):
            col.caption(title)
            col.markdown(f"<div class='cmp-box'>{format_diff(active_text, out_txt)}</div>", unsafe_allow_html=True)

        ascii_low, _, _, _ = prepare_sequence(active_text)
        spans = extract_word_spans(ascii_low)
        cand_words = [(i, s, e, w) for i, (s, e, w) in enumerate(spans) if any(c in CANDIDATE_CHARS for c in w)]
        if cand_words and len(spans) >= 2:
            with st.expander("Model kararı hangi kelimeden anladı? (İncele)"):
                def_idx = next((k for k, (_, _, _, w) in enumerate(cand_words) if w in AMBIGUOUS_TWINS), 0)
                opts = [f"{bi_out[s:e]}  (girdi: {w})" for _, s, e, w in cand_words]
                picked = st.selectbox("İncelenecek kelime:", range(len(cand_words)), index=def_idx, format_func=lambda k: opts[k])
                w_idx, w_s, w_e, _ = cand_words[picked]
                lc, rc = st.columns([3, 2])
                with lc:
                    impacts = explain_word_occlusion(bundle["bi"], active_text, w_idx, device)[:6]
                    if impacts:
                        imp_df = pd.DataFrame(
                            [{"Kelime": bi_out[spans[d["word_idx"]][0]:spans[d["word_idx"]][1]], "Karara Etkisi (%)": round(d["impact"] * 100, 1)} for d in impacts]
                        )
                        st.bar_chart(imp_df.set_index("Kelime"), horizontal=True, height=200)
                with rc:
                    c_rows = [
                        {"Girdi": ascii_low[p], "Çıktı": bi_out[p], "Olasılık (%)": round(bi_probs[p] * 100, 1)}
                        for p in range(w_s, w_e) if ascii_low[p] in CANDIDATE_CHARS
                    ]
                    st.dataframe(pd.DataFrame(c_rows), hide_index=True, use_container_width=True)

with tab_eval:
    ds = metrics_data["dataset_stats"]
    m_bi = metrics_data["models"]["bi_lstm"]["metrics"]
    for col, (lbl, val) in zip(
        st.columns(4),
        [
            ("Bi-LSTM Aday Harf Doğruluğu", f"%{m_bi['candidate_char_acc']}"),
            ("Yeni / Eklemeli Kelimeler (OOV)", f"%{m_bi['oov_word_acc']}"),
            ("İkiz Kelimeler Dengeli Skor", f"%{m_bi['macro_twin_acc']}"),
            ("Sağ-Bağlam Testi (28 Cümle)", f"{m_bi['right_context_duel_hits']} (%{m_bi['right_context_duel_acc']})"),
        ],
    ):
        col.metric(lbl, val)

    rows = [
        {
            "Model": (inf := metrics_data["models"][k])["label"],
            "Aday Harf (%)": (mm := inf["metrics"])["candidate_char_acc"],
            "Aday Harf F1 (%)": mm["candidate_char_f1"],
            "Yeni Kelimeler - OOV (%)": mm["oov_word_acc"],
            "İkiz Kelimeler (%)": mm["macro_twin_acc"],
            "Sağ-Bağlam (28 Cümle)": f"{mm['right_context_duel_hits']} (%{mm['right_context_duel_acc']})",
            "Eğitim (sn)": inf["history"]["train_seconds"],
        }
        for k in ["dictionary", "fixed_window", "uni_lstm", "bi_lstm"]
    ]
    st.markdown("#### 4 Modelin Karşılaştırmalı Test Karnesi")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(
        f"Ölçümler sabit harfler hariç yalnızca {{c, g, i, o, s, u}} aday harfleri üzerinden, "
        f"eğitimde görülmemiş {ds['test_count']:,} gerçek Türkçe test cümlesi ile yapılmıştır."
    )

    st.markdown("#### Doğrulama Kaybı (Validation Loss) Grafiği")
    loss_df = pd.DataFrame({
        "Sabit Pencere": metrics_data["models"]["fixed_window"]["history"]["val_loss"],
        "Tek Yönlü LSTM": metrics_data["models"]["uni_lstm"]["history"]["val_loss"],
        "Çift Yönlü Bi-LSTM": metrics_data["models"]["bi_lstm"]["history"]["val_loss"],
    })
    loss_df.index = [f"Epoch {i+1}" for i in range(len(loss_df))]
    st.line_chart(loss_df, height=240)
