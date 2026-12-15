"""
Noktala — Bağlam Duyarlı Türkçe Karakter Düzeltici (Bi-LSTM).
Çalıştırmak için: baslat.bat (veya streamlit run app.py)
"""

import base64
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
    UNI_HIDDEN_DIM,
    YuretDeasciifier,
    apply_word_locks,
    explain_word_occlusion,
    predict_with_model,
)
from src.text_utils import CANDIDATE_CHARS, extract_word_spans, prepare_sequence

st.set_page_config(page_title="Noktala — Türkçe Karakter Düzeltici", layout="wide")

st.markdown(
    """
    <style>
    header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSidebar"], footer { display: none !important; }
    .block-container { max-width: 1120px; padding-top: 2.2rem; }
    .out-box {
        min-height: 132px; padding: 14px 16px; border-radius: 8px;
        background: #f8fafc; border: 1px solid #cbd5e1;
        font-size: 1.06rem; line-height: 1.65; color: #0f172a; white-space: pre-wrap;
    }
    .out-placeholder { color: #94a3b8; font-size: 0.96rem; }
    .cmp-box {
        padding: 10px 12px; border-radius: 6px; background: #ffffff;
        border: 1px solid #e2e8f0; min-height: 76px; font-size: 0.91rem;
        line-height: 1.5; white-space: pre-wrap;
    }
    .chg { color: #1d4ed8; font-weight: 600; border-bottom: 2px solid #93c5fd; }
    .step-card {
        padding: 12px 14px; border-radius: 8px; background: #f8fafc;
        border: 1px solid #e2e8f0; height: 100%; font-size: 0.92rem; line-height: 1.5;
    }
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
        "fw": _load(FixedWindowModel(radius=10), "fixed_window.pt"),
        "yuret": YuretDeasciifier(),
        "uni": _load(CharLSTMModel(hidden_dim=UNI_HIDDEN_DIM, bidirectional=False), "uni_lstm.pt"),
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


logo_path = Path("assets/logo.png")
if logo_path.exists():
    b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
    st.markdown(
        f"<div style='margin-bottom:6px'><img src='data:image/png;base64,{b64}' style='height:54px;width:auto;display:block;image-rendering:auto' alt='Noktala'/></div>",
        unsafe_allow_html=True,
    )
else:
    st.markdown("## Noktala")
st.caption("Bağlam Duyarlı Türkçe Karakter Düzeltici (Bi-LSTM)")

bundle = load_all_models()
if bundle is None:
    st.error("Model dosyaları (`models/`) bulunamadı. Önce `python -m src.train_eval` çalıştırın.")
    st.stop()

device, metrics_data = bundle["device"], bundle["metrics"]
ds = metrics_data["dataset_stats"]
m_bi = metrics_data["models"]["bi_lstm"]["metrics"]
eb = metrics_data.get("extra_benchmarks", {})

tab_app, tab_info, tab_eval, tab_analysis = st.tabs([
    "Metin Düzeltici",
    "Proje ve Eğitim",
    "Test Sonuçları",
    "Karar Mantığı ve Hatalar",
])

# ==================== SEKME 1: METİN DÜZELTİCİ ====================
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
        b1, b2, _ = st.columns([2, 1.4, 3])
        b1.button("Düzelt", type="primary", use_container_width=True)
        b2.button("Temizle", on_click=_set_text, args=("",), use_container_width=True)

    active_text = user_text.strip()
    locked_words: set[str] = set()
    ascii_low, spans = ("", [])
    if active_text:
        ascii_low, _, _, _ = prepare_sequence(active_text)
        spans = extract_word_spans(ascii_low)
        unique_orig_words = list(dict.fromkeys(active_text[s:e] for s, e, _ in spans))
        picked_locks = st.multiselect(
            "Dokunulmayacak kelimeler (isteğe bağlı — model cümleyi tam okur ama seçilen kelimeleri değiştirmez):",
            options=unique_orig_words,
            placeholder="İstisna olarak korumak istediğiniz kelimeleri seçin...",
        )
        locked_words = set(picked_locks)

    bi_out, bi_probs = ("", [])
    if active_text:
        bi_raw, bi_probs = predict_with_model(bundle["bi"], active_text, device, preserve_existing=False)
        bi_out = apply_word_locks(active_text, bi_raw, locked_words)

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
        st.markdown("#### 5 Model Yan Yana Karşılaştırma")
        dict_out = apply_word_locks(active_text, bundle["dict"].predict_text(active_text, False)[0], locked_words)
        fw_out = apply_word_locks(active_text, predict_with_model(bundle["fw"], active_text, device, False)[0], locked_words)
        yuret_out = apply_word_locks(active_text, bundle["yuret"].predict_text(active_text, False)[0], locked_words)
        uni_out = apply_word_locks(active_text, predict_with_model(bundle["uni"], active_text, device, False)[0], locked_words)

        for col, (title, out_txt) in zip(
            st.columns(5),
            [
                ("1. Sözlük", dict_out),
                ("2. Pencere (±10)", fw_out),
                ("3. Deniz Yüret", yuret_out),
                ("4. Tek Yönlü LSTM", uni_out),
                ("5. Bi-LSTM (Noktala)", bi_out),
            ],
        ):
            col.caption(title)
            col.markdown(f"<div class='cmp-box'>{format_diff(active_text, out_txt)}</div>", unsafe_allow_html=True)

        cand_words = [(i, s, e, w) for i, (s, e, w) in enumerate(spans) if any(c in CANDIDATE_CHARS for c in w)]
        if cand_words and len(spans) >= 2:
            with st.expander("Model kararı hangi kelimeden anladı? (İncele)"):
                def_idx = next((k for k, (_, _, _, w) in enumerate(cand_words) if w in AMBIGUOUS_TWINS), 0)
                opts = [f"{bi_out[s:e]}  (girdi: {w})" for _, s, e, w in cand_words]
                picked = st.selectbox("İncelenecek kelime:", range(len(cand_words)), index=def_idx, format_func=lambda k: opts[k])
                w_idx, w_s, w_e, _ = cand_words[picked]
                impacts = explain_word_occlusion(bundle["bi"], active_text, w_idx, device)[:6]
                cand_ps = [bi_probs[p] for p in range(w_s, w_e) if ascii_low[p] in CANDIDATE_CHARS]

                if impacts and impacts[0]["impact"] >= 0.01:
                    top_s, top_e, _ = spans[impacts[0]["word_idx"]]
                    st.markdown(
                        f"**Özet:** Model **`{bi_out[w_s:w_e]}`** kararını verirken cümlede en çok "
                        f"**`{bi_out[top_s:top_e]}`** kelimesinden (**%{impacts[0]['impact']*100:.1f}** etki) etkilendi."
                    )
                else:
                    st.markdown(f"**Özet:** **`{bi_out[w_s:w_e]}`** kararı ağırlıklı olarak kelimenin kendi iç harf yapısından (ünlü uyumu) verildi.")

                if any(0.35 <= p <= 0.65 for p in cand_ps):
                    st.caption("Not: Bu kelimede en az bir aday harf %50 karar sınırına yakın (%35–%65 kararsız bölge); bağımsız harf eşiği nedeniyle melez sapma görülebilir.")

                lc, rc = st.columns([3, 2])
                with lc:
                    if impacts:
                        imp_df = pd.DataFrame([
                            {"İpucu Kelime": bi_out[spans[d["word_idx"]][0]:spans[d["word_idx"]][1]], "Karara Etkisi (%)": round(d["impact"] * 100, 1)}
                            for d in impacts
                        ])
                        st.bar_chart(imp_df.set_index("İpucu Kelime"), horizontal=True, height=200)
                with rc:
                    c_rows = [
                        {"Girdi": ascii_low[p], "Çıktı": bi_out[p], "Türkçe Olasılığı (%)": round(bi_probs[p] * 100, 1)}
                        for p in range(w_s, w_e) if ascii_low[p] in CANDIDATE_CHARS
                    ]
                    st.dataframe(pd.DataFrame(c_rows), hide_index=True, use_container_width=True)

# ==================== SEKME 2: PROJE VE EĞİTİM ====================
with tab_info:
    st.markdown("#### 1. Problem Tanımı ve Mimari Tercih")
    st.markdown(
        "Türkçe karakterler (`ç, ğ, ı, İ, ö, ş, ü`) olmadan yazılmış cümlelerin bağlama göre geri kazanımı iki sebeple basit sözlüklerle çözülemez: "
        "(1) **Sondan eklemeli morfoloji** nedeniyle eğitimde görülmemiş çekimler (OOV) oluşur, "
        "(2) **`oldu/öldü`, `acı/açı`, `ön/on`, `duş/düş`** gibi ikiz kelimeler ancak cümle boyu bağlamla ayrılır. "
        "Giriş ve çıkış uzunluğu birebir eşit olduğu için harf yutma riski olan `Seq2Seq` yerine **1-to-1 Aday Harf Etiketleme** "
        "(yalnızca `{c, g, i, o, s, u}` harflerinde ikili karar) ve saf **2 katmanlı Çift Yönlü Bi-LSTM (`2,24M` parametre)** seçilmiştir."
    )

    st.markdown("#### 2. Literatürde Benzer Çalışmalar (Türkiye ve Dünya)")
    lit_df = pd.DataFrame([
        {"Çalışma / Kaynak": "Prof. Dr. Deniz Yüret (Koç Üni., ISCIS 2006)", "Dil": "Türkçe", "Yöntem": "Greedy Prepend Karar Listesi (±10 harf)", "Noktala ile İlişkisi": "Türkiye'nin klasik standardı; aynı 21.798 cümlede doğrudan yarıştırıldı."},
        {"Çalışma / Kaynak": "Zemberek-NLP (Akın) & Haşim Sak vd.", "Dil": "Türkçe", "Yöntem": "Biçimbilimsel (morfolojik) analiz + kural/sözlük", "Noktala ile İlişkisi": "Kural ve sözlük temelli klasik Türkçe NLP boru hatları."},
        {"Çalışma / Kaynak": "Náplava, Straka, Straňák & Hajič (LREC 2018)", "Dil": "Çekçe, Rumence, Lehçe, Vietnamca (+12 dil)", "Yöntem": "Karakter Seviyesi Bi-LSTM (sonrasında BERT)", "Noktala ile İlişkisi": "Noktalı dillerde Bi-LSTM mimarisinin üstünlüğünü kanıtlayan öncü çalışma."},
        {"Çalışma / Kaynak": "Alqahtani, Mishra & Diab (EMNLP 2019)", "Dil": "Arapça, Vietnamca, Yoruba", "Yöntem": "Bi-LSTM vs. Geniş Pencereli CNN", "Noktala ile İlişkisi": "Bizim Sabit Pencere (±10 CNN) vs. Bi-LSTM deneyimizin literatür karşılığı."},
    ])
    st.dataframe(lit_df, hide_index=True, use_container_width=True)

    st.markdown("#### 3. Açık Veri Kaynakları ve Temizleme Havuzu")
    src_df = pd.DataFrame([
        {"Kaynak": "Boğaziçi & ODTÜ-Sabancı (UD_Turkish-BOUN + IMST)", "Tür": "Dilbilimci onaylı haber, roman, deneme", "Ham Miktar": "15.396 cümle", "Kullanım": "Eğitim / Doğrulama / Test havuzu"},
        {"Kaynak": "Tatoeba Resmi Türkçe Arşivi (tatoeba.org)", "Tür": "Günlük konuşma cümleleri", "Ham Miktar": "400.000 cümle", "Kullanım": "Eğitim / Doğrulama / Test havuzu"},
        {"Kaynak": "Türkçe Wikipedia (Alaeddin/wikipedia-turkish)", "Tür": "Ansiklopedik paragraflar", "Ham Miktar": "250.000 paragraf", "Kullanım": "Eğitim / Doğrulama / Test havuzu"},
        {"Kaynak": "Genel Türkçe Derlem (NumanKaanKaratas/turkish-sentences)", "Tür": "Temiz genel Türkçe cümleler", "Ham Miktar": "550.000 cümle", "Kullanım": "Eğitim / Doğrulama / Test havuzu"},
        {"Kaynak": "Dış Üniversite UD (FrameNet + Kenet + Atis — GitHub)", "Tür": "Eğitimde HİÇ kullanılmamış resmi kaynak", "Ham Miktar": "7.145 cümle", "Kullanım": f"Sıfır-sızıntı dış test ({eb.get('cross_domain_ud_count', 0):,} cümle)"},
    ])
    st.dataframe(src_df, hide_index=True, use_container_width=True)
    st.caption(
        f"Temiz havuz: {ds['pool_clean_sentences']:,} tekil cümle ({ds['pool_clean_words']:,} kelime) -> "
        f"Seçilen: {ds['total_clean']:,} cümle ({ds['train_count']:,} Eğitim / {ds['val_count']:,} Doğrulama / {ds['test_count']:,} Test) | "
        f"Kullanılmayan yedek: {ds['unused_clean_sentences']:,} cümle ({ds['unused_clean_words']:,} kelime)."
    )

    st.markdown("#### 4. Aşama Aşama Eğitim Akışı (Lokal NVIDIA RTX 4070 — PyTorch CUDA)")
    steps_info = [
        ("1. Veri Hijyeni (5 Kural)", "20–220 karakter (GPU padding kontrolü), en az 3 kelime, URL/şablon temizliği, <=%45 büyük harf başlık eleme, %15–%85 Türkçe harf oranı (ASCII zehirlenme engeli) ve tekilleştirme."),
        ("2. Otomatik Etiketleme", "Temiz Türkçe cümlenin noktaları 32 harflik birebir tabloyla (I/İ/ı/i güvenli) silinir. Yalnızca {c, g, i, o, s, u} harflerine 0/1 hedef, diğer harflere -1 maske atanır."),
        ("3. GPU Eğitimi (8 Epoch)", "NVIDIA RTX 4070 üzerinde batch_size=384, BCEWithLogitsLoss (maskeli), AdamW (lr=2.5e-3), CosineAnnealingLR, dropout=0.25, AMP karma hassasiyet ve en iyi Val Loss ağırlık kaydı."),
        ("4. Adil Kıyaslama", "5 model (Sözlük, ±10 Pencere, Prof. Deniz Yüret, 2,23M Eşit Tek Yönlü LSTM ve 2,24M Bi-LSTM) aynı 15.000 test, 6.798 dış UD, 100 kör sağ-bağlam ve 400 yanlış alarm testinde ölçülür."),
    ]
    for col, (st_title, st_body) in zip(st.columns(4), steps_info):
        col.markdown(f"<div class='step-card'><b>{st_title}</b><br><br>{st_body}</div>", unsafe_allow_html=True)

# ==================== SEKME 3: TEST SONUÇLARI ====================
with tab_eval:
    cd_bi = eb.get("cross_domain_ud", {}).get("bi_lstm", {})
    for col, (lbl, val) in zip(
        st.columns(4),
        [
            ("Bi-LSTM Aday Harf / F1", f"%{m_bi['candidate_char_acc']} / %{m_bi['candidate_char_f1']}"),
            ("Tam Hatasız Cümle", f"%{m_bi['sentence_exact_acc']}"),
            ("Doğal İkizler / Kör 100", f"%{m_bi['macro_twin_acc']} / {m_bi['right_context_duel_hits']}"),
            ("Dış Üniversite UD (6.798)", f"%{cd_bi.get('candidate_char_acc', 0)} (Cümle %{cd_bi.get('sentence_exact_acc', 0)})"),
        ],
    ):
        col.metric(lbl, val)

    order = [k for k in ["dictionary", "fixed_window", "yuret", "uni_lstm", "bi_lstm"] if k in metrics_data["models"]]
    rows = []
    for k in order:
        inf = metrics_data["models"][k]
        mm = inf["metrics"]
        cd = eb.get("cross_domain_ud", {}).get(k, {})
        zd = eb.get("zero_diacritic_control", {}).get(k, {})
        rows.append({
            "Model": inf["label"],
            "Parametre": f"{inf['history']['params']:,}" if inf["history"]["params"] else "Hazır Kural",
            "Aday Harf (%)": mm["candidate_char_acc"],
            "Kesinlik (%)": mm["candidate_char_precision"],
            "Duyarlılık (%)": mm["candidate_char_recall"],
            "F1 (%)": mm["candidate_char_f1"],
            "Tam Cümle (%)": mm["sentence_exact_acc"],
            "OOV (%)": mm["oov_word_acc"],
            "İkiz (%)": mm["macro_twin_acc"],
            "Kör 100": mm["right_context_duel_hits"],
            "Dış UD (%)": cd.get("candidate_char_acc", "-"),
            "Hız (ms)": mm["infer_ms_per_sentence"],
        })
    st.markdown("#### 5 Modelin Kapsamlı Karşılaştırma Tablosu (15.000 Ana Test + 6.798 Dış UD)")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    with st.expander("Metrikler ne anlama geliyor? (Kısa Sözlük)"):
        st.markdown(
            "- **Aday Harf Doğruluğu:** Sabit harfler hariç yalnızca `{c, g, i, o, s, u}` üzerindeki gerçek doğruluk.\n"
            "- **Kesinlik (Precision):** Modelin Türkçe harfe çevirdiklerinin yüzde kaçı gerçekten Türkçe harfti?\n"
            "- **Duyarlılık (Recall):** Gerçekten Türkçe olması gereken harflerin yüzde kaçını yakalayabildi?\n"
            "- **F1-Score:** Kesinlik ve Duyarlılığın harmonik ortalaması (dengeli tek skor).\n"
            "- **Tam Hatasız Cümle:** Tek bir harf bile yanlış yapmadan baştan sona kusursuz düzeltilen cümle yüzdesi.\n"
            "- **OOV:** Eğitim setinde hiç geçmemiş yeni/eklemeli test kelimelerindeki başarı.\n"
            "- **Yanlış Alarm (FPR):** Hiç Türkçe harf gerektirmeyen doğru cümlelere modelin gereksiz nokta uydurma oranı (düşük = iyi)."
        )

    c_left, c_right = st.columns([3, 2])
    with c_left:
        st.markdown("#### Doğrulama Kaybı (Validation Loss — 8 Epoch)")
        loss_df = pd.DataFrame({
            "Sabit Pencere (±10)": metrics_data["models"]["fixed_window"]["history"]["val_loss"],
            "Tek Yönlü LSTM (2,23M)": metrics_data["models"]["uni_lstm"]["history"]["val_loss"],
            "Bi-LSTM (2,24M)": metrics_data["models"]["bi_lstm"]["history"]["val_loss"],
        })
        loss_df.index = [f"Epoch {i+1}" for i in range(len(loss_df))]
        st.line_chart(loss_df, height=230)
    with c_right:
        st.markdown("#### Bi-LSTM Karmaşıklık Matrisi (384.820 Aday Harf)")
        cm = m_bi["confusion_matrix"]
        cm_df = pd.DataFrame([
            {"Gerçek \\ Tahmin": "Gerçek ASCII (0)", "Tahmin ASCII (0)": f"TN: {cm['tn']:,}", "Tahmin Türkçe (1)": f"FP: {cm['fp']:,}"},
            {"Gerçek \\ Tahmin": "Gerçek Türkçe (1)", "Tahmin ASCII (0)": f"FN: {cm['fn']:,}", "Tahmin Türkçe (1)": f"TP: {cm['tp']:,}"},
        ])
        st.dataframe(cm_df, hide_index=True, use_container_width=True)
        st.caption(f"Kesinlik: %{m_bi['candidate_char_precision']} | Duyarlılık: %{m_bi['candidate_char_recall']} | F1: %{m_bi['candidate_char_f1']}")

    st.markdown("#### Ek Güvenilirlik Testleri: Dış Üniversite UD (6.798) ve Filtre Eğilimi Kontrolü (400 Cümle)")
    ctrl_rows = []
    for k in order:
        cd = eb.get("cross_domain_ud", {}).get(k, {})
        zd = eb.get("zero_diacritic_control", {}).get(k, {})
        oi = eb.get("only_i_control", {}).get(k, {})
        ctrl_rows.append({
            "Model": metrics_data["models"][k]["label"],
            "Dış UD Harf (%)": cd.get("candidate_char_acc", "-"),
            "Dış UD Tam Cümle (%)": cd.get("sentence_exact_acc", "-"),
            "200 Sıfır-Nokta Yanlış Alarm FPR (%)": zd.get("false_positive_rate", "-"),
            "200 Sıfır-Nokta Tam Cümle (%)": zd.get("sentence_exact_acc", "-"),
            "200 Sadece-ı Harf (%)": oi.get("candidate_char_acc", "-"),
            "200 Sadece-ı Tam Cümle (%)": oi.get("sentence_exact_acc", "-"),
        })
    st.dataframe(pd.DataFrame(ctrl_rows), hide_index=True, use_container_width=True)

# ==================== SEKME 4: KARAR MANTIĞI VE HATALAR ====================
with tab_analysis:
    st.markdown("#### 1. Bi-LSTM Nasıl Karar Veriyor? (Öğrenilen Bağlam Örüntüleri)")
    st.markdown(
        "Bi-LSTM'in içinde elle yazılmış `if` kuralları **yoktur**. Model, 290.000 cümleden kelimeler arası istatistiksel bağlamı ve "
        "Türkçe ünlü uyumunu kendi ağırlık matrislerine öğrenir. Aşağıdaki örnekler modelimizin gerçek Kelime Etkisi (`Word Occlusion`) ölçümleridir:"
    )
    pattern_df = pd.DataFrame([
        {"Örnek Girdi": 'kendisini "heyecandan oldu" olarak tanımlıyordu', "Bi-LSTM Çıktısı": "öldü (o:%97,4 / u:%98,3)", "Baskın İpucu ve Etki": "heyecandan (%96,5 etki) — '-dan/-den + öldü' Türkçe sebep örüntüsü"},
        {"Örnek Girdi": "Trafik kazasinda iki kisi oldu, ailesi cok uzgun", "Bi-LSTM Çıktısı": "öldü", "Baskın İpucu ve Etki": "kisi + kazasinda — olay/canlı özne bağlamı (soldan sağa hafıza)"},
        {"Örnek Girdi": "Sinav sonuclari ise bugun belli oldu", "Bi-LSTM Çıktısı": "oldu", "Baskın İpucu ve Etki": "belli — yardımcı fiil kalıbı ('belli oldu')"},
        {"Örnek Girdi": "On sirada oturan uc ogrenci, on dakika icinde...", "Bi-LSTM Çıktısı": "Ön ... üç ... on", "Baskın İpucu ve Etki": "sırada (sağdan sola okuma -> Ön) vs. dakika (sağdan sola -> on)"},
        {"Örnek Girdi": "Sik giyinmeyi seven davetli, sik tekrarlanan...", "Bi-LSTM Çıktısı": "Şık ... sık", "Baskın İpucu ve Etki": "giyinmeyi (sağ bağlam -> Şık) vs. tekrarlanan (sağ bağlam -> sık)"},
    ])
    st.dataframe(pattern_df, hide_index=True, use_container_width=True)

    st.markdown("#### 2. 12 İkiz Kelime Ailesinde Bi-LSTM Dengeli Başarısı (Sözlük Her Birinde %50,0)")
    tw_scores = m_bi.get("twin_family_scores", {})
    if tw_scores:
        tw_df = pd.DataFrame([{"İkiz Aile": k, "Bi-LSTM Dengeli Doğruluk (%)": v} for k, v in sorted(tw_scores.items(), key=lambda x: x[1], reverse=True)])
        st.bar_chart(tw_df.set_index("İkiz Aile"), horizontal=True, height=300)

    st.markdown("#### 3. Model Nerede Yanılıyor? (Hata Analizi ve Gelecek Çalışmalar)")
    err_df = pd.DataFrame([
        {
            "Hata Türü": "1. Bağımsız Harf Eşiği (Melez Kelime)",
            "Gerçek Gözlenen Örnek": '"heyecandan oldum resmen" -> oldüm (o=%37,2 / u=%51,4) veya "tavuk durümcu"',
            "Neden Oluşuyor?": "Son katman her harfte birbirinden bağımsız >=%50 eşiği uygular; model kararsız kaldığında bir harf %51, diğeri %37 kalıp ünlü uyumsuz melez çıkarabilir.",
            "Gelecek Çalışma / Kapsam Notu": "Bi-LSTM tepesine CRF (Conditional Random Field) katmanı eklemek ortak geçiş olasılığıyla bunu önler; ders saf LSTM odaklı olduğu için kapsam dışı bırakılmıştır.",
        },
        {
            "Hata Türü": "2. Çok Cümleli Söylem / Gizli Özne",
            "Gerçek Gözlenen Örnek": '"Neden düşük not aldın? — Heyecandan oldu hocam. Üzgünüm." -> öldü',
            "Neden Oluşuyor?": "Tek cümlede 'heyecandan öldü' doğru çalışırken, 2 cümle önceki 'düşük not' gizli öznesini takip etmek çok-turlu diyalog ve dünya bilgisi gerektirir.",
            "Gelecek Çalışma / Kapsam Notu": "Model tekil cümlelerle (20–220 harf) eğitilmiştir; çok cümleli söylem muhakemesi büyük dil modellerinin (LLM) kapsamıdır.",
        },
        {
            "Hata Türü": "3. Nadir İkiz Frekans Baskınlığı",
            "Gerçek Gözlenen Örnek": '"İnce demir sac üzerinde..." -> saç | "Küs olduğu için..." -> Kuş',
            "Neden Oluşuyor?": "Doğal Türkçede 'saç' kelimesi metal anlamındaki 'sac'tan ~25 kat, 'kuş' ise yalın 'küs'ten ~35 kat sıktır; ipucu zayıfsa baskın anlam kazanır.",
            "Gelecek Çalışma / Kapsam Notu": "Nadir anlamlar için alan-özel veri artırımı (data augmentation) yapılabilir.",
        },
        {
            "Hata Türü": "4. Yazım Hatası (Typo) & Alan Sınırı",
            "Gerçek Gözlenen Örnek": '"kaplumaga" -> kaplumağa (eksik b eklenmez); argo/küfür kelimeleri',
            "Neden Oluşuyor?": "1-to-1 dizi etiketleyici harf eklemez/silmez; eğitim verisi akademik/temiz kaynaklardan (UD, Tatoeba, Wikipedia) oluştuğu için argo içermez.",
            "Gelecek Çalışma / Kapsam Notu": "İleride modelin önüne hafif bir yazım denetleyici (spell-checker) katmanı eklenebilir.",
        },
    ])
    st.dataframe(err_df, hide_index=True, use_container_width=True)
