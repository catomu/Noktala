"""
Noktala — Model Ailesi ve Kelime Etkisi (Word Occlusion) Açıklanabilirlik Modülü.
  1. DictionaryDeasciifier : Eğitim setinden en sık kelime eşlemesi (Sözlük)
  2. FixedWindowModel      : Hafızasız sabit yerel pencere (±5 harf, Conv1d)
  3. CharLSTMModel (Uni)   : Tek Yönlü LSTM (yalnızca soldan sağa hafıza)
  4. CharLSTMModel (Bi)    : Çift Yönlü Bi-LSTM (hem sol hem sağ cümle hafızası)
"""

from collections import Counter, defaultdict
import torch
import torch.nn as nn

from src.text_utils import (
    CANDIDATE_CHARS,
    CHAR2IDX,
    TR_TO_ASCII,
    extract_word_spans,
    prepare_sequence,
    reconstruct_text,
    tr_lower,
)


class DictionaryDeasciifier:
    """Eğitim verisindeki her ASCII kelimenin en sık geçen Türkçe halini ezberler."""

    def __init__(self):
        self.word_map: dict[str, str] = {}

    def fit(self, clean_sentences: list[str]) -> "DictionaryDeasciifier":
        counts: dict[str, Counter] = defaultdict(Counter)
        for sent in clean_sentences:
            low_tr = tr_lower(sent)
            ascii_low, _, _, _ = prepare_sequence(sent)
            for s, e, ascii_w in extract_word_spans(ascii_low):
                if e - s == len(ascii_w):
                    counts[ascii_w][low_tr[s:e]] += 1
        self.word_map = {w: cnt.most_common(1)[0][0] for w, cnt in counts.items()}
        return self

    def predict_probs(self, ascii_lower: str) -> list[float]:
        probs = [0.0] * len(ascii_lower)
        for s, e, ascii_w in extract_word_spans(ascii_lower):
            for idx, ch in enumerate(self.word_map.get(ascii_w, ascii_w)):
                if ch in TR_TO_ASCII:
                    probs[s + idx] = 1.0
        return probs

    def predict_text(self, text: str, preserve_existing: bool = True):
        ascii_low, _, is_upper, locked = prepare_sequence(text)
        probs = self.predict_probs(ascii_low)
        preds = [1 if p >= 0.5 else 0 for p in probs]
        return reconstruct_text(ascii_low, preds, is_upper, locked if preserve_existing else None), probs


UNI_HIDDEN_DIM = 420  # 2 katmanlı Tek Yönlü LSTM (~2,23M parametre = Bi-LSTM ile eşit kapasite)


class YuretDeasciifier:
    """Prof. Dr. Deniz Yüret'in karar listesi tabanlı hazır Türkçe düzelticisi (dış referans)."""

    def __init__(self):
        from turkish.deasciifier import Deasciifier
        self._cls = Deasciifier

    def predict_probs(self, ascii_lower: str) -> list[float]:
        converted = tr_lower(self._cls(ascii_lower).convert_to_turkish())
        if len(converted) != len(ascii_lower):
            return [0.0] * len(ascii_lower)
        return [1.0 if ch in TR_TO_ASCII else 0.0 for ch in converted]

    def predict_text(self, text: str, preserve_existing: bool = True):
        ascii_low, _, is_upper, locked = prepare_sequence(text)
        probs = self.predict_probs(ascii_low)
        preds = [1 if p >= 0.5 else 0 for p in probs]
        return reconstruct_text(ascii_low, preds, is_upper, locked if preserve_existing else None), probs


class FixedWindowModel(nn.Module):
    """Hafızasız Sabit Yerel Pencere Modeli: Yalnızca ±10 komşu harfe bakar."""

    def __init__(self, vocab_size: int = len(CHAR2IDX), embed_dim: int = 48, hidden_dim: int = 128, radius: int = 10):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Sequential(
            nn.Conv1d(embed_dim, hidden_dim, kernel_size=2 * radius + 1, padding=radius),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1),
            nn.GELU(),
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(self.embedding(x).transpose(1, 2)).transpose(1, 2)).squeeze(-1)


class CharLSTMModel(nn.Module):
    """Karakter Seviyesi Tek Yönlü LSTM (bidirectional=False) ve Bi-LSTM (bidirectional=True)."""

    def __init__(
        self,
        vocab_size: int = len(CHAR2IDX),
        embed_dim: int = 64,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.25,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(out_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(self.embedding(x))
        return self.head(out).squeeze(-1)


def _encode_chars(ascii_lower: str) -> list[int]:
    """Satır sonu/sekme karakterlerini <UNK> yerine boşluk (space) olarak kodlar."""
    space_id = CHAR2IDX[" "]
    return [space_id if ch in "\n\r\t" else CHAR2IDX.get(ch, 1) for ch in ascii_lower]


def apply_word_locks(original: str, corrected: str, locked_words: set[str]) -> str:
    """Model tüm cümleyi okuduktan sonra kullanıcının seçtiği istisna kelimeleri orijinal halinde korur."""
    if not locked_words or len(original) != len(corrected):
        return corrected
    ascii_low, _, _, _ = prepare_sequence(original)
    out = list(corrected)
    for s, e, _ in extract_word_spans(ascii_low):
        if original[s:e] in locked_words:
            out[s:e] = list(original[s:e])
    return "".join(out)


@torch.no_grad()
def predict_with_model(model: nn.Module, text: str, device: torch.device, preserve_existing: bool = True):
    """Sinir ağı modeliyle metni düzeltir ve aday harf olasılıklarını döndürür."""
    model.eval()
    ascii_low, _, is_upper, locked = prepare_sequence(text)
    if not ascii_low:
        return text, []
    x = torch.tensor([_encode_chars(ascii_low)], dtype=torch.long, device=device)
    probs = torch.sigmoid(model(x))[0].cpu().tolist()
    clean_probs = [p if ch in CANDIDATE_CHARS else 0.0 for ch, p in zip(ascii_low, probs)]
    preds = [1 if p >= 0.5 else 0 for p in clean_probs]
    return reconstruct_text(ascii_low, preds, is_upper, locked if preserve_existing else None), clean_probs


@torch.no_grad()
def explain_word_occlusion(model: nn.Module, text: str, target_word_idx: int, device: torch.device) -> list[dict]:
    """Diğer kelimeleri tek tek <UNK> ile gizleyerek hedef kelime kararına etkilerini ölçer."""
    model.eval()
    ascii_low, _, _, _ = prepare_sequence(text)
    spans = extract_word_spans(ascii_low)
    if not spans or not (0 <= target_word_idx < len(spans)):
        return []
    t_s, t_e, _ = spans[target_word_idx]
    cand_idx = [i for i in range(t_s, t_e) if ascii_low[i] in CANDIDATE_CHARS]
    if not cand_idx:
        return []

    base_ids = _encode_chars(ascii_low)
    base_probs = torch.sigmoid(model(torch.tensor([base_ids], dtype=torch.long, device=device)))[0].cpu().tolist()
    chosen = [1 if base_probs[i] >= 0.5 else 0 for i in cand_idx]

    def _conf(p_vec: list[float]) -> float:
        return sum(p_vec[i] if c == 1 else (1.0 - p_vec[i]) for i, c in zip(cand_idx, chosen)) / len(cand_idx)

    base_c = _conf(base_probs)
    impacts = []
    for idx, (s, e, word) in enumerate(spans):
        if idx == target_word_idx:
            continue
        m_ids = base_ids[:s] + [1] * (e - s) + base_ids[e:]
        m_probs = torch.sigmoid(model(torch.tensor([m_ids], dtype=torch.long, device=device)))[0].cpu().tolist()
        impacts.append({"word_idx": idx, "word": word, "impact": round(max(0.0, base_c - _conf(m_probs)), 4)})
    return sorted(impacts, key=lambda d: d["impact"], reverse=True)
