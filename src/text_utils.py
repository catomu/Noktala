"""
Noktala — Türkçe Karakter İşleme, 1-to-1 Maskeleme ve Veri Hijyeni Yardımcıları.
Python'un standart .lower() fonksiyonu 'İ' harfini 2 karaktere böldüğü için
tüm dönüşümler boyutu birebir koruyan 32 harflik özel tablolarla yapılır.
"""

import re

TR_UPPER = "ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZQWX"
TR_LOWER = "abcçdefgğhıijklmnoöprsştuüvyzqwx"
_TO_LOWER = str.maketrans(TR_UPPER, TR_LOWER)
_TO_UPPER = str.maketrans(TR_LOWER, TR_UPPER)

# Şapkalı harfleri ve özel tırnakları standartlaştırma tablosu
_NORM_MAP = str.maketrans({
    "â": "a", "î": "i", "û": "u", "Â": "A", "Î": "İ", "Û": "U",
    "’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-",
})

# Yalnızca 6 aday harf ailesi: 0 = ASCII kalsın, 1 = Türkçe harfe dönüşsün
ASCII_TO_TR = {"c": "ç", "g": "ğ", "i": "ı", "o": "ö", "s": "ş", "u": "ü"}
TR_TO_ASCII = {v: k for k, v in ASCII_TO_TR.items()}
CANDIDATE_CHARS = set(ASCII_TO_TR.keys())
EXPLICIT_TR_CHARS = set("çğöşüÇĞÖŞÜıİ")

ALPHABET = " abcdefghijklmnopqrstuvwxyz0123456789.,!?;:'\"-()"
CHAR2IDX = {"<PAD>": 0, "<UNK>": 1, **{ch: i + 2 for i, ch in enumerate(ALPHABET)}}

_WORD_RE = re.compile(r"[a-z]+")
_NOISE_RE = re.compile(
    r"(https?://|www\.|ISBN|Kategori:|Kaynakça|\((?:İngilizce|Almanca|Fransızca|Latince))",
    re.IGNORECASE,
)
_ALLOWED_CLEAN_RE = re.compile(r"^[A-Za-zÇĞİÖŞÜçğıöşü0-9\s.,!?;:'\"\-()]+$")


def normalize_text(text: str) -> str:
    """Şapkalı harfleri, özel tırnakları ve fazla boşlukları temizler."""
    return re.sub(r"\s+", " ", text.translate(_NORM_MAP)).strip()


def tr_lower(text: str) -> str:
    """Türkçe I->ı ve İ->i kurallarına uyarak boyutu değiştirmeden küçültür."""
    return text.translate(_TO_LOWER)


def tr_upper_char(ch: str) -> str:
    """Tek bir küçük Türkçe harfi doğru büyük karşılığına (i->İ, ı->I) çevirir."""
    return ch.translate(_TO_UPPER)


def prepare_sequence(text: str):
    """Metni küçük ASCII girdiye, 0/1/-1 hedef etiketlerine ve büyük harf maskesine ayırır."""
    text = text.translate(_NORM_MAP)
    is_upper = [ch in TR_UPPER for ch in text]
    locked = {i: (0 if tr_lower(ch) == "i" else 1) for i, ch in enumerate(text) if ch in EXPLICIT_TR_CHARS}

    ascii_chars, labels = [], []
    for ch in tr_lower(text):
        if ch in TR_TO_ASCII:
            ascii_chars.append(TR_TO_ASCII[ch])
            labels.append(1)
        elif ch in CANDIDATE_CHARS:
            ascii_chars.append(ch)
            labels.append(0)
        else:
            ascii_chars.append(ch)
            labels.append(-1)
    return "".join(ascii_chars), labels, is_upper, locked


def reconstruct_text(ascii_lower: str, preds: list[int], is_upper: list[bool], locked: dict[int, int] | None = None) -> str:
    """Model kararlarını (0/1) ve büyük harf maskesini kullanarak Türkçe metni geri üretir."""
    out = []
    for idx, (ch, pred, up) in enumerate(zip(ascii_lower, preds, is_upper)):
        decision = locked[idx] if (locked and idx in locked) else pred
        final_ch = ASCII_TO_TR[ch] if (ch in CANDIDATE_CHARS and decision == 1) else ch
        out.append(tr_upper_char(final_ch) if up else final_ch)
    return "".join(out)


def extract_word_spans(ascii_lower: str) -> list[tuple[int, int, str]]:
    """ASCII küçük metindeki kelimelerin (başlangıç, bitiş, kelime) konumlarını döndürür."""
    return [(m.start(), m.end(), m.group(0)) for m in _WORD_RE.finditer(ascii_lower)]


def is_clean_turkish_sentence(text: str) -> bool:
    """Noktasız (ASCII) yazılmış kirli internet cümlelerini ve şablon gürültülerini eler."""
    text = normalize_text(text)
    if not (20 <= len(text) <= 220) or len(text.split()) < 3 or _NOISE_RE.search(text):
        return False
    if not _ALLOWED_CLEAN_RE.match(text):
        return False
    alpha = [c for c in text if c.isalpha()]
    if len(alpha) < 12 or sum(c.isupper() for c in alpha) / len(alpha) > 0.45:
        return False

    _, labels, _, _ = prepare_sequence(text)
    cand = [y for y in labels if y != -1]
    if len(cand) < 5:
        return False
    tr_count = sum(cand)
    explicit_non_i = sum(1 for ch in text if ch in "çğöşüÇĞÖŞÜ")
    return (0.15 <= tr_count / len(cand) <= 0.85) and tr_count >= 2 and explicit_non_i >= 1
