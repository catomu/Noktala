"""
Noktala — Gerçek Türkçe Veri İndirme, Hijyen Filtreleme ve PyTorch DataLoader Modülü.
Kaynaklar: UD Türkçe Ağaçbankaları (BOUN + IMST), Tatoeba Türkçe ve Türkçe Wikipedia.
"""

import bz2
import json
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import requests
import torch
from torch.utils.data import DataLoader, Dataset

from src.text_utils import (
    CHAR2IDX,
    extract_word_spans,
    is_clean_turkish_sentence,
    normalize_text,
    prepare_sequence,
    tr_lower,
)

AMBIGUOUS_TWINS: dict[str, set[str]] = {
    "oldu": {"oldu", "öldü"}, "aci": {"acı", "açı"}, "gol": {"gol", "göl"},
    "koy": {"koy", "köy"}, "on": {"on", "ön"}, "uc": {"uç", "üç"},
    "kus": {"kuş", "küs"}, "dus": {"duş", "düş"}, "tas": {"taş", "tas"},
    "yas": {"yaş", "yas"}, "bas": {"baş", "bas"}, "kas": {"kaş", "kas"},
    "bol": {"bol", "böl"}, "don": {"don", "dön"}, "kor": {"kor", "kör"},
    "isin": {"işin", "ışın"}, "sik": {"sık", "şık"}, "sac": {"saç", "sac"},
}
ALL_TWIN_FORMS = {f for forms in AMBIGUOUS_TWINS.values() for f in forms}

UD_URLS = [
    "https://raw.githubusercontent.com/UniversalDependencies/UD_Turkish-BOUN/master/tr_boun-ud-train.conllu",
    "https://raw.githubusercontent.com/UniversalDependencies/UD_Turkish-BOUN/master/tr_boun-ud-dev.conllu",
    "https://raw.githubusercontent.com/UniversalDependencies/UD_Turkish-BOUN/master/tr_boun-ud-test.conllu",
    "https://raw.githubusercontent.com/UniversalDependencies/UD_Turkish-IMST/master/tr_imst-ud-train.conllu",
    "https://raw.githubusercontent.com/UniversalDependencies/UD_Turkish-IMST/master/tr_imst-ud-dev.conllu",
    "https://raw.githubusercontent.com/UniversalDependencies/UD_Turkish-IMST/master/tr_imst-ud-test.conllu",
]
TATOEBA_URL = "https://downloads.tatoeba.org/exports/per_language/tur/tur_sentences.tsv.bz2"
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TR_WORD_RE = re.compile(r"[a-zçğıöşü]+")


def _fetch_ud_sentences(raw_dir: Path) -> list[str]:
    cache = raw_dir / "ud_turkish.txt"
    if cache.exists():
        return cache.read_text(encoding="utf-8").splitlines()
    sents = []
    for url in UD_URLS:
        try:
            r = requests.get(url, timeout=30)
            if r.ok:
                sents.extend(ln[9:].strip() for ln in r.text.splitlines() if ln.startswith("# text = "))
        except requests.RequestException:
            continue
    if sents:
        cache.write_text("\n".join(sents), encoding="utf-8")
    return sents


def _fetch_tatoeba_sentences(raw_dir: Path, max_lines: int = 400_000) -> list[str]:
    cache = raw_dir / "tatoeba_tur.txt"
    if cache.exists():
        return cache.read_text(encoding="utf-8").splitlines()
    try:
        r = requests.get(TATOEBA_URL, timeout=120)
        if not r.ok:
            return []
        raw_txt = bz2.decompress(r.content).decode("utf-8", errors="ignore")
        sents = [p[2].strip() for ln in raw_txt.splitlines() if len(p := ln.split("\t")) >= 3 and 18 <= len(p[2]) <= 220][:max_lines]
        if sents:
            cache.write_text("\n".join(sents), encoding="utf-8")
        return sents
    except Exception:
        return []


def _fetch_hf_parquet_sentences(repo_id: str, raw_dir: Path, max_shards: int = 1, max_rows: int = 400_000) -> list[str]:
    local_pq = raw_dir / f"{repo_id.replace('/', '__')}.parquet"
    if not local_pq.exists():
        try:
            meta = requests.get(f"https://huggingface.co/api/datasets/{repo_id}/parquet", timeout=30)
            urls = [u for c in meta.json().values() if isinstance(c, dict) for s in c.values() if isinstance(s, list) for u in s]
            dfs = []
            for pq_url in urls[:max_shards]:
                r = requests.get(pq_url, timeout=120)
                if r.ok:
                    tmp = raw_dir / "_tmp.parquet"
                    tmp.write_bytes(r.content)
                    dfs.append(pd.read_parquet(tmp))
                    tmp.unlink(missing_ok=True)
            if not dfs:
                return []
            pd.concat(dfs, ignore_index=True).head(max_rows).to_parquet(local_pq, index=False)
        except Exception:
            return []

    df = pd.read_parquet(local_pq)
    sents = []
    for col in df.columns:
        vals = df[col].dropna().head(1).tolist()
        if vals and isinstance(vals[0], str):
            for text in df[col].dropna().astype(str).tolist():
                sents.extend(p for p in _SENT_SPLIT_RE.split(text) if 18 <= len(p) <= 225)
    return sents


def build_or_load_splits(data_dir: str | Path = "data", target_size: int = 320_000, seed: int = 42) -> dict:
    """Açık Türkçe kaynakları temizler, ikiz kelimeleri dengeler ve Train/Val/Test ayırır."""
    base = Path(data_dir)
    raw_dir = base / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    splits_path = base / "splits.json"
    if splits_path.exists():
        return json.loads(splits_path.read_text(encoding="utf-8"))

    ud_raw = _fetch_ud_sentences(raw_dir)
    pool = (
        _fetch_tatoeba_sentences(raw_dir)
        + _fetch_hf_parquet_sentences("Alaeddin/wikipedia-turkish", raw_dir, 1, 250_000)
        + _fetch_hf_parquet_sentences("NumanKaanKaratas/turkish-sentences", raw_dir, 2, 550_000)
    )
    rng = random.Random(seed)
    rng.shuffle(pool)

    seen_ascii, ud_clean, twin_sents, general_sents = set(), [], [], []
    twin_counter: Counter = Counter()
    total_clean_words = 0

    for s in ud_raw:
        norm = normalize_text(s)
        if is_clean_turkish_sentence(norm) and (asc := prepare_sequence(norm)[0]) not in seen_ascii:
            seen_ascii.add(asc)
            ud_clean.append(norm)
            total_clean_words += len(norm.split())
            for f in set(_TR_WORD_RE.findall(tr_lower(norm))) & ALL_TWIN_FORMS:
                twin_counter[f] += 1

    # İkiz kelimeleri dengeli topla ('oldu' doğal sıklıkta 6000'e kadar, diğerleri 2500'e kadar)
    for s in pool:
        norm = normalize_text(s)
        if not is_clean_turkish_sentence(norm) or (asc := prepare_sequence(norm)[0]) in seen_ascii:
            continue
        seen_ascii.add(asc)
        total_clean_words += len(norm.split())
        matched = set(_TR_WORD_RE.findall(tr_lower(norm))) & ALL_TWIN_FORMS
        if matched and any(twin_counter[f] < (6000 if f == "oldu" else 2500) for f in matched):
            for f in matched:
                twin_counter[f] += 1
            twin_sents.append(norm)
        else:
            general_sents.append(norm)

    pool_clean_count = len(ud_clean) + len(twin_sents) + len(general_sents)
    selected = (ud_clean + twin_sents + general_sents)[:target_size]
    unused_sents = (ud_clean + twin_sents + general_sents)[len(selected) :]
    selected_words = sum(len(s.split()) for s in selected)
    unused_words = sum(len(s.split()) for s in unused_sents)

    rng.shuffle(selected)
    n = len(selected)
    n_va = min(15_000, int(n * 0.09))
    n_te = min(15_000, int(n * 0.09))
    n_tr = n - n_va - n_te
    splits = {
        "train": selected[:n_tr],
        "val": selected[n_tr : n_tr + n_va],
        "test": selected[n_tr + n_va :],
        "stats": {
            "pool_clean_sentences": pool_clean_count,
            "pool_clean_words": total_clean_words,
            "total_clean": n,
            "selected_words": selected_words,
            "unused_clean_sentences": len(unused_sents),
            "unused_clean_words": unused_words,
            "ud_gold_clean": len(ud_clean),
            "twin_balanced_clean": len(twin_sents),
            "twin_form_counts": dict(twin_counter.most_common()),
        },
    }
    splits_path.write_text(json.dumps(splits, ensure_ascii=False, indent=2), encoding="utf-8")
    return splits


class DeasciifyDataset(Dataset):
    def __init__(self, sentences: list[str]):
        self.samples = [([CHAR2IDX.get(c, 1) for c in a], lbl) for a, lbl, _, _ in (prepare_sequence(s) for s in sentences)]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def collate_batch(batch):
    max_len = max(len(x) for x, _ in batch)
    x_pad = torch.zeros((len(batch), max_len), dtype=torch.long)
    y_pad = torch.full((len(batch), max_len), -1.0, dtype=torch.float32)
    for i, (ids, labels) in enumerate(batch):
        x_pad[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        y_pad[i, : len(ids)] = torch.tensor(labels, dtype=torch.float32)
    return x_pad, y_pad


def make_loader(sentences: list[str], batch_size: int = 256, shuffle: bool = False) -> DataLoader:
    return DataLoader(DeasciifyDataset(sentences), batch_size=batch_size, shuffle=shuffle, collate_fn=collate_batch)


def extract_ascii_vocab(sentences: list[str]) -> set[str]:
    return {w for s in sentences for _, _, w in extract_word_spans(prepare_sequence(s)[0])}
