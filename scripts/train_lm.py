#!/usr/bin/env python3
"""
Train a compact CSR Interpolated Kneser-Ney / Absolute-Discounted Persian Trigram LM
from OpenSubtitles, TED2020, Leipzig News, Tatoeba, and FrequencyWords,
while holding out a strictly unseen 500-sentence evaluation set.
"""
import bz2
import gzip
import hashlib
import math
import os
import re
import struct
import tarfile
import time
from collections import Counter, defaultdict

CORP_DIR = "/data/user/0/com.agy.os/files/home/.gemini/antigravity-cli/brain/0cf8281c-9eb7-44da-8fb2-32c0fa27b9ae/scratch/corpora"
OUT_LM = "/data/user/0/com.agy.os/files/home/.gemini/antigravity-cli/scratch/naimer-fa/internal/data/lm_fa.bin.gz"
OUT_TEST = "/data/user/0/com.agy.os/files/home/.gemini/antigravity-cli/brain/0cf8281c-9eb7-44da-8fb2-32c0fa27b9ae/scratch/heldout_test.tsv"

MAX_VOCAB = 85000
MAX_BIGRAMS = 550000
MAX_TRIGRAMS = 450000

PERSIAN_CHARS = set("ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیآأإؤئءۀ\u200c")
TRANS = str.maketrans({
    "ي": "ی",
    "ى": "ی",
    "ې": "ی",
    "ك": "ک",
    "ة": "ه",
    "ھ": "ه",
    "ـ": "",
})
DIACRITICS_RE = re.compile("[\u064b-\u0655\u0670]")
WORD_RE = re.compile(r"[\u0600-\u06ff\u200c]+")

BOS = "<s>"
EOS = "</s>"


def norm_word(w: str) -> str:
    w = DIACRITICS_RE.sub("", w.translate(TRANS))
    w = re.sub(r"\u200c+", "\u200c", w).strip("\u200c")
    if not w:
        return ""
    if not all(c in PERSIAN_CHARS for c in w):
        return ""
    if len(w) == 1 and w not in ("و", "آ"):
        return ""
    if len(w) > 28:
        return ""
    return w


def tokenize_line(line: str):
    out = []
    for m in WORD_RE.finditer(line):
        w = norm_word(m.group(0))
        if w:
            out.append(w)
    return out


def iter_opensub():
    fp = os.path.join(CORP_DIR, "opensub_fa_part.txt.gz")
    try:
        with gzip.open(fp, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                yield line
    except EOFError:
        pass


def iter_ted():
    fp = os.path.join(CORP_DIR, "ted_fa.txt.gz")
    try:
        with gzip.open(fp, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                yield line
    except EOFError:
        pass


def iter_tatoeba():
    fp = os.path.join(CORP_DIR, "tatoeba_fa.tsv.bz2")
    with bz2.open(fp, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                yield parts[2]


def iter_leipzig():
    fp = os.path.join(CORP_DIR, "leipzig_news.tar.gz")
    with tarfile.open(fp, "r:gz") as tf:
        for m in tf.getmembers():
            if m.name.endswith("-sentences.txt"):
                f = tf.extractfile(m)
                if f is None:
                    continue
                for raw in f:
                    line = raw.decode("utf-8", errors="ignore")
                    _, _, txt = line.partition("\t")
                    if txt:
                        yield txt


def is_heldout(sent_str: str) -> bool:
    h = int.from_bytes(hashlib.blake2b(sent_str.encode("utf-8"), digest_size=4).digest(), "little")
    return (h % 1000) == 0


def quantize_lp(lp: float) -> int:
    v = int(round(lp * 100.0))
    if v > 0:
        v = 0
    if v < -32700:
        v = -32700
    return v


def write_uvarint(buf: bytearray, x: int):
    while x >= 0x80:
        buf.append((x & 0x7F) | 0x80)
        x >>= 7
    buf.append(x)


def main():
    t0 = time.time()
    uni = Counter()
    bi = Counter()
    tri = Counter()

    heldout = {"colloquial": [], "formal": []}
    heldout_seen = set()

    sources = [
        ("opensub", "colloquial", 1, iter_opensub),
        ("tatoeba", "colloquial", 3, iter_tatoeba),
        ("ted", "formal", 2, iter_ted),
        ("leipzig", "formal", 2, iter_leipzig),
    ]

    total_sents = 0
    total_tokens = 0

    for name, genre, weight, gen_fn in sources:
        sc = 0
        for raw_line in gen_fn():
            toks = tokenize_line(raw_line)
            if len(toks) < 2:
                continue
            sent_str = " ".join(toks)
            # Carve out strictly unseen held-out test sentences (4..11 words)
            if 4 <= len(toks) <= 11 and len(heldout[genre]) < 250 and is_heldout(sent_str):
                if sent_str not in heldout_seen:
                    heldout_seen.add(sent_str)
                    heldout[genre].append(sent_str)
                continue
            if sent_str in heldout_seen:
                continue

            sc += 1
            total_sents += 1
            total_tokens += len(toks)

            seq = [BOS] + toks + [EOS]
            for w in toks:
                uni[w] += weight
            uni[BOS] += weight
            uni[EOS] += weight

            for i in range(len(seq) - 1):
                bi[(seq[i], seq[i + 1])] += weight
            for i in range(len(seq) - 2):
                tri[(seq[i], seq[i + 1], seq[i + 2])] += weight

        print(f"[{time.time()-t0:5.1f}s] {name:10s}: {sc:7d} train sents | heldout[{genre}]={len(heldout[genre])}")

    # Save held-out test set
    with open(OUT_TEST, "w", encoding="utf-8") as f:
        for genre in ("colloquial", "formal"):
            for s in heldout[genre]:
                f.write(f"{genre}\t{s}\n")
    print(f"Saved held-out test set: {sum(len(v) for v in heldout.values())} sentences -> {OUT_TEST}")

    # Merge extended vocabulary from fa_full.txt with small floor weight so rare valid words exist
    fa_full_path = os.path.join(CORP_DIR, "fa_full.txt")
    if os.path.exists(fa_full_path):
        added_extra = 0
        with open(fa_full_path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.rstrip("\n").split()
                if len(parts) < 2 or not parts[-1].isdigit():
                    continue
                c = int(parts[-1])
                if c < 3:
                    continue
                w = norm_word(parts[0])
                if not w:
                    continue
                # Gentle weight so corpus n-gram balance stays intact while boosting coverage
                add_c = max(1, int(math.sqrt(c)))
                if w not in uni:
                    added_extra += 1
                uni[w] += add_c
        print(f"[{time.time()-t0:5.1f}s] Merged fa_full.txt (+{added_extra} new words)")

    # Build vocab: 0=BOS, 1=EOS, 2..MAX_VOCAB-1 by descending unigram count
    uni_words = [(w, c) for w, c in uni.items() if w not in (BOS, EOS)]
    uni_words.sort(key=lambda x: (-x[1], x[0]))
    uni_words = uni_words[: MAX_VOCAB - 2]

    vocab = [BOS, EOS] + [w for w, _ in uni_words]
    w2id = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    print(f"[{time.time()-t0:5.1f}s] Vocab size: {V} (total train sents={total_sents}, tokens={total_tokens})")

    # Compute unigram continuation/frequency probabilities
    total_uni = sum(c for _, c in uni_words) + uni[EOS] + 1.0
    uni_lp = [0.0] * V
    uni_lp[0] = -10.0  # BOS never predicted
    uni_lp[1] = math.log((uni[EOS] + 1.0) / total_uni)
    for w, c in uni_words:
        uni_lp[w2id[w]] = math.log((c + 0.5) / total_uni)

    # Filter & prune bigrams within vocab
    D2 = 0.75
    bi_by_w1 = defaultdict(list)
    bi_hist_total = defaultdict(float)
    bi_hist_types = defaultdict(int)
    bi_kept_raw = []

    for (w1, w2), c in bi.items():
        if c < 2:
            continue
        i1 = w2id.get(w1)
        i2 = w2id.get(w2)
        if i1 is None or i2 is None:
            continue
        bi_hist_total[i1] += c
        bi_hist_types[i1] += 1
        bi_kept_raw.append((c, i1, i2))

    # Keep top MAX_BIGRAMS by count (and always keep high-frequency history entries)
    bi_kept_raw.sort(reverse=True)
    if len(bi_kept_raw) > MAX_BIGRAMS:
        bi_kept_raw = bi_kept_raw[:MAX_BIGRAMS]

    # Sort kept bigrams by (i1, i2) for CSR layout
    bi_kept_raw.sort(key=lambda x: (x[1], x[2]))
    B = len(bi_kept_raw)

    # Compute interpolated absolute-discounting bigram log-probs & unigram backoff weights
    uni_bow = [0.0] * V
    for i1 in range(V):
        tot = bi_hist_total.get(i1, 0.0)
        nt = bi_hist_types.get(i1, 0)
        if tot > 0 and nt > 0:
            lam = max(1e-6, min(0.95, (D2 * nt) / tot))
            uni_bow[i1] = math.log(lam)
        else:
            uni_bow[i1] = -0.25

    bi_pair_to_idx = {}
    bi_w1 = [0] * B
    bi_w2 = [0] * B
    bi_lp = [0.0] * B
    for idx, (c, i1, i2) in enumerate(bi_kept_raw):
        bi_pair_to_idx[(i1, i2)] = idx
        bi_w1[idx] = i1
        bi_w2[idx] = i2
        tot = bi_hist_total[i1]
        lam = math.exp(uni_bow[i1])
        p = max(0.0, c - D2) / tot + lam * math.exp(uni_lp[i2])
        bi_lp[idx] = math.log(max(p, 1e-12))

    print(f"[{time.time()-t0:5.1f}s] Kept bigrams: {B}")

    # Filter & prune trigrams whose (w1, w2) exists in kept bigrams
    D3 = 0.75
    tri_hist_total = defaultdict(float)
    tri_hist_types = defaultdict(int)
    tri_kept_raw = []

    for (w1, w2, w3), c in tri.items():
        if c < 2:
            continue
        i1 = w2id.get(w1)
        i2 = w2id.get(w2)
        i3 = w2id.get(w3)
        if i1 is None or i2 is None or i3 is None:
            continue
        bidx = bi_pair_to_idx.get((i1, i2))
        if bidx is None:
            continue
        tri_hist_total[bidx] += c
        tri_hist_types[bidx] += 1
        tri_kept_raw.append((c, bidx, i2, i3))

    tri_kept_raw.sort(reverse=True)
    if len(tri_kept_raw) > MAX_TRIGRAMS:
        tri_kept_raw = tri_kept_raw[:MAX_TRIGRAMS]

    # Sort kept trigrams by (bidx, i3) for CSR layout
    tri_kept_raw.sort(key=lambda x: (x[1], x[3]))
    T = len(tri_kept_raw)

    bi_bow = [0.0] * B
    for bidx in range(B):
        tot = tri_hist_total.get(bidx, 0.0)
        nt = tri_hist_types.get(bidx, 0)
        if tot > 0 and nt > 0:
            lam = max(1e-6, min(0.95, (D3 * nt) / tot))
            bi_bow[bidx] = math.log(lam)
        else:
            bi_bow[bidx] = 0.0  # no trigrams for this history -> pure bigram fallback without extra penalty

    tri_bidx = [0] * T
    tri_w3 = [0] * T
    tri_lp = [0.0] * T
    for idx, (c, bidx, i2, i3) in enumerate(tri_kept_raw):
        tri_bidx[idx] = bidx
        tri_w3[idx] = i3
        tot = tri_hist_total[bidx]
        lam = math.exp(bi_bow[bidx])
        # Backoff prob P(i3 | i2)
        bo_idx = bi_pair_to_idx.get((i2, i3))
        p_bo = math.exp(bi_lp[bo_idx]) if bo_idx is not None else math.exp(uni_bow[i2] + uni_lp[i3])
        p = max(0.0, c - D3) / tot + lam * p_bo
        tri_lp[idx] = math.log(max(p, 1e-12))

    print(f"[{time.time()-t0:5.1f}s] Kept trigrams: {T}")

    # Build CSR row counts for bigrams (per w1) and trigrams (per bidx)
    bi_counts = [0] * V
    for i1 in bi_w1:
        bi_counts[i1] += 1
    tri_counts = [0] * B
    for bidx in tri_bidx:
        tri_counts[bidx] += 1

    # Serialize binary format (NMLM v1)
    # Header: "NMLM" (4B) + version uint32 (1) + V uint32 + B uint32 + T uint32
    # Vocab: for i=0..V-1: len uint8 + utf8 + uni_lp int16 + uni_bow int16
    # Bigrams CSR:
    #   for i1=0..V-1: uvarint(row_len)
    #     for each entry in row: uvarint(delta_w2), int16(bi_lp), int16(bi_bow)
    # Trigrams CSR:
    #   for bidx=0..B-1: uvarint(row_len)
    #     for each entry in row: uvarint(delta_w3), int16(tri_lp)
    out = bytearray()
    out += b"NMLM"
    out += struct.pack("<IIII", 1, V, B, T)

    for i in range(V):
        wb = vocab[i].encode("utf-8")
        out.append(len(wb))
        out += wb
        out += struct.pack("<hh", quantize_lp(uni_lp[i]), quantize_lp(uni_bow[i]))

    pos = 0
    for i1 in range(V):
        rc = bi_counts[i1]
        write_uvarint(out, rc)
        prev = 0
        for _ in range(rc):
            w2 = bi_w2[pos]
            write_uvarint(out, w2 - prev)
            prev = w2
            out += struct.pack("<hh", quantize_lp(bi_lp[pos]), quantize_lp(bi_bow[pos]))
            pos += 1

    pos = 0
    for bidx in range(B):
        rc = tri_counts[bidx]
        write_uvarint(out, rc)
        prev = 0
        for _ in range(rc):
            w3 = tri_w3[pos]
            write_uvarint(out, w3 - prev)
            prev = w3
            out += struct.pack("<h", quantize_lp(tri_lp[pos]))
            pos += 1

    os.makedirs(os.path.dirname(OUT_LM), exist_ok=True)
    with gzip.open(OUT_LM, "wb", compresslevel=9) as f:
        f.write(out)

    print(f"[{time.time()-t0:5.1f}s] Wrote {OUT_LM}: raw={len(out)/1e6:.2f} MB, gz={os.path.getsize(OUT_LM)/1e6:.2f} MB")


if __name__ == "__main__":
    main()
