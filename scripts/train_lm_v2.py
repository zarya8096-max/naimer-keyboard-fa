#!/usr/bin/env python3
"""
Train NMLM v2:
  - 110k Persian vocab with per-word colloquial/formal style score (int8)
  - Modified Kneser-Ney (D1, D2, D3+) Forward Bigram (900k) & Trigram (900k)
  - Backward Bigram P(w_t | w_{t+1}) (450k) for Persian verb-final / Ezafe context
  - Skip-Bigram P(w_t | w_{t-2}, *) (350k) for long-range context
Strictly excludes heldout_test.tsv AND saves a separate val_set.tsv for weight tuning!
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
HELDOUT_PATH = "/data/user/0/com.agy.os/files/home/.gemini/antigravity-cli/brain/0cf8281c-9eb7-44da-8fb2-32c0fa27b9ae/scratch/heldout_test.tsv"
VAL_PATH = "/data/user/0/com.agy.os/files/home/.gemini/antigravity-cli/brain/0cf8281c-9eb7-44da-8fb2-32c0fa27b9ae/scratch/val_set.tsv"
OUT_LM = "/data/user/0/com.agy.os/files/home/.gemini/antigravity-cli/scratch/naimer-fa/internal/data/lm_fa.bin.gz"

MAX_VOCAB = 110000
MAX_BIGRAMS = 850000
MAX_TRIGRAMS = 850000
MAX_BWD = 450000
MAX_SKIP = 350000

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
    if len(w) > 26:
        return ""
    return w


def tokenize_line(line: str):
    out = []
    for m in WORD_RE.finditer(line):
        w = norm_word(m.group(0))
        if w:
            out.append(w)
    return out


def iter_gz(fp: str):
    try:
        with gzip.open(fp, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                yield line
    except (EOFError, OSError):
        pass


def iter_tatoeba():
    fp = os.path.join(CORP_DIR, "tatoeba_fa.tsv.bz2")
    with bz2.open(fp, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                yield parts[2]


def iter_leipzig(fp: str):
    if not os.path.exists(fp) or os.path.getsize(fp) < 100000:
        return
    try:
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
    except (EOFError, tarfile.TarError, OSError):
        pass


def is_val(sent_str: str) -> bool:
    h = int.from_bytes(hashlib.blake2b(sent_str.encode("utf-8"), digest_size=4).digest(), "little")
    return (h % 1000) == 1  # disjoint from heldout (which used == 0)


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


def estimate_mkn_discounts(counter: Counter):
    n1 = n2 = n3 = n4 = 0
    for c in counter.values():
        if c == 1:
            n1 += 1
        elif c == 2:
            n2 += 1
        elif c == 3:
            n3 += 1
        elif c == 4:
            n4 += 1
    if n1 == 0 or n2 == 0 or n3 == 0:
        return (0.65, 0.85, 0.95)
    Y = n1 / (n1 + 2.0 * n2)
    d1 = max(0.2, min(0.95, 1.0 - 2.0 * Y * (n2 / n1)))
    d2 = max(0.3, min(1.5, 2.0 - 3.0 * Y * (n3 / n2)))
    d3 = max(0.4, min(2.0, 3.0 - 4.0 * Y * (n4 / max(1, n3))))
    return (d1, d2, d3)


def discount_for(c, D):
    if c <= 0:
        return 0.0
    if c == 1:
        return D[0]
    if c == 2:
        return D[1]
    return D[2]


def write_csr_pair(out: bytearray, V: int, rows_by_src, with_bow: bool):
    for i in range(V):
        row = rows_by_src[i]
        write_uvarint(out, len(row))
        prev = 0
        for item in row:
            dst = item[0]
            write_uvarint(out, dst - prev)
            prev = dst
            if with_bow:
                out += struct.pack("<hh", quantize_lp(item[1]), quantize_lp(item[2]))
            else:
                out += struct.pack("<h", quantize_lp(item[1]))


def main():
    t0 = time.time()

    # Load strictly excluded held-out test set from v0.2.0 for fair apples-to-apples comparison
    heldout_set = set()
    if os.path.exists(HELDOUT_PATH):
        with open(HELDOUT_PATH, encoding="utf-8") as f:
            for line in f:
                _, _, s = line.rstrip("\n").partition("\t")
                if s:
                    heldout_set.add(s)
    print(f"Loaded {len(heldout_set)} strictly excluded held-out test sentences")

    # Choose largest available OpenSubtitles and Leipzig files
    opensub_38 = os.path.join(CORP_DIR, "opensub_fa_38m.txt.gz")
    opensub_7 = os.path.join(CORP_DIR, "opensub_fa_part.txt.gz")
    opensub_fp = opensub_38 if os.path.exists(opensub_38) and os.path.getsize(opensub_38) > os.path.getsize(opensub_7) else opensub_7

    leip_100 = os.path.join(CORP_DIR, "leipzig_news.tar.gz")
    leip_300 = os.path.join(CORP_DIR, "leipzig_news_300k.tar.gz")
    leip_fp = leip_300 if os.path.exists(leip_300) and os.path.getsize(leip_300) > 85_000_000 else leip_100

    print(f"Using OpenSub: {os.path.basename(opensub_fp)} ({os.path.getsize(opensub_fp)/1e6:.1f} MB)")
    print(f"Using Leipzig: {os.path.basename(leip_fp)} ({os.path.getsize(leip_fp)/1e6:.1f} MB)")

    uni = Counter()
    uni_col = Counter()
    uni_frm = Counter()
    bi = Counter()
    tri = Counter()
    bwd = Counter()
    skip = Counter()

    val_sents = {"colloquial": [], "formal": []}
    val_seen = set()

    sources = [
        ("opensub", "colloquial", 1, lambda: iter_gz(opensub_fp)),
        ("tatoeba", "colloquial", 3, iter_tatoeba),
        ("ted", "formal", 2, lambda: iter_gz(os.path.join(CORP_DIR, "ted_fa.txt.gz"))),
        ("leipzig", "formal", 1, lambda: iter_leipzig(leip_fp)),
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
            if sent_str in heldout_set:
                continue
            if 4 <= len(toks) <= 11 and len(val_sents[genre]) < 200 and is_val(sent_str):
                if sent_str not in val_seen:
                    val_seen.add(sent_str)
                    val_sents[genre].append(sent_str)
                continue
            if sent_str in val_seen:
                continue

            sc += 1
            total_sents += 1
            total_tokens += len(toks)

            seq = [BOS] + toks + [EOS]
            L = len(seq)
            for w in toks:
                uni[w] += weight
                if genre == "colloquial":
                    uni_col[w] += weight
                else:
                    uni_frm[w] += weight
            uni[BOS] += weight
            uni[EOS] += weight

            for i in range(L - 1):
                a, b = seq[i], seq[i + 1]
                bi[(a, b)] += weight
                bwd[(b, a)] += weight
            for i in range(L - 2):
                a, b, c = seq[i], seq[i + 1], seq[i + 2]
                tri[(a, b, c)] += weight
                skip[(a, c)] += weight

        print(f"[{time.time()-t0:5.1f}s] {name:10s}: {sc:7d} train sents | val[{genre}]={len(val_sents[genre])}")

    with open(VAL_PATH, "w", encoding="utf-8") as f:
        for genre in ("colloquial", "formal"):
            for s in val_sents[genre]:
                f.write(f"{genre}\t{s}\n")
    print(f"Saved val set: {sum(len(v) for v in val_sents.values())} sentences -> {VAL_PATH}")

    # Merge extended vocabulary from fa_full.txt for rare valid word coverage
    fa_full_path = os.path.join(CORP_DIR, "fa_full.txt")
    if os.path.exists(fa_full_path):
        added = 0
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
                add_c = max(1, int(math.sqrt(c)))
                if w not in uni:
                    added += 1
                uni[w] += add_c
                uni_col[w] += add_c
        print(f"[{time.time()-t0:5.1f}s] Merged fa_full.txt (+{added} new words)")

    # Build vocab: 0=BOS, 1=EOS
    uni_words = [(w, c) for w, c in uni.items() if w not in (BOS, EOS)]
    uni_words.sort(key=lambda x: (-x[1], x[0]))
    uni_words = uni_words[: MAX_VOCAB - 2]
    vocab = [BOS, EOS] + [w for w, _ in uni_words]
    w2id = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    print(f"[{time.time()-t0:5.1f}s] Vocab={V} | sents={total_sents} | tokens={total_tokens}")

    # Compute colloquial vs formal style score per word: int8 in [-127, +127]
    # Negative = colloquial (می‌شه, خونه, واسه, رو, داره), Positive = formal (می‌شود, خانه, برای, را, دارد)
    tot_col = sum(uni_col.values()) + 1.0
    tot_frm = sum(uni_frm.values()) + 1.0
    style = [0] * V
    for i in range(2, V):
        w = vocab[i]
        cc = uni_col.get(w, 0)
        cf = uni_frm.get(w, 0)
        if cc + cf < 8:
            continue
        p_col = (cc + 2.0) / (tot_col + 2.0)
        p_frm = (cf + 2.0) / (tot_frm + 2.0)
        # log-odds scaled smoothly
        lo = math.log(p_frm / p_col)
        s = int(round(max(-127.0, min(127.0, lo * 28.0))))
        style[i] = s

    # Estimate true Modified Kneser-Ney discounts from raw counts
    D2 = estimate_mkn_discounts(bi)
    D3 = estimate_mkn_discounts(tri)
    Dbwd = estimate_mkn_discounts(bwd)
    Dskip = estimate_mkn_discounts(skip)
    print(f"[{time.time()-t0:5.1f}s] MKN discounts: D2={tuple(round(x,3) for x in D2)} D3={tuple(round(x,3) for x in D3)}")

    # Unigram probabilities (interpolated frequency + KN continuation)
    total_uni = sum(c for _, c in uni_words) + uni[EOS] + 1.0
    uni_lp = [0.0] * V
    uni_lp[0] = -12.0
    uni_lp[1] = math.log((uni[EOS] + 1.0) / total_uni)
    for w, c in uni_words:
        uni_lp[w2id[w]] = math.log((c + 0.5) / total_uni)

    # ---------- 1) Forward Bigrams (MKN) ----------
    bi_hist_tot = defaultdict(float)
    bi_n1 = defaultdict(int)
    bi_n2 = defaultdict(int)
    bi_n3 = defaultdict(int)
    bi_raw = []
    for (w1, w2), c in bi.items():
        if c < 2:
            continue
        i1 = w2id.get(w1)
        i2 = w2id.get(w2)
        if i1 is None or i2 is None:
            continue
        bi_hist_tot[i1] += c
        if c == 1:
            bi_n1[i1] += 1
        elif c == 2:
            bi_n2[i1] += 1
        else:
            bi_n3[i1] += 1
        bi_raw.append((c, i1, i2))

    # Free memory aggressively
    del bi
    bi_raw.sort(reverse=True)
    if len(bi_raw) > MAX_BIGRAMS:
        bi_raw = bi_raw[:MAX_BIGRAMS]
    bi_raw.sort(key=lambda x: (x[1], x[2]))
    B = len(bi_raw)

    uni_bow = [0.0] * V
    for i1 in range(V):
        tot = bi_hist_tot.get(i1, 0.0)
        if tot > 0:
            gamma = (D2[0] * bi_n1[i1] + D2[1] * bi_n2[i1] + D2[2] * bi_n3[i1]) / tot
            uni_bow[i1] = math.log(max(1e-6, min(0.95, gamma)))
        else:
            uni_bow[i1] = -0.25

    bi_pair_to_idx = {}
    bi_rows = [[] for _ in range(V)]
    bi_lp = [0.0] * B
    bi_i2 = [0] * B
    for idx, (c, i1, i2) in enumerate(bi_raw):
        bi_pair_to_idx[(i1, i2)] = idx
        bi_i2[idx] = i2
        tot = bi_hist_tot[i1]
        d = discount_for(c, D2)
        lam = math.exp(uni_bow[i1])
        p = max(0.0, c - d) / tot + lam * math.exp(uni_lp[i2])
        lp = math.log(max(p, 1e-12))
        bi_lp[idx] = lp
        bi_rows[i1].append((i2, lp, 0.0))  # bow filled after trigrams

    del bi_raw
    print(f"[{time.time()-t0:5.1f}s] Forward bigrams: {B}")

    # ---------- 2) Forward Trigrams (MKN) ----------
    tri_hist_tot = defaultdict(float)
    tri_n1 = defaultdict(int)
    tri_n2 = defaultdict(int)
    tri_n3 = defaultdict(int)
    tri_raw = []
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
        tri_hist_tot[bidx] += c
        if c == 1:
            tri_n1[bidx] += 1
        elif c == 2:
            tri_n2[bidx] += 1
        else:
            tri_n3[bidx] += 1
        tri_raw.append((c, bidx, i2, i3))

    del tri
    tri_raw.sort(reverse=True)
    if len(tri_raw) > MAX_TRIGRAMS:
        tri_raw = tri_raw[:MAX_TRIGRAMS]
    tri_raw.sort(key=lambda x: (x[1], x[3]))
    T = len(tri_raw)

    bi_bow = [0.0] * B
    for bidx in range(B):
        tot = tri_hist_tot.get(bidx, 0.0)
        if tot > 0:
            gamma = (D3[0] * tri_n1[bidx] + D3[1] * tri_n2[bidx] + D3[2] * tri_n3[bidx]) / tot
            bi_bow[bidx] = math.log(max(1e-6, min(0.95, gamma)))

    # Write bi_bow back into bi_rows
    pos = 0
    for i1 in range(V):
        r = bi_rows[i1]
        for j in range(len(r)):
            i2, lp, _ = r[j]
            r[j] = (i2, lp, bi_bow[pos])
            pos += 1

    tri_rows = [[] for _ in range(B)]
    for c, bidx, i2, i3 in tri_raw:
        tot = tri_hist_tot[bidx]
        d = discount_for(c, D3)
        lam = math.exp(bi_bow[bidx])
        bo_idx = bi_pair_to_idx.get((i2, i3))
        p_bo = math.exp(bi_lp[bo_idx]) if bo_idx is not None else math.exp(uni_bow[i2] + uni_lp[i3])
        p = max(0.0, c - d) / tot + lam * p_bo
        tri_rows[bidx].append((i3, math.log(max(p, 1e-12))))

    del tri_raw, bi_pair_to_idx, bi_lp, bi_i2, bi_bow
    print(f"[{time.time()-t0:5.1f}s] Forward trigrams: {T}")

    # ---------- 3) Backward Bigrams P(w_t | w_{t+1}) ----------
    bwd_hist_tot = defaultdict(float)
    bwd_n1 = defaultdict(int)
    bwd_n2 = defaultdict(int)
    bwd_n3 = defaultdict(int)
    bwd_raw = []
    for (wnxt, wcur), c in bwd.items():
        if c < 2:
            continue
        inxt = w2id.get(wnxt)
        icur = w2id.get(wcur)
        if inxt is None or icur is None:
            continue
        bwd_hist_tot[inxt] += c
        if c == 1:
            bwd_n1[inxt] += 1
        elif c == 2:
            bwd_n2[inxt] += 1
        else:
            bwd_n3[inxt] += 1
        bwd_raw.append((c, inxt, icur))
    del bwd
    bwd_raw.sort(reverse=True)
    if len(bwd_raw) > MAX_BWD:
        bwd_raw = bwd_raw[:MAX_BWD]
    bwd_raw.sort(key=lambda x: (x[1], x[2]))
    BW = len(bwd_raw)
    bwd_bow = [0.0] * V
    for inxt in range(V):
        tot = bwd_hist_tot.get(inxt, 0.0)
        if tot > 0:
            gamma = (Dbwd[0] * bwd_n1[inxt] + Dbwd[1] * bwd_n2[inxt] + Dbwd[2] * bwd_n3[inxt]) / tot
            bwd_bow[inxt] = math.log(max(1e-6, min(0.95, gamma)))
        else:
            bwd_bow[inxt] = -0.25
    bwd_rows = [[] for _ in range(V)]
    for c, inxt, icur in bwd_raw:
        tot = bwd_hist_tot[inxt]
        d = discount_for(c, Dbwd)
        lam = math.exp(bwd_bow[inxt])
        p = max(0.0, c - d) / tot + lam * math.exp(uni_lp[icur])
        bwd_rows[inxt].append((icur, math.log(max(p, 1e-12))))
    del bwd_raw
    print(f"[{time.time()-t0:5.1f}s] Backward bigrams: {BW}")

    # ---------- 4) Skip-Bigrams P(w_t | w_{t-2}, *) ----------
    skip_hist_tot = defaultdict(float)
    skip_n1 = defaultdict(int)
    skip_n2 = defaultdict(int)
    skip_n3 = defaultdict(int)
    skip_raw = []
    for (w1, w3), c in skip.items():
        if c < 3:
            continue
        i1 = w2id.get(w1)
        i3 = w2id.get(w3)
        if i1 is None or i3 is None:
            continue
        skip_hist_tot[i1] += c
        if c == 1:
            skip_n1[i1] += 1
        elif c == 2:
            skip_n2[i1] += 1
        else:
            skip_n3[i1] += 1
        skip_raw.append((c, i1, i3))
    del skip
    skip_raw.sort(reverse=True)
    if len(skip_raw) > MAX_SKIP:
        skip_raw = skip_raw[:MAX_SKIP]
    skip_raw.sort(key=lambda x: (x[1], x[2]))
    SK = len(skip_raw)
    skip_bow = [0.0] * V
    for i1 in range(V):
        tot = skip_hist_tot.get(i1, 0.0)
        if tot > 0:
            gamma = (Dskip[0] * skip_n1[i1] + Dskip[1] * skip_n2[i1] + Dskip[2] * skip_n3[i1]) / tot
            skip_bow[i1] = math.log(max(1e-6, min(0.95, gamma)))
        else:
            skip_bow[i1] = -0.25
    skip_rows = [[] for _ in range(V)]
    for c, i1, i3 in skip_raw:
        tot = skip_hist_tot[i1]
        d = discount_for(c, Dskip)
        lam = math.exp(skip_bow[i1])
        p = max(0.0, c - d) / tot + lam * math.exp(uni_lp[i3])
        skip_rows[i1].append((i3, math.log(max(p, 1e-12))))
    del skip_raw
    print(f"[{time.time()-t0:5.1f}s] Skip bigrams: {SK}")

    # Serialize NMLM v2
    # Header: "NMLM" + uint32(version=2, V, B, T, BW, SK)
    # Vocab[V]: uint8 len, utf8, int16 uni_lp, int16 uni_bow, int16 bwd_bow, int16 skip_bow, int8 style
    # Forward Bigrams CSR[V] (dst, bi_lp, bi_bow)
    # Forward Trigrams CSR[B] (dst, tri_lp)
    # Backward Bigrams CSR[V] (dst, bwd_lp)
    # Skip Bigrams CSR[V] (dst, skip_lp)
    out = bytearray()
    out += b"NMLM"
    out += struct.pack("<IIIIII", 2, V, B, T, BW, SK)
    for i in range(V):
        wb = vocab[i].encode("utf-8")
        out.append(len(wb))
        out += wb
        out += struct.pack(
            "<hhhhb",
            quantize_lp(uni_lp[i]),
            quantize_lp(uni_bow[i]),
            quantize_lp(bwd_bow[i]),
            quantize_lp(skip_bow[i]),
            style[i],
        )

    write_csr_pair(out, V, bi_rows, with_bow=True)
    del bi_rows
    write_csr_pair(out, B, tri_rows, with_bow=False)
    del tri_rows
    write_csr_pair(out, V, bwd_rows, with_bow=False)
    del bwd_rows
    write_csr_pair(out, V, skip_rows, with_bow=False)
    del skip_rows

    os.makedirs(os.path.dirname(OUT_LM), exist_ok=True)
    with gzip.open(OUT_LM, "wb", compresslevel=9) as f:
        f.write(out)

    print(f"[{time.time()-t0:5.1f}s] Wrote NMLM v2 {OUT_LM}: raw={len(out)/1e6:.2f} MB, gz={os.path.getsize(OUT_LM)/1e6:.2f} MB")


if __name__ == "__main__":
    main()
