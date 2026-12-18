#!/usr/bin/env python3
"""
Train NMLM v3 (Bidirectional 4-gram Language Model):
  - 130k normalized Persian vocab with colloquial/formal style score
  - Modified Kneser-Ney Forward Bigram (1.0M), Trigram (1.2M), and 4-gram (550k)
  - Modified Kneser-Ney Backward Bigram (600k) and Backward Trigram (500k)
  - Skip-Bigram P(w_t | w_{t-2}, *) (400k)
Strictly excludes heldout_test.tsv and val_set.tsv for honest apples-to-apples evaluation.
"""
import bz2
import gc
import gzip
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

MAX_VOCAB = 130000
MAX_BI = 1000000
MAX_TRI = 1200000
MAX_4G = 550000
MAX_BWD_BI = 600000
MAX_BWD_TRI = 500000
MAX_SKIP = 400000

PERSIAN_CHARS = set("ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیآأإؤئءۀ\u200c")
TRANS = str.maketrans({
    "ي": "ی", "ى": "ی", "ې": "ی",
    "ك": "ک", "ة": "ه", "ھ": "ه", "ـ": "",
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
    return [nw for m in WORD_RE.finditer(line) if (nw := norm_word(m.group(0)))]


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
        with tarfile.open(fp, "r|gz") as tf:
            for m in tf:
                if m.name.endswith("-sentences.txt"):
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    for raw in f:
                        _, _, txt = raw.decode("utf-8", errors="ignore").partition("\t")
                        if txt:
                            yield txt
                    return
    except (EOFError, tarfile.TarError, OSError):
        pass


def quantize_lp(lp: float) -> int:
    v = int(round(lp * 100.0))
    return 0 if v > 0 else (-32700 if v < -32700 else v)


def write_uvarint(buf: bytearray, x: int):
    while x >= 0x80:
        buf.append((x & 0x7F) | 0x80)
        x >>= 7
    buf.append(x)


def estimate_mkn_discounts(counter: Counter):
    n1 = n2 = n3 = n4 = 0
    for c in counter.values():
        if c == 1: n1 += 1
        elif c == 2: n2 += 1
        elif c == 3: n3 += 1
        elif c == 4: n4 += 1
    if n1 == 0 or n2 == 0 or n3 == 0:
        return (0.65, 0.85, 0.95)
    Y = n1 / (n1 + 2.0 * n2)
    d1 = max(0.2, min(0.95, 1.0 - 2.0 * Y * (n2 / n1)))
    d2 = max(0.3, min(1.5, 2.0 - 3.0 * Y * (n3 / n2)))
    d3 = max(0.4, min(2.0, 3.0 - 4.0 * Y * (n4 / max(1, n3))))
    return (d1, d2, d3)


def disc(c, D):
    if c <= 0: return 0.0
    if c == 1: return D[0]
    if c == 2: return D[1]
    return D[2]


def write_csr(out: bytearray, n_rows: int, rows, with_bow: bool):
    for i in range(n_rows):
        row = rows[i]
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


def load_excluded_set(paths):
    ex = set()
    for p in paths:
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                for line in f:
                    _, _, s = line.rstrip("\n").partition("\t")
                    if s:
                        ex.add(s)
    return ex


def main():
    t0 = time.time()
    excluded = load_excluded_set([HELDOUT_PATH, VAL_PATH])
    print(f"Excluded {len(excluded)} held-out + val sentences")

    opensub_big = os.path.join(CORP_DIR, "opensub_fa_big.txt.gz")
    opensub_38 = os.path.join(CORP_DIR, "opensub_fa_38m.txt.gz")
    opensub_fp = opensub_big if os.path.exists(opensub_big) and os.path.getsize(opensub_big) > os.path.getsize(opensub_38) else opensub_38

    leip_100 = os.path.join(CORP_DIR, "leipzig_news.tar.gz")
    leip_300 = os.path.join(CORP_DIR, "leipzig_news_300k.tar.gz")
    leip_fp = leip_300 if os.path.exists(leip_300) and os.path.getsize(leip_300) > 40_000_000 else leip_100

    print(f"OpenSub: {os.path.basename(opensub_fp)} ({os.path.getsize(opensub_fp)/1e6:.1f} MB)")
    print(f"Leipzig: {os.path.basename(leip_fp)} ({os.path.getsize(leip_fp)/1e6:.1f} MB)")

    # Store tokenized sentences compactly as tuples only for counts? No, pass-by-pass is too slow.
    # Single pass collecting uni, bi, tri, fg4, bwd_bi, bwd_tri, skip with integer pruning thresholds!
    uni = Counter()
    bi = Counter()
    tri = Counter()
    fg4 = Counter()
    bwd_bi = Counter()
    bwd_tri = Counter()
    skip = Counter()

    sources = [
        ("opensub", 1, lambda: iter_gz(opensub_fp)),
        ("tatoeba", 3, iter_tatoeba),
        ("ted", 2, lambda: iter_gz(os.path.join(CORP_DIR, "ted_fa.txt.gz"))),
        ("leipzig", 1, lambda: iter_leipzig(leip_fp)),
    ]

    total_sents = 0
    total_tokens = 0
    for name, wgt, gen_fn in sources:
        sc = 0
        for raw_line in gen_fn():
            toks = tokenize_line(raw_line)
            if len(toks) < 2:
                continue
            sent_str = " ".join(toks)
            if sent_str in excluded:
                continue
            sc += 1
            total_sents += 1
            total_tokens += len(toks)

            seq = [BOS] + toks + [EOS]
            L = len(seq)
            for w in toks:
                uni[w] += wgt
            uni[BOS] += wgt
            uni[EOS] += wgt
            for i in range(L - 1):
                a, b = seq[i], seq[i + 1]
                bi[(a, b)] += wgt
                bwd_bi[(b, a)] += wgt
            for i in range(L - 2):
                a, b, c = seq[i], seq[i + 1], seq[i + 2]
                tri[(a, b, c)] += wgt
                bwd_tri[(c, b, a)] += wgt
                skip[(a, c)] += wgt
            for i in range(L - 3):
                fg4[(seq[i], seq[i + 1], seq[i + 2], seq[i + 3])] += wgt

            # Periodic pruning of singletons to keep RAM comfortably under ~1.2 GB
            if total_sents % 400000 == 0:
                if len(fg4) > 3_500_000:
                    fg4 = Counter({k: v for k, v in fg4.items() if v >= 2})
                if len(tri) > 4_500_000:
                    tri = Counter({k: v for k, v in tri.items() if v >= 2})
                if len(bwd_tri) > 4_000_000:
                    bwd_tri = Counter({k: v for k, v in bwd_tri.items() if v >= 2})
                if len(skip) > 3_500_000:
                    skip = Counter({k: v for k, v in skip.items() if v >= 2})
                gc.collect()
                print(f"  [{time.time()-t0:5.1f}s] progress {total_sents} sents | tri={len(tri)} fg4={len(fg4)} btri={len(bwd_tri)}", flush=True)

        print(f"[{time.time()-t0:5.1f}s] {name:8s}: {sc:7d} sents", flush=True)

    # Merge fa_full.txt for rare valid word coverage
    fa_full_path = os.path.join(CORP_DIR, "fa_full.txt")
    if os.path.exists(fa_full_path):
        added = 0
        with open(fa_full_path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.rstrip("\n").split()
                if len(parts) < 2 or not parts[-1].isdigit():
                    continue
                c = int(parts[-1])
                if c < 2:
                    continue
                w = norm_word(parts[0])
                if not w:
                    continue
                if w not in uni:
                    added += 1
                uni[w] += max(1, int(c ** 0.5))
        print(f"[{time.time()-t0:5.1f}s] Merged fa_full.txt (+{added} words)")

    # Build vocab
    uni_words = [(w, c) for w, c in uni.items() if w not in (BOS, EOS)]
    uni_words.sort(key=lambda x: (-x[1], x[0]))
    uni_words = uni_words[: MAX_VOCAB - 2]
    vocab = [BOS, EOS] + [w for w, _ in uni_words]
    w2id = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    print(f"[{time.time()-t0:5.1f}s] Vocab={V} | sents={total_sents} | tokens={total_tokens}")

    import math
    tot_uni = sum(c for _, c in uni_words) + uni[EOS] + 1.0
    uni_lp = [0.0] * V
    uni_lp[0] = -12.0
    uni_lp[1] = math.log((uni[EOS] + 1.0) / tot_uni)
    for w, c in uni_words:
        uni_lp[w2id[w]] = math.log((c + 0.5) / tot_uni)

    D2 = estimate_mkn_discounts(bi)
    D3 = estimate_mkn_discounts(tri)
    D4 = estimate_mkn_discounts(fg4)
    Db2 = estimate_mkn_discounts(bwd_bi)
    Db3 = estimate_mkn_discounts(bwd_tri)
    Ds = estimate_mkn_discounts(skip)
    print(f"[{time.time()-t0:5.1f}s] MKN D2={tuple(round(x,2) for x in D2)} D3={tuple(round(x,2) for x in D3)} D4={tuple(round(x,2) for x in D4)}")

    # ---------- 1) Forward Bigrams ----------
    bi_tot, bi_n1, bi_n2, bi_n3 = defaultdict(float), defaultdict(int), defaultdict(int), defaultdict(int)
    bi_raw = []
    for (w1, w2), c in bi.items():
        if c < 2: continue
        i1, i2 = w2id.get(w1), w2id.get(w2)
        if i1 is None or i2 is None: continue
        bi_tot[i1] += c
        if c == 1: bi_n1[i1] += 1
        elif c == 2: bi_n2[i1] += 1
        else: bi_n3[i1] += 1
        bi_raw.append((c, i1, i2))
    del bi; gc.collect()
    bi_raw.sort(reverse=True)
    if len(bi_raw) > MAX_BI: bi_raw = bi_raw[:MAX_BI]
    bi_raw.sort(key=lambda x: (x[1], x[2]))
    B = len(bi_raw)

    uni_bow = [0.0] * V
    for i1 in range(V):
        tot = bi_tot.get(i1, 0.0)
        if tot > 0:
            g = (D2[0]*bi_n1[i1] + D2[1]*bi_n2[i1] + D2[2]*bi_n3[i1]) / tot
            uni_bow[i1] = math.log(max(1e-6, min(0.95, g)))
        else:
            uni_bow[i1] = -0.25

    bi_idx_map = {}
    bi_rows = [[] for _ in range(V)]
    bi_lp = [0.0] * B
    for idx, (c, i1, i2) in enumerate(bi_raw):
        bi_idx_map[(i1, i2)] = idx
        tot = bi_tot[i1]
        p = max(0.0, c - disc(c, D2)) / tot + math.exp(uni_bow[i1]) * math.exp(uni_lp[i2])
        lp = math.log(max(p, 1e-12))
        bi_lp[idx] = lp
        bi_rows[i1].append((i2, lp, 0.0))
    del bi_raw, bi_tot, bi_n1, bi_n2, bi_n3; gc.collect()
    print(f"[{time.time()-t0:5.1f}s] Forward bigrams: {B}")

    # ---------- 2) Forward Trigrams ----------
    tri_tot, tri_n1, tri_n2, tri_n3 = defaultdict(float), defaultdict(int), defaultdict(int), defaultdict(int)
    tri_raw = []
    for (w1, w2, w3), c in tri.items():
        if c < 2: continue
        i1, i2, i3 = w2id.get(w1), w2id.get(w2), w2id.get(w3)
        if i1 is None or i2 is None or i3 is None: continue
        bidx = bi_idx_map.get((i1, i2))
        if bidx is None: continue
        tri_tot[bidx] += c
        if c == 1: tri_n1[bidx] += 1
        elif c == 2: tri_n2[bidx] += 1
        else: tri_n3[bidx] += 1
        tri_raw.append((c, bidx, i1, i2, i3))
    del tri; gc.collect()
    tri_raw.sort(reverse=True)
    if len(tri_raw) > MAX_TRI: tri_raw = tri_raw[:MAX_TRI]
    tri_raw.sort(key=lambda x: (x[1], x[4]))
    T = len(tri_raw)

    bi_bow = [0.0] * B
    for bidx in range(B):
        tot = tri_tot.get(bidx, 0.0)
        if tot > 0:
            g = (D3[0]*tri_n1[bidx] + D3[1]*tri_n2[bidx] + D3[2]*tri_n3[bidx]) / tot
            bi_bow[bidx] = math.log(max(1e-6, min(0.95, g)))
    pos = 0
    for i1 in range(V):
        r = bi_rows[i1]
        for j in range(len(r)):
            i2, lp, _ = r[j]
            r[j] = (i2, lp, bi_bow[pos])
            pos += 1

    tri_idx_map = {}
    tri_rows = [[] for _ in range(B)]
    tri_lp = [0.0] * T
    for tidx, (c, bidx, i1, i2, i3) in enumerate(tri_raw):
        tri_idx_map[(i1, i2, i3)] = tidx
        tot = tri_tot[bidx]
        bo = bi_idx_map.get((i2, i3))
        p_bo = math.exp(bi_lp[bo]) if bo is not None else math.exp(uni_bow[i2] + uni_lp[i3])
        p = max(0.0, c - disc(c, D3)) / tot + math.exp(bi_bow[bidx]) * p_bo
        lp = math.log(max(p, 1e-12))
        tri_lp[tidx] = lp
        tri_rows[bidx].append((i3, lp, 0.0))
    del tri_raw, tri_tot, tri_n1, tri_n2, tri_n3; gc.collect()
    print(f"[{time.time()-t0:5.1f}s] Forward trigrams: {T}")

    # ---------- 3) Forward 4-grams ----------
    fg4_tot, fg4_n1, fg4_n2, fg4_n3 = defaultdict(float), defaultdict(int), defaultdict(int), defaultdict(int)
    fg4_raw = []
    for (w1, w2, w3, w4), c in fg4.items():
        if c < 2: continue
        i1, i2, i3, i4 = w2id.get(w1), w2id.get(w2), w2id.get(w3), w2id.get(w4)
        if i1 is None or i2 is None or i3 is None or i4 is None: continue
        tidx = tri_idx_map.get((i1, i2, i3))
        if tidx is None: continue
        fg4_tot[tidx] += c
        if c == 1: fg4_n1[tidx] += 1
        elif c == 2: fg4_n2[tidx] += 1
        else: fg4_n3[tidx] += 1
        fg4_raw.append((c, tidx, i2, i3, i4))
    del fg4; gc.collect()
    fg4_raw.sort(reverse=True)
    if len(fg4_raw) > MAX_4G: fg4_raw = fg4_raw[:MAX_4G]
    fg4_raw.sort(key=lambda x: (x[1], x[4]))
    F4 = len(fg4_raw)

    tri_bow = [0.0] * T
    for tidx in range(T):
        tot = fg4_tot.get(tidx, 0.0)
        if tot > 0:
            g = (D4[0]*fg4_n1[tidx] + D4[1]*fg4_n2[tidx] + D4[2]*fg4_n3[tidx]) / tot
            tri_bow[tidx] = math.log(max(1e-6, min(0.95, g)))
    pos = 0
    for bidx in range(B):
        r = tri_rows[bidx]
        for j in range(len(r)):
            i3, lp, _ = r[j]
            r[j] = (i3, lp, tri_bow[pos])
            pos += 1

    fg4_rows = [[] for _ in range(T)]
    for c, tidx, i2, i3, i4 in fg4_raw:
        tot = fg4_tot[tidx]
        bo_t = tri_idx_map.get((i2, i3, i4))
        if bo_t is not None:
            p_bo = math.exp(tri_lp[bo_t])
        else:
            bo_b = bi_idx_map.get((i3, i4))
            p_bo = math.exp(bi_lp[bo_b]) if bo_b is not None else math.exp(uni_bow[i3] + uni_lp[i4])
        p = max(0.0, c - disc(c, D4)) / tot + math.exp(tri_bow[tidx]) * p_bo
        fg4_rows[tidx].append((i4, math.log(max(p, 1e-12))))
    del fg4_raw, fg4_tot, fg4_n1, fg4_n2, fg4_n3, tri_idx_map, tri_lp, tri_bow, bi_idx_map, bi_lp, bi_bow
    gc.collect()
    print(f"[{time.time()-t0:5.1f}s] Forward 4-grams: {F4}")

    # ---------- 4) Backward Bigrams P(w_t | w_{t+1}) ----------
    bb_tot, bb_n1, bb_n2, bb_n3 = defaultdict(float), defaultdict(int), defaultdict(int), defaultdict(int)
    bb_raw = []
    for (wn, wc), c in bwd_bi.items():
        if c < 2: continue
        inxt, icur = w2id.get(wn), w2id.get(wc)
        if inxt is None or icur is None: continue
        bb_tot[inxt] += c
        if c == 1: bb_n1[inxt] += 1
        elif c == 2: bb_n2[inxt] += 1
        else: bb_n3[inxt] += 1
        bb_raw.append((c, inxt, icur))
    del bwd_bi; gc.collect()
    bb_raw.sort(reverse=True)
    if len(bb_raw) > MAX_BWD_BI: bb_raw = bb_raw[:MAX_BWD_BI]
    bb_raw.sort(key=lambda x: (x[1], x[2]))
    BB = len(bb_raw)

    bwd_bow = [0.0] * V
    for inxt in range(V):
        tot = bb_tot.get(inxt, 0.0)
        if tot > 0:
            g = (Db2[0]*bb_n1[inxt] + Db2[1]*bb_n2[inxt] + Db2[2]*bb_n3[inxt]) / tot
            bwd_bow[inxt] = math.log(max(1e-6, min(0.95, g)))
        else:
            bwd_bow[inxt] = -0.25

    bb_idx_map = {}
    bb_rows = [[] for _ in range(V)]
    bb_lp = [0.0] * BB
    for idx, (c, inxt, icur) in enumerate(bb_raw):
        bb_idx_map[(inxt, icur)] = idx
        tot = bb_tot[inxt]
        p = max(0.0, c - disc(c, Db2)) / tot + math.exp(bwd_bow[inxt]) * math.exp(uni_lp[icur])
        lp = math.log(max(p, 1e-12))
        bb_lp[idx] = lp
        bb_rows[inxt].append((icur, lp, 0.0))
    del bb_raw, bb_tot, bb_n1, bb_n2, bb_n3; gc.collect()
    print(f"[{time.time()-t0:5.1f}s] Backward bigrams: {BB}")

    # ---------- 5) Backward Trigrams P(w_t | w_{t+2}, w_{t+1}) ----------
    bt_tot, bt_n1, bt_n2, bt_n3 = defaultdict(float), defaultdict(int), defaultdict(int), defaultdict(int)
    bt_raw = []
    for (w2, w1, w0), c in bwd_tri.items():
        if c < 2: continue
        i2, i1, i0 = w2id.get(w2), w2id.get(w1), w2id.get(w0)
        if i2 is None or i1 is None or i0 is None: continue
        bidx = bb_idx_map.get((i2, i1))
        if bidx is None: continue
        bt_tot[bidx] += c
        if c == 1: bt_n1[bidx] += 1
        elif c == 2: bt_n2[bidx] += 1
        else: bt_n3[bidx] += 1
        bt_raw.append((c, bidx, i1, i0))
    del bwd_tri; gc.collect()
    bt_raw.sort(reverse=True)
    if len(bt_raw) > MAX_BWD_TRI: bt_raw = bt_raw[:MAX_BWD_TRI]
    bt_raw.sort(key=lambda x: (x[1], x[3]))
    BT = len(bt_raw)

    bb_bow = [0.0] * BB
    for bidx in range(BB):
        tot = bt_tot.get(bidx, 0.0)
        if tot > 0:
            g = (Db3[0]*bt_n1[bidx] + Db3[1]*bt_n2[bidx] + Db3[2]*bt_n3[bidx]) / tot
            bb_bow[bidx] = math.log(max(1e-6, min(0.95, g)))
    pos = 0
    for inxt in range(V):
        r = bb_rows[inxt]
        for j in range(len(r)):
            icur, lp, _ = r[j]
            r[j] = (icur, lp, bb_bow[pos])
            pos += 1

    bt_rows = [[] for _ in range(BB)]
    for c, bidx, i1, i0 in bt_raw:
        tot = bt_tot[bidx]
        bo = bb_idx_map.get((i1, i0))
        p_bo = math.exp(bb_lp[bo]) if bo is not None else math.exp(bwd_bow[i1] + uni_lp[i0])
        p = max(0.0, c - disc(c, Db3)) / tot + math.exp(bb_bow[bidx]) * p_bo
        bt_rows[bidx].append((i0, math.log(max(p, 1e-12))))
    del bt_raw, bt_tot, bt_n1, bt_n2, bt_n3, bb_idx_map, bb_lp, bb_bow; gc.collect()
    print(f"[{time.time()-t0:5.1f}s] Backward trigrams: {BT}")

    # ---------- 6) Skip-Bigrams P(w_t | w_{t-2}, *) ----------
    sk_tot, sk_n1, sk_n2, sk_n3 = defaultdict(float), defaultdict(int), defaultdict(int), defaultdict(int)
    sk_raw = []
    for (w1, w3), c in skip.items():
        if c < 3: continue
        i1, i3 = w2id.get(w1), w2id.get(w3)
        if i1 is None or i3 is None: continue
        sk_tot[i1] += c
        if c == 1: sk_n1[i1] += 1
        elif c == 2: sk_n2[i1] += 1
        else: sk_n3[i1] += 1
        sk_raw.append((c, i1, i3))
    del skip; gc.collect()
    sk_raw.sort(reverse=True)
    if len(sk_raw) > MAX_SKIP: sk_raw = sk_raw[:MAX_SKIP]
    sk_raw.sort(key=lambda x: (x[1], x[2]))
    SK = len(sk_raw)

    skip_bow = [0.0] * V
    for i1 in range(V):
        tot = sk_tot.get(i1, 0.0)
        if tot > 0:
            g = (Ds[0]*sk_n1[i1] + Ds[1]*sk_n2[i1] + Ds[2]*sk_n3[i1]) / tot
            skip_bow[i1] = math.log(max(1e-6, min(0.95, g)))
        else:
            skip_bow[i1] = -0.25

    sk_rows = [[] for _ in range(V)]
    for c, i1, i3 in sk_raw:
        tot = sk_tot[i1]
        p = max(0.0, c - disc(c, Ds)) / tot + math.exp(skip_bow[i1]) * math.exp(uni_lp[i3])
        sk_rows[i1].append((i3, math.log(max(p, 1e-12))))
    del sk_raw, sk_tot, sk_n1, sk_n2, sk_n3; gc.collect()
    print(f"[{time.time()-t0:5.1f}s] Skip bigrams: {SK}")

    # Serialize NMLM v3
    # Header: "NMLM" + uint32(version=3, V, B, T, F4, BB, BT, SK)
    out = bytearray()
    out += b"NMLM"
    out += struct.pack("<IIIIIIII", 3, V, B, T, F4, BB, BT, SK)
    for i in range(V):
        wb = vocab[i].encode("utf-8")
        out.append(len(wb))
        out += wb
        out += struct.pack("<hhhh", quantize_lp(uni_lp[i]), quantize_lp(uni_bow[i]), quantize_lp(bwd_bow[i]), quantize_lp(skip_bow[i]))

    write_csr(out, V, bi_rows, True); del bi_rows
    write_csr(out, B, tri_rows, True); del tri_rows
    write_csr(out, T, fg4_rows, False); del fg4_rows
    write_csr(out, V, bb_rows, True); del bb_rows
    write_csr(out, BB, bt_rows, False); del bt_rows
    write_csr(out, V, sk_rows, False); del sk_rows

    os.makedirs(os.path.dirname(OUT_LM), exist_ok=True)
    with gzip.open(OUT_LM, "wb", compresslevel=6) as f:
        f.write(out)

    print(f"[{time.time()-t0:5.1f}s] Wrote NMLM v3 {OUT_LM}: raw={len(out)/1e6:.2f} MB, gz={os.path.getsize(OUT_LM)/1e6:.2f} MB")


if __name__ == "__main__":
    main()
