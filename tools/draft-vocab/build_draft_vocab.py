#!/usr/bin/env python3
"""Build a pruned draft vocabulary binary (little-endian i32 token IDs) from Inkling-2-Mini tokenizer.json.

Purely tokenizer-structure-based (no benchmark fitting):
  - All 256 base byte tokens + all added special tokens
  - All pure-ASCII tokens in the 200K vocabulary (103,320 tokens -> 100% ASCII/English/code coverage)
  - Padded to a multiple of 16 (104,448 IDs) with earliest non-ASCII punctuation/common tokens
Sorted ascending for L2/row locality in indirect NVFP4 unembed reads (0 extra VRAM).

Usage:
  python3 build_draft_vocab.py /path/to/inkling-2-mini/tokenizer.json /path/to/inkling-2-mini/draft_vocab_104k.bin
"""
import json, struct, sys

def main():
    if len(sys.argv) != 3:
        print(f"usage: {sys.argv[0]} TOKENIZER_JSON OUT_BIN", file=sys.stderr)
        sys.exit(2)
    tok_path, out_path = sys.argv[1], sys.argv[2]
    t = json.load(open(tok_path))
    vocab = t["model"]["vocab"]
    inv = {i: k for k, i in vocab.items()}

    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    c2b = {chr(c): b for b, c in zip(bs, cs)}

    def is_ascii(s):
        try:
            return all(c2b[ch] < 128 for ch in s)
        except KeyError:
            return False

    sel = set(range(256))
    for a in t.get("added_tokens", []):
        if 0 <= a["id"] < 201024:
            sel.add(a["id"])
    for i in range(len(vocab)):
        if i in inv and is_ascii(inv[i]):
            sel.add(i)
    for i in range(len(vocab)):
        if len(sel) >= 104448:
            break
        if i not in sel:
            sel.add(i)

    ids = sorted(sel)
    with open(out_path, "wb") as f:
        f.write(struct.pack(f"<{len(ids)}i", *ids))
    print(f"wrote {out_path}: {len(ids)} ids (min={ids[0]}, max={ids[-1]})")

if __name__ == "__main__":
    main()
