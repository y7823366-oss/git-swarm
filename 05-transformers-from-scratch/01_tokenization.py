# -*- coding: utf-8 -*-
# 01 — Tokenization from scratch
# نتعلم هنا أن أول خطوة في أي NLP هي تحويل النص إلى أرقام (tokens).
# نبني ثلاثة tokenizers بالترتيب: حرفي، ثم كلمات، ثم Byte-Pair Encoding
# (الخوارزمية التي يستخدمها GPT/LLaMA فعلياً) مع شرح جدول الـ merges.

"""
01 — Tokenization: character → word → Byte-Pair Encoding (from scratch).

Neural networks only eat numbers, so the first job of any NLP pipeline is
turning text into a sequence of integer ids:

    "hello world"  ->  [4, 12]

We build three tokenizers by hand:
  1. Character-level : vocab = every distinct character.
  2. Word-level      : vocab = every distinct word (crude splitting on spaces).
  3. Byte-Pair Encoding (BPE): start from characters and iteratively merge
     the most frequent pair of symbols — this is (a simplified version of)
     what GPT/LLaMA use, with a learned merge table.
"""

from collections import Counter

CORPUS = """
the cat sat on the mat
the dog sat on the log
the cat and the dog
a friendly cat met a friendly dog
the dog chased the cat
cats and dogs are friendly friends
""".strip()


# ---------------------------------------------------------------------------
# 1. Character-level tokenizer
# ---------------------------------------------------------------------------
class CharTokenizer:
    """Tiny vocab: one id per distinct character. Sequence gets long, but
    vocab never has unknown words. GPT-2 style models start here (bytes)."""

    def __init__(self, text: str):
        # vocab مبني على الحروف المميزة فقط، مرتبة لترتيب ثابت
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}  # str -> id
        self.itos = {i: c for c, i in self.stoi.items()}      # id -> str

    def encode(self, text: str) -> list:
        return [self.stoi[c] for c in text]

    def decode(self, ids: list) -> str:
        return "".join(self.itos[i] for i in ids)


# ---------------------------------------------------------------------------
# 2. Word-level tokenizer
# ---------------------------------------------------------------------------
class WordTokenizer:
    """Vocab of whole words. Shorter sequences, but the vocab explodes on
    real text and every unseen word is lost (the OOV problem)."""

    def __init__(self, text: str):
        words = text.lower().split()
        self.words = sorted(set(words))
        self.stoi = {w: i for i, w in enumerate(self.words)}
        self.itos = {i: w for w, i in self.stoi.items()}

    def encode(self, text: str) -> list:
        # words outside the vocab get id 0 placeholder-ish "<unk>" behavior
        unk = self.stoi.get("<unk>")
        ids = [self.stoi[w] for w in text.lower().split() if w in self.stoi]
        return ids if unk is None else ids

    def decode(self, ids: list) -> str:
        return " ".join(self.itos[i] for i in ids)


# ---------------------------------------------------------------------------
# 3. Byte-Pair Encoding (the GPT tokenizer algorithm, simplified)
# ---------------------------------------------------------------------------
class BPETokenizer:
    """Start from characters, repeatedly merge the most frequent adjacent
    pair into a new symbol. Two artifacts are learned:

      merges : ordered list of (left, right) pairs. The ORDER is the
               compression priority — earlier merges apply first.
      vocab  : merges build new tokens; vocab = base chars + every merged
               token, in creation order. This is the "merge table".
    """

    def __init__(self, text: str, n_merges: int = 25):
        # كل سطر يبدأ بمسافة تفصله عن اللي قبله، ونشتغل على الرموز (words)
        corpus_words = [("<w> " + line.strip().lower()).split() for line in text.splitlines()]
        self.merges = []  # جدول الـ merges: مرتب بأولوية الدمج
        vocab = set(self._symbols(corpus_words))
        while len(self.merges) < n_merges:
            pair_counts = Counter()
            for words in corpus_words:
                for word in words:
                    symbols = tuple(word)
                    # عدّ كل زوج متجاور داخل كل كلمة
                    for a, b in zip(symbols, symbols[1:]):
                        pair_counts[(a, b)] += 1
            if not pair_counts:
                break
            best, count = pair_counts.most_common(1)[0]
            if count < 2:  # زوج يتكرر مرة واحدة فقط: لا فائدة من الدمج
                break
            self.merges.append(best)
            vocab.add(best[0] + best[1])  # التوكن الجديد يدخل المفردات
            corpus_words = [[self._apply_merge(word, best) for word in line]
                            for line in corpus_words]
        self.vocab = sorted(vocab)
        self.stoi = {t: i for i, t in enumerate(self.vocab)}

    @staticmethod
    def _symbols(words):
        for line in words:
            for w in line:
                yield from w

    @staticmethod
    def _apply_merge(word: str, pair) -> str:
        """Replace one occurrence of the pair inside a single word."""
        merged = pair[0] + pair[1]
        for i in range(len(word) - 1):
            if word[i] == pair[0] and word[i + 1] == pair[1]:
                return word[:i] + merged + word[i + 2:]
        return word

    def _apply_merges(self, word: str) -> str:
        # نطبق الـ merges بالترتيب المسجل = أولوية learned
        for pair in self.merges:
            word = self._apply_merge(word, pair)
        return word

    def encode(self, text: str) -> list:
        out = []
        for w in ("<w> " + text.lower()).split():
            merged = self._apply_merges(w)
            # الترميز النهائي: رموز موجودة في المفردات (قد تبقى أحرف)
            i = 0
            while i < len(merged):
                for j in range(len(merged), i, -1):
                    if merged[i:j] in self.stoi:
                        out.append(self.stoi[merged[i:j]])
                        i = j
                        break
                else:
                    i += 1
        return out

    def decode(self, ids: list) -> str:
        return "".join(self.vocab[i] for i in ids)


# ---------------------------------------------------------------------------
def main():
    text = CORPUS.replace("\n", " ")

    print("=" * 60)
    print("1) CHARACTER-LEVEL")
    print("=" * 60)
    ch = CharTokenizer(text)
    ids = ch.encode("the cat")
    print("vocab size :", len(ch.chars), "->", ch.chars)
    print("encode('the cat')  :", ids)
    print("decode back        :", repr(ch.decode(ids)))
    print("comment: seq lengths ~7 chars/word; vocab can never go OOV.")

    print()
    print("=" * 60)
    print("2) WORD-LEVEL")
    print("=" * 60)
    wd = WordTokenizer(text)
    ids = wd.encode("the friendly cat")
    print("vocab size :", len(wd.words))
    print("encode('the friendly cat') :", ids)
    print("decode back        :", wd.decode(ids))
    print("comment: shorter sequences, but big vocab + OOV problem.")

    print()
    print("=" * 60)
    print("3) BYTE-PAIR ENCODING (GPT-style)")
    print("=" * 60)
    bpe = BPETokenizer(text, n_merges=15)
    print("MERGE TABLE (learned, in priority order):")
    for rank, pair in enumerate(bpe.merges):
        print(f"  {rank:2d}: {pair[0]!r} + {pair[1]!r} -> {pair[0] + pair[1]!r}")
    print("vocab size :", len(bpe.vocab))
    ids = bpe.encode("the cat")
    print("encode('the cat')  :", ids)
    print("decoded tokens     :", [bpe.vocab[i] for i in ids])
    ids2 = bpe.encode("friendly")
    print("encode('friendly') :", ids2)
    print("decoded tokens     :", [bpe.vocab[i] for i in ids2])
    print("comment: BPE compresses frequent substrings into single tokens,")
    print("         keeping vocab bounded and handling unknown words as chars.")

    print()
    print("=" * 60)
    print("COMPARISON")
    print("=" * 60)
    s = "the friendly cat sat"
    print(f"'{s}'  char ids : {len(ch.encode(s))} tokens")
    print(f"'{s}'  word ids : {len(wd.encode(s))} tokens")
    print(f"'{s}'  bpe  ids : {len(bpe.encode(s))} tokens")

    # ============================== 🏋️ EXERCISES ==============================
    # 1. Replace the whitespace BPE with a real byte-level version: iterate
    #    over the bytes of each word (as ints) instead of characters. Why do
    #    modern LLMs prefer bytes over unicode chars? (hint: vocab size 256.)
    #
    # 2. In BPETokenizer, remove the `if count < 2` early stop. What happens
    #    to the merge table on this tiny corpus? Raise n_merges to 60 and look.
    #
    # 3. Add subword pieces to WordTokenizer's fallback: encode unseen words
    #    character-by-character. Measure how often each tokenizer hits "unk".
    #
    # 4. Compute the compression ratio |chars| / |bpe tokens| for the corpus
    #    with n_merges in {5, 10, 20, 40}. Plot (or print) the trade-off
    #    curve between vocab size and sequence length.
    #
    # 5. Train BPE on a new corpus of your own (e.g. paste 20 lines of text)
    #    and predict which merges will be learned first before running it.
    #    Then check.


if __name__ == "__main__":
    main()