# Test vectors for our C++ tokenizer: ids (and <Figure k> index sets) from the fork's own MAGI-2 tokenizer.
# usage: tok_vectors.py <prompts.json> <negative.txt> <out.json>
import json, random, sys
sys.path.insert(0, "/src/fork")
from comfy.cli_args import args
args.cpu = True
from comfy.text_encoders import magi2
t = magi2.Magi2Tokenizer(); sd = t.sd_tokenizer
texts = [p["text"] for p in json.load(open(sys.argv[1]))] + [open(sys.argv[2]).read().strip(), ""]
texts += [
 "A barista says <Figure 1> hello", "The first frame refers to <Figure 1>", "<Figure 1> and <Figure 2> walk; <Figure 10> waves.",
 "Don't stop, I'M sure they'LL say it's fine, we'VE seen it; he'd go. 'tis the season, rock 'n' roll",
 "it'ſ a test 'S 'T 'RE", "O fată cântă într-o piață aglomerată, șoptind: „Bună dimineața, țară!”", "O fată cântă într-o piaţă",
 "Straße über Köln, façade, naïve, Ærøskøbing, Łódź, İstanbul, ǅ ǈ ǋ", "Привет, мир! Ёлка 2026 года.", "Γειά σου Κόσμε", "שלום עולם", "مرحبا بالعالم ١٢٣",
 "你好，世界！这是一个测试。", "こんにちは世界、カタカナとひらがな。ｶﾀｶﾅ", "안녕하세요 세계 한국어", "한 글", "𠀀𠀁 rare 𪚥 ext-B", "mixed中文and英文123text",
 "emoji 😀👍🏽 👨‍👩‍👧‍👦 🇷🇴 done", "numbers 1234567890 3.14159 1,000,000 ½ ² Ⅷ ٣", "tabs\tand\nnewlines\r\nand  double  spaces   triple", "trailing spaces   ", "   leading spaces",
 "\n\nstarts with newlines", "ends with newline\n", "a \n b \r\n c\n\n\nd", "x  \n  y", " ", "  ", "\n", "\t", "a", "A", "ab", "!!!", "...", "?!?!", "$100 & 50% off #sale @home",
 "http://example.com/path?query=1&x=2#frag", "snake_case camelCase PascalCase kebab-case", "C++ is not C# or F#; x = y + z * (a - b) / c;", "{\"key\": [1, 2, {\"a\": null}]}",
 "<think>hidden</think> visible <|im_start|>user<|im_end|> <|endoftext|>", "<tool_call>x</tool_call><|fim_prefix|>", "<|im_start|", "< |im_start|>", "<<|im_start|>>",
 "non breaking em　ideographic line para\u0085nel", "zero​width‍joiner﻿bom", "combining áèôüñ ç ą́ q̣̇ q̣̇",
 "Å ngström Å Ω K", "ｆｕｌｌｗｉｄｔｈ　ＴＥＸＴ", "ﬁ ﬂ ligatures ﬀ", "Ḍ̇ Ḍ̇ Ḍ̇", "̈́ क़ ཱི ⫝̸", "control \x01\x02\x7f chars", "quote \" backslash \\ slash /",
 "It's 5 o'clock; \"quoted\", 'single', `back`.", "A man says: \"Hello, how are you?\" [laughs] (whispering) -- then... silence", "word" * 50, "long " * 300, "a" * 1000, "🙂" * 40,
]
rng = random.Random(7)
pool = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") + list("     \n\t\r.,;:!?'\"-_()[]{}<>|/\\@#$%^&*+=~`") + list("ăâîșțĂÂÎȘȚéèêëüöäßñçøåæœ") + list("你好世界測試日本語カタカナ한국어") + list("абвгдежзийклмнопрстуфхцчшщъыьэюяЁ") + list("̧̣́̂̆̇̈") + list("😀👍🇷🇴½²٣  　") + ["<|im_end|>", "<think>", "<Figure 1>", "'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'LL"]
for i in range(6000):
    n = rng.choice([1, 2, 3, 5, 8, 13, 21, 34, 55, 89])
    texts.append("".join(rng.choice(pool) for _ in range(n)))
words = "the of a man woman says softly while rain falls on tin roof piano music crowd cheers dog barks café naïve it's don't we'll 3.5 100% C++ co-op e-mail U.S.A. Mr. O'Neil".split()
for i in range(2000):
    n = rng.randint(1, 40); sep = rng.choice([" ", " ", " ", "  ", "\n", ", ", ". "])
    texts.append(sep.join(rng.choice(words) for _ in range(n)))
out = []
for s in texts:
    ids = [tok for tok, _ in sd.tokenize_with_weights(s)[0]]
    out.append({"text": s, "ids": ids})
figs = []
for s in texts[:200]:
    for k in (1, 2, 10):
        tgt = "<Figure %d>" % k
        if tgt in s: figs.append({"text": s, "target": tgt, "idx": t.token_indices(s, tgt)})
json.dump({"cases": out, "figures": figs, "cjk": [[ord(a), ord(b)] for a, b in __import__("re").findall(r"(.)-(.)", magi2._CJK[2:-2])]}, open(sys.argv[3], "w"))
print(len(out), "cases", len(figs), "figure cases", "cjk ranges", [[hex(ord(a)), hex(ord(b))] for a, b in __import__("re").findall(r"(.)-(.)", magi2._CJK[2:-2])])
