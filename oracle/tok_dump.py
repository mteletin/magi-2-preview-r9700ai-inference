# Dump the exact tokenizer the fork builds for MAGI-2 (backend json) so our C++ tokenizer can be checked against it.
import json, sys
sys.path.insert(0, "/src/fork")
from comfy.cli_args import args
args.cpu = True
from comfy.text_encoders import magi2
t = magi2.Magi2Tokenizer()
sd = t.sd_tokenizer
bt = sd.tokenizer.backend_tokenizer
open("/out/out/tok/backend.json", "w").write(bt.to_str())
j = json.loads(bt.to_str())
print({k: (v if k in ("normalizer", "pre_tokenizer", "post_processor", "decoder", "truncation", "padding") else type(v).__name__) for k, v in j.items()})
print({k: (v if not isinstance(v, (dict, list)) else len(v)) for k, v in j["model"].items()})
print("added", len(j["added_tokens"]))
for a in j["added_tokens"]: print(a)
print(type(sd.tokenizer).__name__, "pad", sd.pad_token)
import transformers, tokenizers; print(transformers.__version__, tokenizers.__version__)
print(t.tokenize_with_weights("A barista says <Figure 1> hello 你好 café", return_word_ids=True))
print(t.token_indices("A barista says <Figure 1> hello", "<Figure 1>"))
