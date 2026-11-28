# Test vectors for the prompt normalisation port: fork magi2.normalize_prompt on real and synthetic structured prompts.
# usage: prompt_vectors.py <sample_enhanced.json> <out.json>
import copy, json, random, sys
sys.path.insert(0, "/src/fork")
from comfy.cli_args import args
args.cpu = True
from comfy.text_encoders import magi2
from comfy_extras.nodes import nodes_magi2
base = json.load(open(sys.argv[1])); cases = [json.dumps(base), json.dumps(base, indent=2, ensure_ascii=False), "  " + json.dumps(base) + "\n"]
rng = random.Random(3)
def paths(o, p=()):
    out = [p]
    if isinstance(o, dict):
        for k, v in o.items(): out += paths(v, p + (k,))
    elif isinstance(o, list):
        for i, v in enumerate(o): out += paths(v, p + (i,))
    return out
def setp(o, p, val):
    for k in p[:-1]: o = o[k]
    o[p[-1]] = val
def delp(o, p):
    for k in p[:-1]: o = o[k]
    del o[p[-1]]
allp = [p for p in paths(base) if p]
vals = [None, [], {}, "", "   ", 3, 2.5, 1e-7, 1e20, 10.0, True, False, "x  y\n z\t", "tab\tand nbsp em", ["a", "b"], {"k": "v"}, [None], [{}], 0, -0.0, 123456789012345678, "<Figure 1> is the barista", "ünï çødé"]
for i in range(400):
    d = copy.deepcopy(base)
    for _ in range(rng.randint(1, 6)):
        ps = [p for p in paths(d) if p]; p = rng.choice(ps)
        try:
            if rng.random() < 0.35: delp(d, p)
            else: setp(d, p, copy.deepcopy(rng.choice(vals)))
        except Exception: pass
    if rng.random() < 0.3: d["reference_layer"] = rng.choice([["The first frame refers to <Figure 1>"], ["a", "", "  ", "b"], [1, 2.0, None, True], "not a list", []])
    cases.append(json.dumps(d, ensure_ascii=rng.random() < 0.5))
cases += ['{"global_layer": {}}', '{"global_layer": null}', '{"global_layer": {"context": "only context"}}', '{"global_layer": {"description": "only description"}}', '{"other": 1}', '[1, 2, 3]', '[]', '{}', '"just a string"', '42', 'true', 'null',
          'plain text prompt', '{"global_layer": {"context": "a"}} trailing', '{bad json', '{"global_layer": {"context": "dup"}, "global_layer": {"context": "last wins"}}',
          '{"global_layer": {"context": "c", "audio_baseline": {"dialogue": {"speaker_tags": "single"}}}}', '{"global_layer": {"context": 5, "description": 1.50, "aesthetics": {"style": 1e3, "mood_atmosphere": 0.1, "color_scheme": 100000000000000000000}}}',
          '{"global_layer": {"context": "t"}, "dynamic_layer": {"timeline_segments": [{"segment_basic_info": {"timestamp_range": "0-2s"}}, {"audio": {"dialogue_lines": [{"text": "Hi", "speaker": "<subject 1>", "timestamp": "1s"}, {"text": "no speaker"}]}}, 5, {"alive_subjects": [{"subject_id": "<subject 1>", "action": {"primary_action": "waves"}}], "objects": [{"object_id": "<object 1>", "dynamic_state": {"motion_detail": "spins"}}]}]}}']
out = []; crashed = 0
for c in cases:
    try: out.append({"in": c, "out": magi2.normalize_prompt(c), "hint": nodes_magi2.reference_hint(c)})
    except Exception: crashed += 1   # the fork itself raises on some malformed structures (a number where a list is expected)
print("fork raised on", crashed, "cases (skipped)")
json.dump(out, open(sys.argv[2], "w")); print(len(out), "cases;", sum(1 for o in out if o["in"] != o["out"]), "changed")
