// MAGI-2 prompt normalisation: a prompt that is a JSON object with "global_layer" (SandAI's enhancer schema) is flattened
// to the compact text the model was trained on; anything else passes through unchanged. Port of
// SandAI inference/model/qwen35.py json_to_compact_markdown (Apache-2.0), same as the fork's comfy/text_encoders/magi2.py.
// Checked string for string against the fork (tools/prompt_test, vectors from oracle/prompt_vectors.py).
// Known gap: a list or object where the schema expects text is printed JSON-style, not as Python repr.
#pragma once
#include "json.hpp"
#include "qwen_tok.hpp"
#include <charconv>
#include <cmath>
#include <cstdio>

namespace mref {
namespace m2p {
inline std::string py_float(double d) {  // Python repr(float)
  if (std::isnan(d)) return "nan"; if (std::isinf(d)) return d < 0 ? "-inf" : "inf";
  char buf[64]; auto r = std::to_chars(buf, buf + sizeof buf, d, std::chars_format::scientific); std::string s(buf, r.ptr);
  bool neg = s[0] == '-'; if (neg) s.erase(0, 1);
  size_t e = s.find('e'); std::string digits = s.substr(0, e); int exp10 = atoi(s.c_str() + e + 1); digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
  std::string o;
  if (exp10 >= -4 && exp10 < 16) {
    if (exp10 < 0) o = "0." + std::string(-exp10 - 1, '0') + digits;
    else if ((int)digits.size() <= exp10 + 1) o = digits + std::string(exp10 + 1 - digits.size(), '0') + ".0";
    else o = digits.substr(0, exp10 + 1) + "." + digits.substr(exp10 + 1); }
  else { o = digits.substr(0, 1); if (digits.size() > 1) o += "." + digits.substr(1); char eb[16]; snprintf(eb, sizeof eb, "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10)); o += eb; }
  return neg ? "-" + o : o; }
inline std::string py_str(const Js& v);
inline std::string py_repr(const Js& v) {
  if (v.t == Js::Str) { bool dq = v.s.find('\'') != std::string::npos && v.s.find('"') == std::string::npos; char q = dq ? '"' : '\''; std::string o(1, q);
    for (char c : v.s) { if (c == '\\' || c == q) { o += '\\'; o += c; } else if (c == '\n') o += "\\n"; else if (c == '\r') o += "\\r"; else if (c == '\t') o += "\\t"; else o += c; } return o + q; }
  if (v.t == Js::Arr) { std::string o = "["; for (size_t i = 0; i < v.a.size(); ++i) o += (i ? ", " : "") + py_repr(v.a[i]); return o + "]"; }
  if (v.t == Js::Obj) { std::string o = "{"; for (size_t i = 0; i < v.o.size(); ++i) { Js k; k.t = Js::Str; k.s = v.o[i].first; o += (i ? ", " : "") + py_repr(k) + ": " + py_repr(v.o[i].second); } return o + "}"; }
  return py_str(v); }
inline std::string py_str(const Js& v) {  // Python str() of a json.loads value
  switch (v.t) { case Js::Null: return "None"; case Js::Bool: return v.b ? "True" : "False"; case Js::Str: return v.s;
    case Js::Num: { if (!v.is_int()) return py_float(v.num); std::string s = v.s; bool neg = s[0] == '-'; if (neg) s.erase(0, 1); size_t nz = s.find_first_not_of('0'); s = nz == std::string::npos ? "0" : s.substr(nz); return neg && s != "0" ? "-" + s : s; }
    default: return py_repr(v); } }
// Python str.split() + " ".join / str.strip(): Unicode white space
inline std::string collapse_ws(const std::string& s) { auto cp = uni::decode_utf8(s); std::string o; bool pending = false, any = false;
  for (auto c : cp) { if (uni::is_pyspace(c)) { pending = any; continue; } if (pending) { o += ' '; pending = false; } utf8_put(o, c); any = true; } return o; }
inline bool blank(const std::string& s) { for (auto c : uni::decode_utf8(s)) if (!uni::is_pyspace(c)) return false; return true; }
inline std::string rstrip(const std::string& s) { auto cp = uni::decode_utf8(s); while (!cp.empty() && uni::is_pyspace(cp.back())) cp.pop_back(); return uni::encode_utf8(cp); }
inline std::string strip(const std::string& s) { auto cp = uni::decode_utf8(s); size_t a = 0, b = cp.size(); while (a < b && uni::is_pyspace(cp[a])) ++a; while (b > a && uni::is_pyspace(cp[b - 1])) --b; return uni::encode_utf8(std::vector<uint32_t>(cp.begin() + a, cp.begin() + b)); }
inline bool empty_val(const Js& v) { return v.t == Js::Null || (v.t == Js::Arr && v.a.empty()) || (v.t == Js::Obj && v.o.empty()); }
inline Js strip_empty(const Js& v) {
  if (v.t == Js::Obj) { Js r; r.t = Js::Obj; for (auto& kv : v.o) { Js c = strip_empty(kv.second); bool dup = false; for (auto& e : r.o) if (e.first == kv.first) { e.second = c; dup = true; } if (!dup) r.o.emplace_back(kv.first, std::move(c)); }
    r.o.erase(std::remove_if(r.o.begin(), r.o.end(), [](auto& e) { return empty_val(e.second); }), r.o.end()); return r; }
  if (v.t == Js::Arr) { Js r; r.t = Js::Arr; for (auto& e : v.a) if (e.t != Js::Null) r.a.push_back(strip_empty(e)); return r; }
  return v; }
inline std::string one_line(const Js* v) { if (!v || v->t == Js::Null) return ""; return collapse_ws(py_str(*v)); }
inline const Js* get(const Js* o, const char* k) { return o && o->t == Js::Obj ? o->find(k) : nullptr; }
inline const Js* as_dict(const Js* v) { return v && v->t == Js::Obj ? v : nullptr; }
inline std::string join(const std::vector<std::string>& v, const char* sep) { std::string o; for (size_t i = 0; i < v.size(); ++i) o += (i ? sep : "") + v[i]; return o; }
inline std::vector<std::string> nonempty(std::initializer_list<std::string> l) { std::vector<std::string> v; for (auto& s : l) if (!s.empty()) v.push_back(s); return v; }
template <class F> inline void each_dict(const Js* list, F f) { if (list && list->t == Js::Arr) for (auto& e : list->a) if (e.t == Js::Obj) f(&e); }

inline std::string compact_markdown(const Js& parsed, const std::string& raw) {
  Js obj = strip_empty(parsed); if (obj.t != Js::Obj || !obj.find("global_layer")) return raw;
  const Js* gl = as_dict(obj.find("global_layer")); const Js* dl = as_dict(obj.find("dynamic_layer")); const Js* refl = obj.find("reference_layer");
  std::vector<std::string> lines;
  { std::string context = one_line(get(gl, "context")), description = one_line(get(gl, "description"));
    if (!context.empty() || !description.empty()) { lines.push_back(context.empty() ? "context" : "context: " + context); if (!description.empty()) lines.push_back(description); } }
  { const Js* ae = as_dict(get(gl, "aesthetics")); std::vector<std::string> parts; const char* lk[3][2] = {{"style", "style"}, {"mood", "mood_atmosphere"}, {"color", "color_scheme"}};
    for (auto& p : lk) { std::string v = one_line(get(ae, p[1])); if (!v.empty()) parts.push_back(std::string(p[0]) + "=" + v); }
    if (!parts.empty()) lines.push_back("aesthetics: " + join(parts, "; ")); }
  { const Js* au = as_dict(get(gl, "audio_baseline")); const Js* dg = as_dict(get(au, "dialogue")); std::vector<std::string> parts;
    std::string language = one_line(get(dg, "language")), ambience = one_line(get(au, "ambience")); const Js* sp = get(dg, "speaker_tags"); std::vector<std::string> tags;
    if (sp && sp->t != Js::Null) { if (sp->t == Js::Arr) for (auto& e : sp->a) tags.push_back(one_line(&e)); else tags.push_back(one_line(sp)); }
    if (!language.empty()) parts.push_back("language=" + language); if (!tags.empty()) parts.push_back("speakers=" + join(tags, ",")); if (!ambience.empty()) parts.push_back("ambience=" + ambience);
    if (!parts.empty()) lines.push_back("audio: " + join(parts, "; ")); }
  if (const Js* subs = get(gl, "alive_subjects_static"); subs && subs->t == Js::Arr && !subs->a.empty()) { lines.push_back("subjects:");
    each_dict(subs, [&](const Js* s) { const Js* va = as_dict(get(s, "visual_attributes")); std::vector<std::string> attrs;
      for (const char* k : {"gender", "age_group", "ethnicity", "clothing", "appearance_details"}) { const Js* v = get(va, k); if (!v || empty_val(*v)) continue; std::string t = one_line(v); if (!t.empty()) attrs.push_back(std::string(k) + "=" + t); }
      std::string row = " - " + join(nonempty({one_line(get(s, "subject_id")), one_line(get(s, "description"))}), " | ");
      std::string extra = join(nonempty({one_line(get(s, "position")), one_line(get(s, "orientation"))}), "; ");
      if (!extra.empty()) row += " (" + extra + ")"; if (!attrs.empty()) row += " :: " + join(attrs, "; "); lines.push_back(row); }); }
  if (const Js* objs = get(gl, "objects_static"); objs && objs->t == Js::Arr && !objs->a.empty()) { lines.push_back("objects:");
    each_dict(objs, [&](const Js* it) { std::string row = " - " + join(nonempty({one_line(get(it, "object_id")), one_line(get(it, "description"))}), " | ");
      std::string details = join(nonempty({one_line(get(it, "shape_and_color")), one_line(get(it, "position"))}), "; "); if (!details.empty()) row += " :: " + details; lines.push_back(row); }); }
  if (const Js* segs = get(dl, "timeline_segments"); segs && segs->t == Js::Arr && !segs->a.empty()) { lines.push_back("timeline:");
    each_dict(segs, [&](const Js* seg) { const Js* basic = as_dict(get(seg, "segment_basic_info")); std::string ts = one_line(get(basic, "timestamp_range")), desc = one_line(get(basic, "segment_description"));
      std::string head = ts.empty() ? " -" : " - " + ts; if (!desc.empty()) head += " " + desc; lines.push_back(rstrip(head));
      each_dict(get(as_dict(get(seg, "audio")), "dialogue_lines"), [&](const Js* d) { std::string speaker = one_line(get(d, "speaker")), text = one_line(get(d, "text")), stamp = one_line(get(d, "timestamp"));
        if (!text.empty()) { std::string e = (speaker.empty() ? "   - dialogue: " : "   - dialogue " + speaker + ": ") + text; if (!stamp.empty()) e += " (" + stamp + ")"; lines.push_back(e); } });
      each_dict(get(seg, "alive_subjects"), [&](const Js* al) { const Js* act = as_dict(get(al, "action"));
        auto parts = nonempty({one_line(get(act, "primary_action")), one_line(get(act, "interaction")), one_line(get(act, "facial_expression"))});
        if (!parts.empty()) lines.push_back("   - action " + one_line(get(al, "subject_id")) + ": " + join(parts, "; ")); });
      each_dict(get(seg, "objects"), [&](const Js* it) { const Js* st = as_dict(get(it, "dynamic_state")); auto parts = nonempty({one_line(get(st, "state_change")), one_line(get(st, "motion_detail"))});
        if (!parts.empty()) lines.push_back("   - objects " + one_line(get(it, "object_id")) + ": " + join(parts, "; ")); }); }); }
  if (refl && refl->t == Js::Arr) for (auto& e : refl->a) { std::string s = py_str(e); if (!blank(s)) lines.push_back(s); }
  std::vector<std::string> keep; for (auto& l : lines) if (!blank(l)) keep.push_back(l);
  return join(keep, "\n"); }
// Python json.dumps(obj, ensure_ascii=False) with default separators
inline std::string dumps(const Js& v) {
  switch (v.t) { case Js::Null: return "null"; case Js::Bool: return v.b ? "true" : "false"; case Js::Num: return py_str(v);
    case Js::Str: { std::string o = "\""; for (unsigned char c : v.s) { switch (c) { case '"': o += "\\\""; break; case '\\': o += "\\\\"; break; case '\n': o += "\\n"; break; case '\r': o += "\\r"; break; case '\t': o += "\\t"; break; case '\b': o += "\\b"; break; case '\f': o += "\\f"; break;
          default: if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; } else o += (char)c; } } return o + "\""; }
    case Js::Arr: { std::string o = "["; for (size_t i = 0; i < v.a.size(); ++i) o += (i ? ", " : "") + dumps(v.a[i]); return o + "]"; }
    default: { std::string o = "{"; std::vector<std::pair<std::string, const Js*>> items;   // Python dict: first position, last value
      for (auto& kv : v.o) { bool dup = false; for (auto& it : items) if (it.first == kv.first) { it.second = &kv.second; dup = true; } if (!dup) items.emplace_back(kv.first, &kv.second); }
      for (size_t i = 0; i < items.size(); ++i) { Js k; k.t = Js::Str; k.s = items[i].first; o += (i ? ", " : "") + dumps(k) + ": " + dumps(*items[i].second); } return o + "}"; } } }
}  // namespace m2p

// SandAI's reference hint (inference_engine._ensure_figure_tokens, fork nodes_magi2.reference_hint): whenever a job has
// reference images the prompt is pointed at <Figure 1>: as a "reference_layer" field for a JSON-object prompt, otherwise as
// text glued to the end of the prompt (no separator, exactly as the model's own pipeline does it).
inline const char* kReferenceHint = "The first frame refers to <Figure 1>";
inline std::string magi2_reference_hint(const std::string& prompt) {
  try { Js j = parse_js(prompt);
    if (j.t == Js::Obj) { Js hint; hint.t = Js::Arr; Js h; h.t = Js::Str; h.s = kReferenceHint; hint.a.push_back(h); bool have = false;
      for (auto& kv : j.o) if (kv.first == "reference_layer") { kv.second = hint; have = true; } if (!have) j.o.emplace_back("reference_layer", hint);
      return m2p::dumps(j); } } catch (const std::exception&) {}
  return prompt + "reference_layer:" + kReferenceHint; }

// What the text encoder actually tokenises for a user prompt.
inline std::string magi2_normalize_prompt(const std::string& prompt) {
  Js j; try { j = parse_js(m2p::strip(prompt)); } catch (const std::exception&) { return prompt; }
  if (j.t != Js::Obj && j.t != Js::Arr) return prompt;
  return m2p::compact_markdown(j, prompt); }
}  // namespace mref
