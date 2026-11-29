# Test files for the native image decoders (engine/ref/include/mref/{png,jpeg,imgfile}.hpp) with the pixels Pillow delivers for
# each: the fork's LoadImage path = Image.open -> ImageOps.exif_transpose -> convert("RGB").
# usage: oracle_image_files.py <out dir> [<real image> ...]
# Writes <out dir>/files/* (to be decoded), <out dir>/bad/* (must be refused) and <out dir>/expected.safetensors (name -> [H][W][3] u8).
# JPEG: Pillow / libjpeg-turbo encodes the common layouts (4:4:4, 4:2:2, 4:2:0, grey, CMYK, RGB without colour transform; baseline,
# optimised, progressive; restart intervals; qualities 1..100; EXIF and XMP orientation). Layouts Pillow cannot write (4:4:0, 4:1:1,
# 4:1:0, luma coarser than chroma, one scan per component, 16-bit quantisation tables, YCCK, no JFIF marker, fill bytes) come from
# the small baseline encoder below. PNG: the writer below covers every colour type x bit depth x filter x interlacing; Pillow adds
# its own files (palette with transparency, RGBA, optimised).
# One deliberate difference from Pillow is built into the expectation: 16-bit grey PNG keeps the high byte (Pillow clips to 255).
import io, os, struct, sys, zlib
import numpy as np
from PIL import Image, ImageOps
from safetensors.numpy import save_file
out = sys.argv[1]; os.makedirs(out + "/files", exist_ok=True); os.makedirs(out + "/bad", exist_ok=True)
rng = np.random.default_rng(7)
def synth(w, h, kind=0):
    y, x = np.mgrid[0:h, 0:w]; a = np.zeros((h, w, 3), np.float64)
    a[..., 0] = 127.5 + 127.5 * np.sin(x * 0.31 + y * 0.07); a[..., 1] = x * 255.0 / max(1, w - 1); a[..., 2] = 255.0 * (((x // 5) + (y // 3)) % 2)
    if kind == 1: a = rng.integers(0, 2, a.shape) * 255.0          # saturated noise: the hardest case for clamping
    elif kind == 2: a = a * 0 + np.array([200.0, 30.0, 90.0])     # flat colour
    else: a += rng.normal(0, 25, a.shape)
    return np.clip(a, 0, 255).round().astype(np.uint8)
expected = {}; notes = []
def expect(name):
    im = Image.open(out + "/files/" + name); im = ImageOps.exif_transpose(im)
    if im.mode == "I;16": a = (np.asarray(im) >> 8).astype(np.uint8); a = np.stack([a, a, a], -1); notes.append(name)
    else:
        if im.mode == "I": im = im.point(lambda i: i * (1 / 255))
        a = np.asarray(im.convert("RGB")).copy()
    expected[name] = a
def put(name, data, bad=False):
    if data is None: return
    open(out + ("/bad/" if bad else "/files/") + name, "wb").write(data)
    if not bad:
        try: expect(name)
        except Exception as e: os.remove(out + "/files/" + name); print("  Pillow cannot read %s (%s: %s), dropped" % (name, type(e).__name__, e))
def pil_bytes(im, fmt, **kw):
    b = io.BytesIO()
    try: im.save(b, format=fmt, **kw)
    except Exception as e: print("  Pillow cannot write %s %s (%s: %s)" % (fmt, kw, type(e).__name__, e)); return None
    return b.getvalue()

# ---------------------------------------------------------------- JPEG through Pillow
sizes = [(1, 1), (2, 2), (3, 3), (5, 2), (7, 5), (8, 8), (16, 16), (17, 33), (33, 17), (250, 131), (640, 427)]
n = 0
for (w, h) in sizes:
    for kind in ((0, 1, 2) if w * h < 40000 else (0, 1)):
        a = synth(w, h, kind); im = Image.fromarray(a)
        for sub in (0, 1, 2):
            for q in ((1, 30, 75, 95, 100) if w * h < 40000 else (75, 95)):
                for prog in (False, True):
                    put("p_%dx%d_k%d_s%d_q%d_%s.jpg" % (w, h, kind, sub, q, "prog" if prog else "base"), pil_bytes(im, "JPEG", quality=q, subsampling=sub, progressive=prog, optimize=(q % 2 == 1))); n += 1
        put("p_%dx%d_k%d_grey.jpg" % (w, h, kind), pil_bytes(im.convert("L"), "JPEG", quality=85)); put("p_%dx%d_k%d_grey_prog.jpg" % (w, h, kind), pil_bytes(im.convert("L"), "JPEG", quality=85, progressive=True))
        put("p_%dx%d_k%d_cmyk.jpg" % (w, h, kind), pil_bytes(im.convert("CMYK"), "JPEG", quality=90)); put("p_%dx%d_k%d_rgb.jpg" % (w, h, kind), pil_bytes(im, "JPEG", quality=90, keep_rgb=True))
        for rb in (1, 3): put("p_%dx%d_k%d_rst%d.jpg" % (w, h, kind, rb), pil_bytes(im, "JPEG", quality=80, subsampling=2, restart_marker_blocks=rb)); put("p_%dx%d_k%d_rst%d_prog.jpg" % (w, h, kind, rb), pil_bytes(im, "JPEG", quality=80, subsampling=1, restart_marker_blocks=rb, progressive=True))
        put("p_%dx%d_k%d_rstrow.jpg" % (w, h, kind), pil_bytes(im, "JPEG", quality=80, subsampling=0, restart_marker_rows=1))
a = synth(61, 37); im = Image.fromarray(a)
for o in range(1, 9):
    ex = Image.Exif(); ex[0x0112] = o; put("orient_exif_%d.jpg" % o, pil_bytes(im, "JPEG", quality=90, exif=ex.tobytes()))
    put("orient_xmp_%d.jpg" % o, pil_bytes(im, "JPEG", quality=90, xmp=('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF><rdf:Description tiff:Orientation="%d"/></rdf:RDF></x:xmpmeta>' % o).encode()))
    put("orient_exif_%d.png" % o, pil_bytes(im, "PNG", exif=ex.tobytes()))
for p in sys.argv[2:]:
    real = Image.open(p).convert("RGB"); base = os.path.splitext(os.path.basename(p))[0]
    for sub in (0, 1, 2):
        for prog in (False, True): put("real_%s_s%d_%s.jpg" % (base, sub, "prog" if prog else "base"), pil_bytes(real, "JPEG", quality=92, subsampling=sub, progressive=prog))
    put("real_%s.png" % base, open(p, "rb").read()); put("real_%s_opt.png" % base, pil_bytes(real, "PNG", optimize=True)); put("real_%s_l0.png" % base, pil_bytes(real, "PNG", compress_level=0))
    put("real_%s_p.png" % base, pil_bytes(real.convert("P", palette=Image.Palette.ADAPTIVE, colors=200), "PNG")); put("real_%s_rgba.png" % base, pil_bytes(real.convert("RGBA"), "PNG"))

# ---------------------------------------------------------------- JPEG through a small baseline encoder (layouts Pillow cannot write)
ZZ = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63]
DC_BITS = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]; DC_VAL = list(range(12))
AC_BITS = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d]
AC_VAL = [0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa]
def codes(bits, vals):
    t = {}; code = 0; k = 0
    for l in range(1, 17):
        for _ in range(bits[l - 1]): t[vals[k]] = (code, l); code += 1; k += 1
        code <<= 1
    return t
DCT = codes(DC_BITS, DC_VAL); ACT = codes(AC_BITS, AC_VAL)
CM = np.array([[(np.sqrt(1 / 8) if u == 0 else np.sqrt(2 / 8)) * np.cos((2 * x + 1) * u * np.pi / 16) for x in range(8)] for u in range(8)])
class BW:
    def __init__(s): s.b = bytearray(); s.acc = 0; s.n = 0
    def put(s, v, l):
        s.acc = (s.acc << l) | (v & ((1 << l) - 1)); s.n += l
        while s.n >= 8:
            byte = (s.acc >> (s.n - 8)) & 255; s.b.append(byte); s.n -= 8; s.acc &= (1 << s.n) - 1
            if byte == 255: s.b.append(0)
    def flush(s):
        if s.n: s.put((1 << (8 - s.n)) - 1, 8 - s.n)
def seg(m, d): return bytes([0xFF, m]) + struct.pack(">H", len(d) + 2) + bytes(d)
def mini_jpeg(planes, W, H, comps, q=4, jfif=True, adobe=None, interleaved=True, restart=0, q16=False, fill=False):
    # planes: full-resolution [H][W] float arrays, one per component; comps: (id, h, v)
    hmax = max(c[1] for c in comps); vmax = max(c[2] for c in comps); mx = -(-W // (8 * hmax)); my = -(-H // (8 * vmax)); qt = np.full(64, q, np.int64); qt[0] = max(1, q // 2)
    blocks = []
    for (cid, h, v), pl in zip(comps, planes):
        fx, fy = hmax // h, vmax // v; dw, dh = -(-W * h // hmax), -(-H * v // vmax)
        full = np.pad(pl, ((0, dh * fy - H), (0, dw * fx - W)), mode="edge"); small = full.reshape(dh, fy, dw, fx).mean(axis=(1, 3))
        bw, bh = mx * h, my * v; small = np.pad(small, ((0, bh * 8 - dh), (0, bw * 8 - dw)), mode="edge")
        co = np.zeros((bh, bw, 64), np.int64)
        for by in range(bh):
            for bx in range(bw):
                d = CM @ (small[by * 8:by * 8 + 8, bx * 8:bx * 8 + 8] - 128.0) @ CM.T; co[by, bx] = np.clip(np.round(d.reshape(64)[ZZ] / qt), -1023, 1023)
        blocks.append((co, -(-dw // 8), -(-dh // 8)))
    o = bytearray(b"\xff\xd8")
    if jfif: o += seg(0xE0, b"JFIF\0\1\1\0\0\1\0\1\0\0")
    if adobe is not None: o += seg(0xEE, b"Adobe\0\x64\0\0\0\0" + bytes([adobe]))
    o += seg(0xFE, b"made by oracle_image_files.py")
    o += seg(0xDB, (bytes([0x10]) + b"".join(struct.pack(">H", int(x)) for x in qt)) if q16 else (bytes([0]) + bytes(int(x) for x in qt)))
    o += seg(0xC0, bytes([8]) + struct.pack(">HH", H, W) + bytes([len(comps)]) + b"".join(bytes([c[0], (c[1] << 4) | c[2], 0]) for c in comps))
    o += seg(0xC4, bytes([0x00]) + bytes(DC_BITS) + bytes(DC_VAL) + bytes([0x10]) + bytes(AC_BITS) + bytes(AC_VAL))
    if restart: o += seg(0xDD, struct.pack(">H", restart))
    def enc_block(bw_, co, pred):
        diff = int(co[0]) - pred; s = abs(diff).bit_length(); c, l = DCT[s]; bw_.put(c, l)
        if s: bw_.put(diff if diff >= 0 else diff + (1 << s) - 1, s)
        run = 0
        for k in range(1, 64):
            v = int(co[k])
            if v == 0: run += 1; continue
            while run > 15: c, l = ACT[0xF0]; bw_.put(c, l); run -= 16
            s = abs(v).bit_length(); c, l = ACT[(run << 4) | s]; bw_.put(c, l); bw_.put(v if v >= 0 else v + (1 << s) - 1, s); run = 0
        if run: c, l = ACT[0]; bw_.put(c, l)
        return int(co[0])
    def scan(ids):
        nonlocal o
        o += seg(0xDA, bytes([len(ids)]) + b"".join(bytes([comps[i][0], 0x00]) for i in ids) + bytes([0, 63, 0])); bw_ = BW(); pred = [0] * len(comps); cnt = 0; rst = 0
        if len(ids) == 1: i = ids[0]; co, nbw, nbh = blocks[i]; units = [[(i, by, bx)] for by in range(nbh) for bx in range(nbw)]
        else: units = [[(i, yy * comps[i][2] + v, xx * comps[i][1] + h) for i in ids for v in range(comps[i][2]) for h in range(comps[i][1])] for yy in range(my) for xx in range(mx)]
        for u in units:
            if restart and cnt == restart:
                bw_.flush(); o += bw_.b; o += (b"\xff\xff" if fill else b"") + bytes([0xFF, 0xD0 + rst]); rst = (rst + 1) & 7; bw_ = BW(); pred = [0] * len(comps); cnt = 0
            for (i, by, bx) in u: pred[i] = enc_block(bw_, blocks[i][0][by, bx], pred[i])
            cnt += 1
        bw_.flush(); o += bw_.b
    if interleaved: scan(list(range(len(comps))))
    else:
        for i in range(len(comps)): scan([i])
    o += (b"\xff\xff\xff" if fill else b"") + b"\xff\xd9"; return bytes(o)
def ycc(a):
    r, g, b = [a[..., i].astype(np.float64) for i in range(3)]
    return [0.299 * r + 0.587 * g + 0.114 * b, -0.168736 * r - 0.331264 * g + 0.5 * b + 128, 0.5 * r - 0.418688 * g - 0.081312 * b + 128]
layouts = {"444": [(1, 1, 1), (2, 1, 1), (3, 1, 1)], "422": [(1, 2, 1), (2, 1, 1), (3, 1, 1)], "420": [(1, 2, 2), (2, 1, 1), (3, 1, 1)], "440": [(1, 1, 2), (2, 1, 1), (3, 1, 1)], "411": [(1, 4, 1), (2, 1, 1), (3, 1, 1)],
           "410": [(1, 4, 2), (2, 1, 1), (3, 1, 1)], "441": [(1, 1, 4), (2, 1, 1), (3, 1, 1)], "chroma_big": [(1, 1, 1), (2, 2, 2), (3, 2, 2)], "mixed": [(1, 2, 2), (2, 2, 1), (3, 1, 2)], "3x": [(1, 3, 1), (2, 1, 1), (3, 1, 1)], "cb_only": [(1, 2, 2), (2, 1, 1), (3, 2, 2)]}
for (w, h) in [(1, 1), (3, 2), (5, 9), (17, 19), (32, 16), (41, 35), (64, 48)]:
    for kind in (0, 1):
        a = synth(w, h, kind); P = ycc(a)
        for name, comps in layouts.items():
            for q in (1, 6, 40):
                put("m_%dx%d_k%d_%s_q%d.jpg" % (w, h, kind, name, q), mini_jpeg(P, w, h, comps, q=q))
            put("m_%dx%d_k%d_%s_sep.jpg" % (w, h, kind, name), mini_jpeg(P, w, h, comps, q=3, interleaved=False))
            put("m_%dx%d_k%d_%s_rst.jpg" % (w, h, kind, name), mini_jpeg(P, w, h, comps, q=3, restart=2, fill=True))
            put("m_%dx%d_k%d_%s_seprst.jpg" % (w, h, kind, name), mini_jpeg(P, w, h, comps, q=5, interleaved=False, restart=3))
        put("m_%dx%d_k%d_q16.jpg" % (w, h, kind), mini_jpeg(P, w, h, layouts["420"], q=300, q16=True))
        put("m_%dx%d_k%d_nojfif.jpg" % (w, h, kind), mini_jpeg(P, w, h, layouts["420"], q=4, jfif=False))
        put("m_%dx%d_k%d_ids_rgb.jpg" % (w, h, kind), mini_jpeg([a[..., i].astype(np.float64) for i in range(3)], w, h, [(82, 1, 1), (71, 1, 1), (66, 1, 1)], q=2, jfif=False))
        put("m_%dx%d_k%d_ids_odd.jpg" % (w, h, kind), mini_jpeg(P, w, h, [(7, 2, 1), (9, 1, 1), (4, 1, 1)], q=2, jfif=False))
        put("m_%dx%d_k%d_adobe0.jpg" % (w, h, kind), mini_jpeg([a[..., i].astype(np.float64) for i in range(3)], w, h, layouts["444"], q=2, jfif=False, adobe=0))
        put("m_%dx%d_k%d_adobe1.jpg" % (w, h, kind), mini_jpeg(P, w, h, layouts["422"], q=2, jfif=False, adobe=1))
        put("m_%dx%d_k%d_jfif_adobe0.jpg" % (w, h, kind), mini_jpeg(P, w, h, layouts["444"], q=2, jfif=True, adobe=0))
        k4 = [(1, 1, 1), (2, 1, 1), (3, 1, 1), (4, 1, 1)]; K = np.full((h, w), 40.0) + a[..., 0] * 0.5
        put("m_%dx%d_k%d_ycck.jpg" % (w, h, kind), mini_jpeg(P + [K], w, h, k4, q=2, jfif=False, adobe=2)); put("m_%dx%d_k%d_cmyk_adobe0.jpg" % (w, h, kind), mini_jpeg([a[..., i].astype(np.float64) for i in range(3)] + [K], w, h, k4, q=2, jfif=False, adobe=0))
        put("m_%dx%d_k%d_cmyk_plain.jpg" % (w, h, kind), mini_jpeg([a[..., i].astype(np.float64) for i in range(3)] + [K], w, h, [(1, 2, 2), (2, 1, 1), (3, 1, 1), (4, 2, 2)], q=2, jfif=False))
        put("m_%dx%d_k%d_grey_sub.jpg" % (w, h, kind), mini_jpeg(P[:1], w, h, [(1, 2, 2)], q=2))

# ---------------------------------------------------------------- PNG through our own writer
def chunk(t, d): return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
def filt(rows, bpp, mode, seed):
    r = np.random.default_rng(seed); outb = bytearray(); prev = np.zeros(rows.shape[1], np.int64)
    for y in range(rows.shape[0]):
        cur = rows[y].astype(np.int64); left = np.concatenate([np.zeros(bpp, np.int64), cur[:-bpp]]) if len(cur) > bpp else np.zeros(len(cur), np.int64); ul = np.concatenate([np.zeros(bpp, np.int64), prev[:-bpp]]) if len(cur) > bpp else np.zeros(len(cur), np.int64)
        t = mode if mode != "mix" else int(r.integers(0, 5))
        if t == 0: f = cur
        elif t == 1: f = cur - left
        elif t == 2: f = cur - prev
        elif t == 3: f = cur - ((left + prev) >> 1)
        else:
            p = left + prev - ul; pa, pb, pc = abs(p - left), abs(p - prev), abs(p - ul); pred = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, prev, ul)); f = cur - pred
        outb.append(t); outb += bytes((f & 255).astype(np.uint8)); prev = cur
    return bytes(outb)
def pack(sm, depth):   # sm [h][w][ch] ints -> rows of bytes
    h, w, ch = sm.shape
    if depth == 8: return sm.reshape(h, w * ch).astype(np.uint8)
    if depth == 16: return np.stack([sm >> 8, sm & 255], -1).reshape(h, w * ch * 2).astype(np.uint8)
    bits = ((sm.reshape(h, w, 1) >> np.arange(depth - 1, -1, -1)) & 1).reshape(h, w * depth); padw = -(-w * depth // 8) * 8; bits = np.pad(bits, ((0, 0), (0, padw - w * depth))); return np.packbits(bits.astype(np.uint8), axis=1)
def mini_png(sm, depth, ctype, interlace=False, mode=0, palette=None, extra=b"", level=6, split=0, seed=0):
    h, w, ch = sm.shape; bpp = max(1, ch * depth // 8); raw = b""
    passes = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)] if interlace else [(0, 0, 1, 1)]
    for k, (x0, y0, dx, dy) in enumerate(passes):
        sub = sm[y0::dy, x0::dx]
        if sub.shape[0] and sub.shape[1]: raw += filt(pack(sub, depth), bpp, mode, seed + k)
    z = zlib.compress(raw, level); o = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, 1 if interlace else 0)) + chunk(b"gAMA", struct.pack(">I", 45455)) + extra
    if palette is not None: o += chunk(b"PLTE", bytes(palette))
    if split: o += b"".join(chunk(b"IDAT", z[i:i + split]) for i in range(0, len(z), split))
    else: o += chunk(b"IDAT", z)
    return o + chunk(b"tEXt", b"Comment\0made by oracle_image_files.py") + chunk(b"IEND", b"")
combos = [(0, 1), (0, 2), (0, 4), (0, 8), (0, 16), (2, 8), (2, 16), (3, 1), (3, 2), (3, 4), (3, 8), (4, 8), (4, 16), (6, 8), (6, 16)]; CH = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
for (w, h) in [(37, 29), (1, 1), (3, 5), (9, 1), (1, 9), (8, 8), (130, 67)]:
    for (ct, dp) in combos:
        sm = rng.integers(0, 1 << dp, (h, w, CH[ct])); smooth = (np.add.outer(np.arange(h) * 3, np.arange(w) * 5)[..., None] * (np.arange(CH[ct]) + 1)) % (1 << dp)
        pal = None
        if ct == 3: npal = min(1 << dp, 200); pal = rng.integers(0, 256, npal * 3).astype(np.uint8)   # 8-bit indices may point past a 200-entry palette
        for il in (False, True):
            for mode in ((0, 1, 2, 3, 4, "mix") if (w, h) == (37, 29) else ("mix",)):
                put("w_%dx%d_c%d_d%d_%s_f%s.png" % (w, h, ct, dp, "adam7" if il else "plain", mode), mini_png(sm if mode != 4 else smooth, dp, ct, il, mode, pal, seed=w * 131 + h))
a = synth(53, 31); sm = a.astype(np.int64)
for o in range(1, 9):
    tiff = b"II*\0" + struct.pack("<I", 8) + struct.pack("<H", 1) + struct.pack("<HHII", 0x0112, 3, 1, o) + struct.pack("<I", 0)
    put("orient_exif_chunk_%d.png" % o, mini_png(sm, 8, 2, extra=chunk(b"eXIf", tiff)))
    xmp = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:Description><tiff:Orientation>%d</tiff:Orientation></rdf:Description></x:xmpmeta>' % o).encode()
    put("orient_xmp_itxt_%d.png" % o, mini_png(sm, 8, 2, extra=chunk(b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0" + xmp))); put("orient_xmp_itxt_z_%d.png" % o, mini_png(sm, 8, 2, extra=chunk(b"iTXt", b"XML:com.adobe.xmp\0\1\0\0\0" + zlib.compress(xmp))))
    mm = b"MM\0*" + struct.pack(">I", 8) + struct.pack(">H", 1) + struct.pack(">HHIHH", 0x0112, 3, 1, o, 0) + struct.pack(">I", 0); hexs = (b"Exif\0\0" + mm).hex()
    put("orient_raw_profile_%d.png" % o, mini_png(sm, 8, 2, extra=chunk(b"zTXt", b"Raw profile type exif\0\0" + zlib.compress(("\nexif\n%8d\n%s\n" % (len(hexs) // 2, hexs)).encode()))))
put("w_stored.png", mini_png(sm, 8, 2, level=0)); put("w_split.png", mini_png(sm, 8, 2, split=97)); put("w_best.png", mini_png(sm, 8, 2, level=9, mode=4))
big = synth(700, 500); put("w_big_rgb.png", mini_png(big.astype(np.int64), 8, 2, mode="mix")); put("w_big_adam7_16.png", mini_png(big.astype(np.int64) * 257, 16, 2, True, "mix"))
pim = Image.fromarray(synth(120, 80)).convert("P", palette=Image.Palette.ADAPTIVE, colors=17); put("p_palette_trns.png", pil_bytes(pim, "PNG", transparency=3))
rgba = np.dstack([synth(90, 60), rng.integers(0, 256, (60, 90), dtype=np.uint8)]); put("p_rgba.png", pil_bytes(Image.fromarray(rgba, "RGBA"), "PNG")); put("p_la.png", pil_bytes(Image.fromarray(rgba[..., 2:4].copy(), "LA"), "PNG")); put("p_1bit.png", pil_bytes(Image.fromarray(synth(77, 33)).convert("1"), "PNG"))

# ---------------------------------------------------------------- files that must be refused
good_j = pil_bytes(Image.fromarray(synth(200, 150)), "JPEG", quality=85); good_p = pil_bytes(Image.fromarray(synth(200, 150)), "PNG"); gim = Image.fromarray(synth(64, 48))
put("truncated_60.jpg", good_j[:len(good_j) * 6 // 10], bad=True); put("truncated_header.jpg", good_j[:100], bad=True); put("truncated.png", good_p[:len(good_p) * 6 // 10], bad=True)
c = bytearray(good_p); c[len(c) // 2] ^= 0x40; put("corrupt_idat.png", bytes(c), bad=True)
put("garbage.bin", bytes(rng.integers(0, 256, 5000, dtype=np.uint8)), bad=True); put("empty.png", b"", bad=True); put("text.txt", b"this is not an image\n" * 20, bad=True)
for fmt, ext in (("GIF", "gif"), ("BMP", "bmp"), ("WEBP", "webp"), ("TIFF", "tif")): put("other." + ext, pil_bytes(gim, fmt), bad=True)
prog12 = bytearray(good_j); i = prog12.find(b"\xff\xc0"); prog12[i + 4] = 12; put("twelve_bit.jpg", bytes(prog12), bad=True)
ar = bytearray(good_j); ar[i + 1] = 0xC9; put("arithmetic.jpg", bytes(ar), bad=True)
save_file(expected, out + "/expected.safetensors"); nj = sum(k.endswith(".jpg") for k in expected); print("files: %d (%d JPEG, %d PNG), must-refuse: %d; expectation differs from Pillow by design for %d 16-bit grey PNGs" % (len(expected), nj, len(expected) - nj, len(os.listdir(out + "/bad")), len(notes)))
