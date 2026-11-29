# side-by-side crops: 540p clip (upscaled with Lanczos) vs the refined 1080p clip; preview frame k <-> refined frame 2k
import sys, av
from PIL import Image
lo, hi, out, k = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); cx, cy = float(sys.argv[5]), float(sys.argv[6])
def frame(p, n):
    for i, f in enumerate(av.open(p).decode(video=0)):
        if i == n: return f.to_image()
a, b = frame(lo, k), frame(hi, 2 * k); au = a.resize(b.size, Image.LANCZOS); W, H = b.size
cw, ch = 640, 544; x0, y0 = int(cx * W - cw / 2), int(cy * H - ch / 2); x0 = max(0, min(W - cw, x0)); y0 = max(0, min(H - ch, y0))
sheet = Image.new("RGB", (cw * 2 + 8, ch), (255, 255, 255)); sheet.paste(au.crop((x0, y0, x0 + cw, y0 + ch)), (0, 0)); sheet.paste(b.crop((x0, y0, x0 + cw, y0 + ch)), (cw + 8, 0)); sheet.save(out); print("crop", x0, y0, "->", out)
