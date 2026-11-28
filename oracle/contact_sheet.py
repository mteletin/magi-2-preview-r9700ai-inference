# Contact sheet of an MP4: N evenly spaced frames in one PNG row (to eyeball a clip without a player).
# usage: contact_sheet.py <in.mp4> <out.png> [frames=5] [frame_width=384]
import sys, av, numpy as np
from PIL import Image
src, dst = sys.argv[1:3]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 5; fw = int(sys.argv[4]) if len(sys.argv) > 4 else 384
frames = [f.to_ndarray(format="rgb24") for f in av.open(src).decode(video=0)]
idx = np.linspace(0, len(frames) - 1, n).round().astype(int); h, w = frames[0].shape[:2]; fh = round(h * fw / w)
sheet = Image.new("RGB", (fw * n, fh))
for i, k in enumerate(idx): sheet.paste(Image.fromarray(frames[k]).resize((fw, fh), Image.LANCZOS), (i * fw, 0))
sheet.save(dst); print(f"{len(frames)} frames {w}x{h} -> {dst}")
