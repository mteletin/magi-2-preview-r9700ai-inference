# Save one frame of a video as PNG. usage: extract_frame.py <video> <frame index> <out.png>
import sys, av
c = av.open(sys.argv[1]); n = int(sys.argv[2])
for i, f in enumerate(c.decode(video=0)):
    if i == n: f.to_image().save(sys.argv[3]); print("frame", i, f.width, "x", f.height, "->", sys.argv[3]); break
