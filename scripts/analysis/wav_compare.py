# Objective side-by-side of two WAVs (no listening): level, peak, spectral balance in octave bands, long-term spectrum correlation.
# usage: wav_compare.py a.wav b.wav
import sys, wave, numpy as np
def rd(p):
    with wave.open(p, "rb") as f: n = f.getnframes(); sr = f.getframerate(); ch = f.getnchannels(); x = np.frombuffer(f.readframes(n), dtype="<i2").reshape(-1, ch).astype(np.float64) / 32768
    return x.mean(1), sr
def spec(x, sr, n=4096):
    w = np.hanning(n); fr = [np.abs(np.fft.rfft(x[i:i + n] * w)) ** 2 for i in range(0, len(x) - n, n // 2)]; return np.mean(fr, 0), np.fft.rfftfreq(n, 1 / sr)
out = []
for p in sys.argv[1:3]:
    x, sr = rd(p); P, f = spec(x, sr); bands = [(62.5 * 2 ** i, 125 * 2 ** i) for i in range(8)]
    db = [10 * np.log10(P[(f >= lo) & (f < hi)].sum() + 1e-20) for lo, hi in bands]; out.append((p, x, P, db))
    print(f"{p.split('/')[-1]:44s} rms {np.sqrt((x**2).mean()):.4f} peak {np.abs(x).max():.3f} | octave bands 62Hz..16kHz dB: " + " ".join(f"{d - max(db):6.1f}" for d in db))
a, b = out; la, lb = np.log10(a[2] + 1e-12), np.log10(b[2] + 1e-12)
print("long-term log-spectrum correlation: %.3f ; mean |band difference| %.1f dB" % (np.corrcoef(la, lb)[0, 1], np.mean(np.abs(np.array(a[3]) - np.array(b[3])))))
