---
id: C072
title: Reference images without Python: own PNG and JPEG decoders (identical to Pillow on 2,715 test files), Pillow's Lanczos resize bit for bit, and the Wan 2.2 image encoder in fp32 on the CPU (6e-7 to 2e-6 from the fork, 0.9 s for 896x512 against 1.9 s); a job now runs without any Python process
kind: conclusion
basis: experiment (Pillow 12.2.0 / libjpeg-turbo 3.1.4.1 and the fork's fp32 encoder as oracles; test vectors; 1.1 million damaged files under sanitizers; three live server configurations)
status: settled for what was measured; formats other than PNG and JPEG are refused; a minimal run-time image is open
date: 2026-11-29
depends_on: C071 C070 C069 C032 C063
---

Code: engine/ref/include/mref/{image.hpp, wan_enc.hpp, png.hpp, jpeg.hpp, imgfile.hpp}, engine/ref/tools/{refenc_validate.cpp, imgfuzz.cpp}, oracle/{oracle_wan_encode.py, oracle_ref_pixels.py, oracle_image_files.py}, server: engine/server/magi2d.hip (stage 2, /upload/image), scripts/server/{test_reference.py, cmp_latents.py, start.sh}.
Raw: results/refenc_cpu_check.txt, imgfile_check.txt, imgfile_fuzz.txt, server_test_reference_v07.txt, server_ref_native_vs_fork.txt.
Sources read (local copies in docs-cache, hashes in MANIFEST.tsv): Pillow 12.2.0 Resample.c, Image.py, ImageOps.py, Convert.c, Unpack.c, JpegImagePlugin.py, PngImagePlugin.py, JpegDecode.c; libjpeg-turbo 3.1.4.1 jidctint.c, jdsample.c, jdcolor.c, jdmainct.c, jdmaster.c, jdapimin.c, jdhuff.c, jdphuff.c, jdmarker.c; the fork @ b7e50fb comfy/ldm/wan/vae2_2.py, vae.py, comfy/sd.py, comfy_extras/nodes/nodes_magi2.py, comfy/nodes/base_nodes.py (LoadImage).

## What the path is (read from the fork)
- LoadImage: open the file, apply the EXIF orientation (ImageOps.exif_transpose), convert to RGB (alpha dropped).
- reference_pixels: letterbox on white with the long edge = max(clip width, clip height) and the image's aspect, then floor both sides to multiples of 32; both resizes Lanczos. A 16:9 image for an 896x512 clip becomes 896x480 after the floor; a square one 896x896.
- encode_reference: signed pixels rounded to bf16, the Wan 2.2 encoder in fp32, the first latent frame, (mean - latent mean) * (1 / latent std).
- The encoder for ONE frame (checkpoint vae/magi2_wan2.2_vae_fp32.safetensors: 86 encoder tensors, 599 MB fp32): 2x2 patchify to 12 channels; conv 12->160; four stages (160, 320, 640, 640 channels; two residual blocks each; the first three end in a stride-2 convolution); a single-head attention over all positions between two more blocks; RMS + SiLU + conv 640->96; a 1x1 conv whose first 48 outputs are the mean.
- Three facts follow from the single frame and make the video encoder a plain 2D network here:
  1. every causal 3x3x3 convolution sees two zero frames before the image, so only its last temporal slice acts (a third of the stored weights is used);
  2. the temporal convolutions of the two "3D" downsamplings are skipped for the first chunk;
  3. the shortcut of those two stages averages the image with a zero frame placed before it and interleaves the two: output channel 2c is 0, channel 2c + 1 is the 2x2 mean of input channel c.

## Image preparation (mref/image.hpp)
- Pillow's 8-bit resize: two passes (horizontal, then vertical), each rounded to 8 bits; Lanczos-3 stretched by max(1, in / out), coefficients computed in double, normalised, rounded to 22-bit fixed point; sums start at half a level and are clamped.
- Result: 117 of 117 resize cases and 82 of 82 reference_pixels cases identical to Pillow, byte for byte (sources 1x7 to 3000x2000: noise, edges, gradients, saturated blocks; targets 256x144 to 1280x720). Images too elongated to leave 32 pixels on the short side are refused, where the fork raises.

## Encoder (mref/wan_enc.hpp), fp32 on the CPU
- Channel-last maps with a one-pixel zero border; blocks of up to 96 output positions are laid out as rows of a matrix and go through our fp32 GEMM; RMS + SiLU vectorised; the attention is two GEMMs and a softmax.
- Against the fork's fp32 run on the CPU (256x128 input, every stage dumped): encoder input identical; 20 stages within 1.4e-6 relative; the reference latent 6.2e-7. At 896x512: 2.3e-6.
- For scale: the fork's own run on a GPU differs from its CPU run by 1.0e-6.
- Time, 12 cores: 0.89 s at 896x512 (the fork: 1.93 s on the same CPU; 1.8 s as a server stage on a GPU with the side-process), 0.07 s at 256x128. About 0.8 TFLOPS; per-thread scratch buffers that survive between convolutions were worth a third of the time on small maps.
- Why the CPU: the reference is fp32 and the cards' matrix cores are bf16 / INT8; one image is 3.6e11 multiply-adds, under a second, once per job.

## File decoders (mref/png.hpp, jpeg.hpp, imgfile.hpp)
- PNG: own inflate; every colour type and bit depth, all filters, Adam7. JPEG: baseline, extended and progressive Huffman, 8 bit; grey, YCbCr, RGB, CMYK / YCCK; any integer sampling ratios; restart intervals; several scans.
- The JPEG arithmetic is libjpeg-turbo's, so the pixels are the ones Pillow delivers: the accurate integer inverse DCT, triangle ("fancy") upsampling for 2:1 chroma with the edge rows repeated and replication otherwise, 16-bit fixed-point colour tables, its rules for guessing the colour space.
- Test set built by oracle/oracle_image_files.py: 2,301 JPEG files (Pillow-encoded 4:4:4 / 4:2:2 / 4:2:0 / grey / CMYK / RGB, baseline and progressive, qualities 1-100, restart intervals, sizes 1x1 to 640x427; plus a small baseline encoder for what Pillow cannot write: 4:4:0, 4:1:1, 4:1:0, luma coarser than chroma, one scan per component, 16-bit tables, YCCK, no JFIF marker, fill bytes) and 414 PNG files (15 colour type / depth pairs x filters x interlacing, palettes shorter than their indices, stored blocks, split data chunks), with EXIF orientation 1-8 from an EXIF block, an XMP packet and ImageMagick's text chunk.
- Result: 2,301 of 2,301 JPEG and 414 of 414 PNG files identical to Pillow (with the orientation applied); 13 of 13 unusable files refused with a reason (truncated, damaged checksum, arithmetic-coded, 12-bit, GIF / BMP / WebP / TIFF, not an image).
- One deliberate difference: a 16-bit grey PNG keeps its high byte. Pillow clips the 16-bit value to 255 (Convert.c I16_RGB), which turns such an image almost white.
- A behaviour change against our earlier side-process: the EXIF orientation is applied (the fork's LoadImage does it; our vae_worker.py did not, so a phone photo taken upright arrived on its side). The fallback path was changed to match.
- Robustness: the server decodes uploads, so the decoders were run on mutated files under AddressSanitizer + UBSan. The first run found a write past a lookup table for an over-subscribed JPEG Huffman table (fixed). After that 1,120,000 damaged files, half of them with the PNG checksums switched off so that the damage reaches inflate and the filters: no report.
- Speed: three 12-megapixel files (also identical to Pillow): JPEG 4:2:0 0.11 s, progressive 4:4:4 0.22 s, PNG 0.31 s (Pillow: 0.16, 0.29, 0.27 s); the resize to 896 pixels 0.01-0.02 s.

## In the server (magi2d 0.7)
- Stage 2 of a job runs in-process: file -> upright RGB -> letterbox -> latent. 0.1 s for the 256x144 test job against 1.8 s.
- POST /upload/image decodes the file once and answers 400 with the reason when it cannot be used (format, damage, size), instead of failing the job later.
- With the default options no Python process exists: the server runs in the image without the Python stack (scripts/server/start.sh, IMAGE=magi2-dev72) and is ready 23 s after start. vae_worker.py is started only for --ref-encoder torch, --video-decoder torch, --audio-decoder torch or --muxer pyav.

## The integrated path against the fork's (same job on three configurations)
| compared | reference rows the engine received | job latents: video cosine | audio cosine |
|---|---|---|---|
| native vs the fork's encoder on the CPU | 6.3e-7 | 0.79 | 0.93 |
| native vs the fork's encoder on a GPU | 1.0e-6 | 0.72 | 0.86 |
| the fork on a GPU vs the fork on the CPU (no code of ours in the difference) | 1.1e-6 | 0.68 | 0.78 |
| the same configuration after a server restart | 0 | 1.0 | 1.0 |
- The reference latents agree to a millionth; the finished samples do not, and they differ just as much between two runs of the fork's own encoder on different devices. This is the model's trajectory divergence (C032, C063): a difference in the last bits flips expert routing somewhere and the sampler lands on another, equally valid sample. It says nothing against either encoder, and it means a job is reproducible only on the same build and configuration.

## What is left that is not ours in a job
The C and C++ runtime libraries, the OpenMP runtime, the ROCm runtime and driver, x264 and FFmpeg's AAC encoder (static, by decision). Open: formats beyond PNG and JPEG (WebP, HEIC, AVIF are answered with 400; which ones the dispatcher sends has been asked), a minimal run-time image (the 42 GB build image is used to run), own thread pool, static libstdc++.
