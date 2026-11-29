---
id: C071
title: The MP4 is now written by the server itself (own container writer and colour conversion; x264 and FFmpeg's AAC encoder linked statically): no Python in a job's decode stage; this also fixed two defects of the earlier PyAV path (540p clips carried 5 s of video for 10 s of audio; BT.601 colour without tags) and raised the audio to AAC 256 kb/s (50 dB instead of 33 dB from the PCM)
kind: conclusion
basis: experiment (files read back with an independent demuxer and decoder; source frames and PCM as reference; live server) + established fact for player behaviour on untagged colour (FFmpeg wiki and ticket 4978, W3C web-and-tv list 2018, Mozilla bug 1237562, Mux 2020)
status: settled for what was measured; playback was verified with FFmpeg's reader only, not in browsers or phones
date: 2026-11-29
depends_on: C070 C069 C066
---

Code: engine/server/mp4.hpp (MP4 writer), engine/server/encode.hpp (colour conversion, x264 and AAC wrappers), engine/server/mux_cli.cpp + build_mux.sh (command line), scripts/build_codecs.sh (static libraries), scripts/mp4_check.py (verification), engine/server/magi2d.hip (stage 6), scripts/gpu/decode_native.sh.
Raw: results/mp4_native_check.txt.

## Operator decisions (2026-11-29)
"keep the encoders as static libraries"; "AAC 256kb/s, go with removing python".

## What is library code and what is ours
- Library, statically linked: x264 (stable branch tarball, X264_BUILD 165, GPL-2.0-or-later) and FFmpeg 8.1.3 configured with everything disabled except the AAC encoder (libavcodec + libavutil, LGPL-2.1-or-later). No libavformat, libswscale, libswresample. Hashes in SOURCES.md. The server binary therefore contains GPL code (private use on this box).
- Ours: RGB -> YUV 4:2:0 (BT.709, limited range, fixed point, chroma sited as H.264 assumes: [1 2 1]/4 on even columns, midway between rows), and the MP4 file: ftyp, moov before mdat ("fast start"), chunks interleaved per second, composition offsets and an edit list for the B-frame delay, an edit list that removes the AAC encoder's 1024 priming samples, colour written as colr/nclx and in the stream.
- Settings: H.264 High, preset medium, CRF 23 (as before); AAC-LC, 256 kb/s requested (the encoder spends 217-235 kb/s on these clips).

## Checks (scripts/mp4_check.py: PyAV / FFmpeg as an independent reader; barista clip)
| | ours | earlier PyAV path |
|---|---|---|
| 540p: frames, rate, video duration | 125, 12.5 fps, 10.000 s | 125, 25 fps, 5.000 s |
| 1080p: frames, rate, video duration | 249, 25 fps, 9.960 s | 249, 25 fps, 9.960 s |
| audio duration, lag against the source PCM | 10.000 s, 0 samples | 10.000 s, 0 samples |
| decoded audio against the source PCM | 50.2 dB below the signal (AAC ~220 kb/s) | 33.1 dB (AAC 128 kb/s) |
| colour tags | BT.709 primaries / transfer / matrix, limited range | none |
| frames against the source RGB, 540p | 40.1 dB read as BT.709 (as tagged) | 38.8 dB read as BT.601, 36.5 dB read as BT.709 |
| frames against the source RGB, 1080p | 42.4 dB read as BT.709 (as tagged) | 42.4 dB read as BT.601, 38.1 dB read as BT.709 |

## Two defects of the earlier path, found by this check
1. Every 540p MP4 written so far (oracle_decode.py, vae_worker.py, mux_rgb.py: all my PyAV code) has its 125 frames at 25 fps: 5 s of video under 10 s of audio, i.e. double speed. Cause: the stream was created at 25 fps and given a 2/25 time base, which does not change the frame spacing; the frames-per-second value printed by earlier checks was the nominal 25 and I read it as correct. The 1080p clips (249 frames at 25 fps) were right. The clips of the record were re-created from their saved latents with the new writer (runs/*.mp4: barista, piano, news, i2v barista); the fallback paths now create the stream at 25/2 fps.
2. Colour: the earlier path converted RGB with FFmpeg's default BT.601 matrix and wrote no tags. Players guess for untagged H.264, commonly BT.709 for HD and BT.601 for SD (browsers put the limit near 1024x576), so the 1080p clips would be shown with a colour shift (38.1 dB instead of 42.4 dB against the source). The new files are converted with BT.709 and say so.

## Speed
- 540p (125 frames): colour conversion 0.03 s, H.264 0.36 s, AAC 0.24 s; 1080p (249 frames): 0.19 s, 1.28 s, 0.27 s. The PyAV path took 0.7 s and 3.3 s.
- Server, decode stage: 3.7 s at 540p (video 2.5 on the GPUs, audio 2.9 on the CPU in parallel, MP4 0.8), 16.9 s at 1080p (14.1 / 2.8 / 2.6). Refining a finished full-size clip: 192 s.

## What still uses Python
Only the reference-image encoder (jobs with images): Pillow for the file and the Lanczos resize, PyTorch for the Wan 2.2 encoder. The side-process is still started with the server for that; the earlier decode and mux operations remain in it as fallbacks (--video-decoder torch, --audio-decoder torch, --muxer pyav).
