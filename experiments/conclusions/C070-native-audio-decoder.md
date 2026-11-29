---
id: C070
title: Native audio decode (Stable Audio Open decoder + Fourier time stretch) on the CPU in fp32: 118 dB below the signal against the production output, the same margin the fork's own GPU and CPU runs have between them; 2.2-2.9 s for 10 s of audio, run while the cards decode the video; the lossy AAC encoder (128 kb/s, about 24 dB waveform SNR) is now by far the largest change the audio goes through
kind: conclusion
basis: experiment (fork's decoder in fp32 on GPU and CPU and scipy as oracles; our CPU code layer by layer; live server; decoded MP4 audio tracks)
status: settled for the decoder; the AAC settings are a question for the operator
date: 2026-11-29
depends_on: C069 C066
---

Code: engine/ref/include/mref/audio_vae.hpp, mref/resample.hpp, engine/ref/tools/adec_validate.cpp, oracle/oracle_audio_decode.py, server: engine/server/magi2d.hip (stage 6) + vae_worker.py (op "mux" with "pcm"), command line: scripts/gpu/decode_native.sh + oracle/mux_rgb.py.
Raw: results/adec_cpu_check.txt, results/server_adec_timings.txt.

## What the audio path is (read from the fork and the checkpoint)
- Latent [64][L], 25 per second. Decoder = the Stable Audio Open VAE decoder ("Oobleck"): conv 64->2048 (k 7), five blocks (Snake, transposed conv with stride 8, 8, 4, 4, 2, three residual units with dilated k-7 convs and Snake activations; 2048->1024->512->256->128->128 channels), Snake, conv 128->2. 2048 samples per latent.
- Weights: stable-audio-open-1.0.safetensors, pretransform.model.decoder.*, 182 fp32 tensors, 312 MB, weight-normalised (weight_g, weight_v; the norm is per output channel for a convolution and per INPUT channel for a transposed one).
- The fork decodes with fp32 weights in fp32 (it reloads the VAE in fp32 for this), then resamples each channel with scipy.signal.resample to 441/512 of the length: the model's audio is laid out at 51.2 kHz and played at 44.1 kHz. 10 s: 512,000 -> 441,000 samples.
- About 6e11 multiply-adds and 9.4e8 sines per 10 s clip.

## Ours
- fp32 on the CPU (audio is the project's priority: no reduced precision; fp32 on these GPUs is slow, C036). Time-major tensors with zero margins; a convolution is one GEMM per block of 96 rows whose shifted row windows are laid side by side in a cache-sized buffer (the first version, one GEMM per tap over the whole sequence, took 6.5 s; this one 2.2 s). Transposed convolution: per output phase r, x[t] . W_r + x[t-1] . W_{r+s}. Snake with an AVX2 sine evaluated in double precision (max error 3e-8 against the library sine).
- Time stretch: the same Fourier method, with our own mixed-radix DFT for any length in double precision.

## Checks (audio latent of the 100-step barista clip, 250 latents)
| check | result |
|---|---|
| weight normalisation against torch's effective weights (4 layers incl. the transposed one) | within 1.4e-7 |
| every top-level layer against the fork's fp32 CPU run | within 2.0e-6 |
| wave (51.2 kHz layout) against the fork's CPU run / production GPU run | 1.1e-6 / 1.3e-6 relative (the fork's GPU against its CPU: 1.4e-6) |
| resampler alone against scipy on the same input | 2.4e-7 relative |
| whole chain against the production output at 44.1 kHz | 1.3e-6 relative = 118 dB below the signal |

## Speed and place in the job
- Decoder 2.22 s alone on the idle CPU (convolutions 1.80 s = 0.67 TFLOPS, Snake 0.43 s), resampling 0.12 s; 2.4-2.9 s inside the server next to the video decode. The fork's PyTorch decoder takes 1.2 s on a GPU and 7.2 s on this CPU.
- In the server it runs on the CPU in a thread while the cards decode the video, so the decode stage is max(video, audio) + writing the MP4: 3.5 s at 540p (was 3.3 s with the PyTorch audio decode after the video), 18.5 s at 1080p (unchanged). The gain is not time: the audio now goes from latent to PCM in our own fp32 code, and PyTorch is no longer in the decode stage of a job. The side-process only encodes and writes the MP4.

## Noticed on the way: the AAC encoder dominates what happens to the audio
- The MP4s carry AAC-LC at 128 kb/s (FFmpeg's encoder through PyAV with default settings, as the earlier path produced them). Decoding the AAC track of a finished clip and comparing it with the PCM it was made from: 23.5-25.4 dB below the signal, zero lag. Two MP4s of the same latents, one with the PyTorch audio decode and one with ours (inputs 118 dB apart), differ by 23 dB after AAC: the encoder's own quantisation noise, which changes with any tiny change of the input.
- Waveform SNR is not how a perceptual codec should be judged, so this says nothing by itself about audible quality; but it does mean every numerical question about the decoder is five orders of magnitude below the codec. Bitrate and encoder are a setting worth choosing deliberately when the encoders are linked into the binary (video: H.264 High, CRF 23: 1.4 Mb/s at 1080p, 0.45 Mb/s at 540p).
