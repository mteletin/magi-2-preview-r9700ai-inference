#!/bin/bash
# Runs after the CPU 10-step sample finishes: replay mid-trajectory attention dumps on GPU, decode the audio to WAV.
cd /root/magi2
/root/magi2/scripts/gpu/run_gpu.sh bash -c 'cd /root/magi2/engine/hip/attn && ./attn_replay /root/magi2/runs/attn_dump/barista_s05_L*.bin /root/magi2/runs/attn_dump/barista_s09_L*.bin' > results/gpu_attn_replay_s05_s09.txt 2>&1
SA=$(ls /root/huggingface_cache/hub/models--Comfy-Org--stable-audio-open-1.0/snapshots/*/stable-audio-open-1.0.safetensors); TV=$(ls /root/huggingface_cache/hub/models--appmana--MAGI-2-preview-int8/snapshots/*/vae/magi2_turbo_vae.safetensors)
docker run --rm -v /root/magi2/src/fork-master:/src/fork:ro -v /root/huggingface_cache:/root/huggingface_cache:ro -v /root/magi2/oracle:/out -v /root/magi2/runs:/runs -m 60g magi2-oracle /opt/venv/bin/python3 /out/oracle_decode.py /runs/barista_256x144_10steps_fp32.safetensors /runs/barista_256x144_10steps_fp32 $SA $TV --no-video 2>&1 | grep -v -i "warn\|INFO" | tail -3
tail -1 logs/sample_barista_10steps.log; grep -c "INT8" results/gpu_attn_replay_s05_s09.txt
