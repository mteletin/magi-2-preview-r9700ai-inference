#!/bin/bash
# Build the two encoders the server links statically (operator decision 2026-11-29: the H.264 and AAC encoders stay library code):
#   x264 (H.264 encoder, GPL-2.0-or-later)                      -> third_party/codecs/lib/libx264.a
#   FFmpeg's native AAC encoder (libavcodec + libavutil, LGPL)   -> third_party/codecs/lib/libavcodec.a, libavutil.a
# FFmpeg is configured with everything disabled except that one encoder: no demuxers, muxers, decoders, filters, scaler, network.
# Sources are downloaded into third_party/src (not in the repository); versions and SHA-256 are printed and recorded in SOURCES.md.
# The build runs in a throwaway container of the build image (magi2-build when present, else magi2-dev72; BUILD_IMAGE overrides);
# nasm, needed for x264's assembly, is installed there when the image lacks it.
# usage: scripts/build_codecs.sh
set -e
M=/root/magi2; FF=ffmpeg-8.1.3
IMG=${BUILD_IMAGE:-$(docker image inspect magi2-build >/dev/null 2>&1 && echo magi2-build || echo magi2-dev72)}
docker run --rm -v $M:$M $IMG bash -c "
  set -e; export DEBIAN_FRONTEND=noninteractive; command -v nasm >/dev/null || { apt-get update -qq >/dev/null && apt-get install -y -qq nasm >/dev/null; }; nasm --version
  mkdir -p $M/third_party/src $M/third_party/codecs && cd $M/third_party/src
  [ -f x264-stable.tar.bz2 ] || curl -sL -o x264-stable.tar.bz2 https://code.videolan.org/videolan/x264/-/archive/stable/x264-stable.tar.bz2
  [ -f $FF.tar.xz ] || curl -sL -o $FF.tar.xz https://ffmpeg.org/releases/$FF.tar.xz
  sha256sum x264-stable.tar.bz2 $FF.tar.xz
  rm -rf x264-stable $FF; tar xjf x264-stable.tar.bz2; tar xJf $FF.tar.xz
  cd x264-stable && ./configure --prefix=$M/third_party/codecs --enable-static --disable-cli --disable-opencl --enable-pic --bit-depth=8 --chroma-format=420 --disable-avs --disable-swscale --disable-lavf --disable-ffms --disable-gpac --disable-lsmash >/dev/null && make -j24 >/dev/null 2>&1 && make install >/dev/null
  grep -E 'define X264_BUILD|define X264_POINTVER' $M/third_party/codecs/include/x264.h x264_config.h 2>/dev/null | head -3
  cd ../$FF && ./configure --prefix=$M/third_party/codecs --disable-everything --disable-programs --disable-doc --disable-autodetect --disable-avformat --disable-avfilter --disable-swscale --disable-swresample --disable-avdevice --disable-network --enable-encoder=aac --enable-static --disable-shared --enable-pic --disable-debug >/dev/null && make -j24 >/dev/null 2>&1 && make install >/dev/null
  ls -la $M/third_party/codecs/lib/*.a; chmod -R a+rX $M/third_party/codecs"
