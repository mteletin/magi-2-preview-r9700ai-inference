# Run-time image for magi2d: nothing but the shared libraries the running server maps (read from /proc/<pid>/maps of a live
# server, 2026-11-29) and the dynamic loader. No shell, no Python, no package manager, no compiler.
#   ROCm 7.2.4 runtime: libamdhip64 (HIP), libhsa-runtime64 (ROCr), librocprofiler-register, libamd_comgr (loaded by HIP at run
#   time to read the metadata of our precompiled kernels; 160 MB, most of this image)
#   system libraries those need: libc, libm, libstdc++, libgcc_s, libdrm, libdrm_amdgpu, libelf, libnuma, libz, libzstd
# The server binary, its assets and its working directory are mounted from the host (scripts/server/start.sh), as before.
# Build: scripts/build_runtime_image.sh   (takes the files from the local build image: BASE, default magi2-build; no network)
ARG BASE=magi2-build
FROM ${BASE} AS src
RUN mkdir -p /stage/lib /stage/lib64 /stage/etc /stage/share/libdrm /stage/tmp && chmod 1777 /stage/tmp && \
    cp -L /opt/rocm/lib/libamdhip64.so.7 /opt/rocm/lib/libhsa-runtime64.so.1 /opt/rocm/lib/librocprofiler-register.so.0 /opt/rocm/lib/libamd_comgr.so.3 /stage/lib/ && \
    for l in libc.so.6 libm.so.6 libstdc++.so.6 libgcc_s.so.1 libdrm.so.2 libdrm_amdgpu.so.1 libelf.so.1 libnuma.so.1 libz.so.1 libzstd.so.1 libdl.so.2 libpthread.so.0 librt.so.1; do cp -L /usr/lib/x86_64-linux-gnu/$l /stage/lib/; done && \
    cp -L /lib64/ld-linux-x86-64.so.2 /stage/lib64/ && cp /usr/share/libdrm/amdgpu.ids /stage/share/libdrm/ 2>/dev/null || true; \
    printf 'root:x:0:0:root:/root:/sbin/nologin\n' > /stage/etc/passwd && grep -E '^(root|video|render):' /etc/group > /stage/etc/group && grep -q '^render:' /stage/etc/group || echo 'render:x:992:' >> /stage/etc/group; \
    ls -la /stage/lib | awk '{s+=$5} END {print "library bytes:", s}'
FROM scratch
COPY --from=src /stage/lib /usr/lib/magi2
COPY --from=src /stage/lib64 /lib64
COPY --from=src /stage/etc /etc
COPY --from=src /stage/share /usr/share
COPY --from=src /stage/tmp /tmp
ENV LD_LIBRARY_PATH=/usr/lib/magi2
