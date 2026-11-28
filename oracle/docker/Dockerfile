# CPU-only golden oracle: the fork's own MAGI-2 PyTorch code. Fork source is mounted read-only at /src/fork.
FROM magi2-dev72
COPY comfy_kitchen-0.2.42-py3-none-any.whl /tmp/
RUN /opt/venv/bin/pip install --no-cache-dir --no-deps /tmp/comfy_kitchen-0.2.42-py3-none-any.whl && /opt/venv/bin/pip show comfy-kitchen | head -2
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=24
WORKDIR /out
# versions pinned from the fork's ci/locks/pylock.linux-py312.toml (found by find_deps.py)
RUN /opt/venv/bin/pip install --no-cache-dir comfy-aimdo==0.6.0 opentelemetry-distro==0.65b0 opentelemetry-sdk==1.44.0 opentelemetry-exporter-otlp==1.44.0 opentelemetry-propagator-jaeger==1.44.0 opentelemetry-instrumentation==0.65b0 opentelemetry-util-http==0.65b0 opentelemetry-instrumentation-aio-pika==0.65b0 opentelemetry-instrumentation-requests==0.65b0 opentelemetry-instrumentation-aiohttp-server==0.65b0 opentelemetry-instrumentation-aiohttp-client==0.65b0 configargparse==1.7.7 frozendict==2.4.7 humanize==4.16.0 natsort==8.4.0 pebble==5.2.2 gguf==0.19.0  && /opt/venv/bin/python3 -c "import torch; print('torch', torch.__version__)"
# second round (sampler/guider/audio nodes imports), pinned from the same lockfile
RUN /opt/venv/bin/pip install --no-cache-dir requests-cache==1.3.3 can-ada==3.0.0 jaxtyping==0.3.11 opencv-python-headless==4.14.0.94 && /opt/venv/bin/python3 -c "import torch; print('torch', torch.__version__)"
