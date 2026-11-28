#!/bin/sh
# Import the fork's sd module repeatedly, pip-installing each missing module (inside a throwaway container).
map() { case "$1" in configargparse) echo ConfigArgParse;; yaml) echo pyyaml;; cv2) echo opencv-contrib-python-headless;; PIL) echo pillow;; dateutil) echo python-dateutil;; jwt) echo "pyjwt[crypto]";; skimage) echo scikit-image;; lazy_object_proxy) echo lazy-object-proxy;; *) echo "$1";; esac; }
/opt/venv/bin/pip install -q --no-cache-dir "opentelemetry-distro>=0.50b0" "opentelemetry-sdk>=1.29.0" "opentelemetry-exporter-otlp>=1.29.0" "opentelemetry-propagator-jaeger>=1.29.0" "opentelemetry-instrumentation>=0.50b0" "opentelemetry-util-http>=0.50b0" "opentelemetry-instrumentation-aio-pika>=0.50b0" "opentelemetry-instrumentation-requests>=0.50b0" "opentelemetry-instrumentation-aiohttp-server>=0.50b0" "opentelemetry-instrumentation-aiohttp-client>=0.50b0" ConfigArgParse >/dev/null 2>&1
for i in $(seq 1 30); do
  m=$(cd /tmp && /opt/venv/bin/python3 -c "import sys; sys.path.insert(0,'/src/fork'); from comfy.cli_args import args; args.cpu=True; import comfy.sd" 2>&1 | grep -oE "No module named '[^']+'" | head -1 | sed -E "s/No module named '([^'.]+).*/\1/")
  [ -z "$m" ] && { echo "IMPORT OK"; break; }
  p=$(map "$m"); echo "missing $m -> pip $p"; /opt/venv/bin/pip install -q --no-cache-dir "$p" >/dev/null 2>&1 || echo "  pip failed for $p"
done
cd /tmp && /opt/venv/bin/python3 -c "import sys; sys.path.insert(0,'/src/fork'); from comfy.cli_args import args; args.cpu=True; import comfy.sd" 2>&1 | grep -v -i warn | tail -5
/opt/venv/bin/pip freeze > /out/oracle-freeze.txt
