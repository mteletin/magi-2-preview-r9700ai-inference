# Inside a throwaway container: import the fork until it works, installing each missing module at the version pinned
# in the fork's own lockfile (ci/locks/pylock.linux-py312.toml). Writes the resolved list to /out/oracle-deps.txt.
import re, subprocess, sys, tomllib
lock = tomllib.load(open("/src/fork/ci/locks/pylock.linux-py312.toml", "rb"))
pins = {p["name"].lower().replace("_", "-"): p["version"] for p in lock.get("packages", [])}
alias = {"configargparse": "configargparse", "yaml": "pyyaml", "cv2": "opencv-contrib-python-headless", "dateutil": "python-dateutil", "jwt": "pyjwt",
         "skimage": "scikit-image", "opentelemetry": "opentelemetry-sdk", "google": "protobuf", "can_ada": "can-ada"}
def pkg_for(mod):
    top = mod.split(".")[0]; n = alias.get(top, top).lower().replace("_", "-"); return n
pre = ["comfy-aimdo", "opentelemetry-distro", "opentelemetry-sdk", "opentelemetry-exporter-otlp", "opentelemetry-propagator-jaeger", "opentelemetry-instrumentation",
       "opentelemetry-util-http", "opentelemetry-instrumentation-aio-pika", "opentelemetry-instrumentation-requests", "opentelemetry-instrumentation-aiohttp-server",
       "opentelemetry-instrumentation-aiohttp-client", "configargparse"]
done = []
def install(names):
    specs = [f"{n}=={pins[n]}" if n in pins else n for n in names]
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", *specs], capture_output=True, text=True)
    print("pip", specs, "->", "ok" if r.returncode == 0 else r.stderr.strip()[-300:], flush=True); done.extend(specs)
install([])
probe = "import sys; sys.path.insert(0,'/src/fork'); from comfy.cli_args import args; args.cpu=True; import comfy.sd, comfy.ldm.magi2.model, comfy.text_encoders.magi2, comfy.samplers, comfy.nested_tensor, comfy_extras.nodes.nodes_lt, comfy_extras.nodes.nodes_audio"
for i in range(40):
    r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd="/tmp")
    m = re.search(r"No module named '([^']+)'", r.stderr)
    if r.returncode == 0: print("IMPORT OK"); break
    if not m: print(r.stderr[-1500:]); break
    install([pkg_for(m.group(1))])
open("/out/oracle-deps-extra.txt", "w").write("\n".join(done) + "\n")
