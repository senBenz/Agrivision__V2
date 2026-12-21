"""Deployer for a real cluster, through the docker / kubectl / minikube / kind command lines.

Progressive delivery with two Deployments behind one Service (deploy/k8s/):
    crop-disease-stable  3 replicas  (current production)
    crop-disease-canary  1 replica   (new version, ~25% of traffic while it is tested)
"""

import json
import shlex
import subprocess
from pathlib import Path
from string import Template

from loguru import logger as log

MANIFESTS = Path(__file__).resolve().parents[4] / "deploy" / "k8s"
APP = "crop-disease"

SMOKE_SCRIPT = """
import json, sys, time, urllib.request
sample = json.loads(sys.argv[1])
health = json.load(urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5))
request = urllib.request.Request("http://127.0.0.1:8000/predict", method="POST",
    data=json.dumps({"images": sample}).encode(), headers={"Content-Type": "application/json"})
start = time.perf_counter()
answer = json.load(urllib.request.urlopen(request, timeout=30))
print(json.dumps({"healthy": health.get("status") == "ok", "version": answer["model_version"],
                  "predictions": [p["label"] for p in answer["predictions"]],
                  "latency_ms": (time.perf_counter() - start) * 1000}))
"""


class KubectlDeployer:
    def __init__(self, context: str = "minikube", namespace: str = "agentops", cluster: str = "minikube",
                 stable_replicas: int = 3, timeout: str = "180s"):
        self.context, self.namespace, self.cluster = context, namespace, cluster
        self.stable_replicas, self.timeout = stable_replicas, timeout

    # ---- helpers ----
    def _run(self, *args: str, env: dict | None = None, stdin: str | None = None) -> str:
        log.info("$ " + shlex.join(args))
        result = subprocess.run(args, input=stdin, capture_output=True, text=True, env=env)
        if result.returncode != 0:
            raise RuntimeError(f"{args[0]} failed: {result.stderr.strip() or result.stdout.strip()}")
        return result.stdout

    def _kubectl(self, *args: str, stdin: str | None = None) -> str:
        return self._run("kubectl", "--context", self.context, "-n", self.namespace, *args, stdin=stdin)

    def _apply(self, manifest: str, **values) -> None:
        text = Template((MANIFESTS / manifest).read_text()).substitute(NAMESPACE=self.namespace, **values)
        self._kubectl("apply", "-f", "-", stdin=text)

    def _deployment_exists(self, track: str) -> bool:
        result = subprocess.run(["kubectl", "--context", self.context, "-n", self.namespace, "get",
                                 "deployment", f"{APP}-{track}"], capture_output=True)
        return result.returncode == 0

    # ---- Deployer interface used by the release agent ----
    def build_and_push(self, build_dir: Path, image: str) -> None:
        """Build with the host's docker, then copy the image onto the cluster's node.

        (Building inside minikube's daemon with `minikube docker-env` breaks when the host's
        buildx builder is a container driver; loading the image works with any setup.)
        """
        self._run("docker", "build", "-t", image, str(build_dir))
        if self.cluster == "kind":
            self._run("kind", "load", "docker-image", image)
        else:
            self._run("minikube", "image", "load", image, "-p", self.context)

    def deploy_canary(self, image: str) -> None:
        namespace = f"apiVersion: v1\nkind: Namespace\nmetadata:\n  name: {self.namespace}\n"
        self._run("kubectl", "--context", self.context, "apply", "-f", "-", stdin=namespace)
        self._apply("service.yaml")
        self._apply("deployment.yaml", TRACK="canary", REPLICAS=1, IMAGE=image)
        self._kubectl("rollout", "status", f"deployment/{APP}-canary", f"--timeout={self.timeout}")

    def smoke_test_canary(self, sample: list[str]) -> dict:
        output = self._kubectl("exec", f"deployment/{APP}-canary", "--", "python", "-c", SMOKE_SCRIPT,
                               json.dumps(sample))
        return json.loads(output.strip().splitlines()[-1])

    def promote(self, image: str) -> None:
        if not self._deployment_exists("stable"):
            self._apply("deployment.yaml", TRACK="stable", REPLICAS=self.stable_replicas, IMAGE=image)
        else:
            self._kubectl("set", "image", f"deployment/{APP}-stable", f"model={image}")
        try:
            self._kubectl("rollout", "status", f"deployment/{APP}-stable", f"--timeout={self.timeout}")
        except RuntimeError:
            self._kubectl("rollout", "undo", f"deployment/{APP}-stable")  # back to the previous version
            raise

    def remove_canary(self) -> None:
        self._kubectl("delete", "deployment", f"{APP}-canary", "--ignore-not-found")
