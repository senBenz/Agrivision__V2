import pytest

from agentops.agents.release.agent import ApprovalRequired, run_release_agent
from agentops.shared.contracts import ModelRef, TaskType
from agentops.shared.registry import ModelRegistry
from agentops.shared.storage import REPORTS


class FakeDeployer:
    """Records what the release agent asks the cluster to do."""

    def __init__(self, canary_healthy=True):
        self.canary_healthy = canary_healthy
        self.calls: list[str] = []

    def build_and_push(self, build_dir, image):
        self.calls.append(f"build {image}")
        self.build_files = sorted(p.name for p in build_dir.iterdir())
        self.dockerfile = (build_dir / "Dockerfile").read_text()

    def deploy_canary(self, image):
        self.calls.append(f"canary {image}")

    def smoke_test_canary(self, sample):
        self.calls.append("smoke")
        return {"healthy": self.canary_healthy, "latency_ms": 12.0, "predictions": [0] * len(sample)}

    def promote(self, image):
        self.calls.append(f"promote {image}")

    def remove_canary(self):
        self.calls.append("remove canary")


@pytest.fixture
def registered(storage):
    import keras

    inputs = keras.Input((4,))
    model = keras.Model(inputs, keras.layers.Dense(2, activation="softmax")(inputs))
    registry = ModelRegistry(storage, "crop-disease")
    version = registry.register(model, {"classes": ["00_a", "01_b"], "image_size": 64,
                                        "metrics": {"accuracy": 0.9}, "tensorflow_version": "2.22.0"})
    ref = ModelRef(model_uri=f"registry://crop-disease/v{version}", task_type=TaskType.CLASSIFICATION,
                   version=str(version))
    return registry, ref


APPROVAL = {"approved": True, "by": "saad", "comment": "ok"}
SAMPLE = ["aGVsbG8="]  # base64 images, as the QA agent hands them over


def test_release_refuses_without_human_approval(storage, registered):
    registry, ref = registered

    for approval in (None, {"approved": False, "by": "saad"}, {"approved": True, "by": ""}):
        with pytest.raises(ApprovalRequired):
            run_release_agent(ref, approval, storage, registry, FakeDeployer(), run_id="r", sample=SAMPLE)


def test_healthy_canary_is_promoted(storage, registered):
    registry, ref = registered
    deployer = FakeDeployer()

    report = run_release_agent(ref, APPROVAL, storage, registry, deployer, run_id="r1", sample=SAMPLE)

    image = report["image"]
    assert deployer.calls == [f"build {image}", f"canary {image}", "smoke", f"promote {image}", "remove canary"]
    assert report["outcome"] == "deployed"
    assert registry.production()["version"] == 1
    assert registry.production()["approved_by"] == "saad"
    assert storage.exists(REPORTS, "release/r1.json")
    assert storage.get_bytes(REPORTS, "release/r1.md").decode().startswith("# Release report")


def test_unhealthy_canary_is_rolled_back(storage, registered):
    registry, ref = registered
    deployer = FakeDeployer(canary_healthy=False)

    report = run_release_agent(ref, APPROVAL, storage, registry, deployer, run_id="r2", sample=SAMPLE)

    assert report["outcome"] == "rolled_back"
    assert not any(call.startswith("promote") for call in deployer.calls)
    assert deployer.calls[-1] == "remove canary"
    assert registry.production() is None  # production pointer untouched


def test_build_context_has_the_model_and_pins_tensorflow(storage, registered):
    registry, ref = registered
    deployer = FakeDeployer()
    run_release_agent(ref, APPROVAL, storage, registry, deployer, run_id="r9", sample=SAMPLE)
    assert deployer.build_files == ["Dockerfile", "app.py", "metadata.json", "model.keras"]
    assert "ARG TF_VERSION=2.22.0" in deployer.dockerfile
