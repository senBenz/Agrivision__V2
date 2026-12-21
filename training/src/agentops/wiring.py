"""Build the real pipeline from settings (used by the CLI, the UI and CI)."""

from pathlib import Path

from agentops.agents.release.kubernetes import KubectlDeployer
from agentops.orchestrator.pipeline import Deps, Pipeline
from agentops.shared.llm import default_llm
from agentops.shared.notify import make_notifier
from agentops.shared.runstore import RunStore
from agentops.shared.settings import get_settings
from agentops.shared.storage import storage_for

ROOT = Path(__file__).resolve().parents[2]


def build_pipeline() -> Pipeline:
    settings = get_settings()
    settings.state_dir.mkdir(parents=True, exist_ok=True)
    deps = Deps(
        storage=storage_for,
        llm=default_llm() if settings.llm_enabled else None,
        deployer=KubectlDeployer(context=settings.kube_context, namespace=settings.kube_namespace,
                                 cluster=settings.kube_cluster),
        runstore=RunStore(settings.state_dir / "runs.db"),
        rules_path=ROOT / "config" / "gate_rules.yaml",
        checkpoint_path=settings.state_dir / "checkpoints.db",
        model_name=settings.model_name,
        author=settings.author,
        notify=make_notifier(settings.notify_webhook_url),
        image_registry=settings.image_registry,
    )
    return Pipeline(deps)
