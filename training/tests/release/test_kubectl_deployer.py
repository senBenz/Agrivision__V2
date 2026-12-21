"""The real deployer's command lines, recorded instead of executed."""

from agentops.agents.release.kubernetes import KubectlDeployer


class RecordingDeployer(KubectlDeployer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.commands, self.envs = [], []

    def _run(self, *args, env=None, stdin=None):
        self.commands.append(args)
        self.envs.append(env)
        return ""


def test_minikube_image_is_built_on_the_host_then_loaded_on_the_node(tmp_path):
    deployer = RecordingDeployer(cluster="minikube", context="minikube")

    deployer.build_and_push(tmp_path, "localhost:5000/adult-income:v1")

    assert deployer.commands == [
        ("docker", "build", "-t", "localhost:5000/adult-income:v1", str(tmp_path)),
        ("minikube", "image", "load", "localhost:5000/adult-income:v1", "-p", "minikube"),
    ]
    assert all(env is None or "DOCKER_HOST" not in env for env in deployer.envs)  # host docker, not minikube's


def test_kind_image_is_loaded_into_the_kind_cluster(tmp_path):
    deployer = RecordingDeployer(cluster="kind", context="kind-kind")

    deployer.build_and_push(tmp_path, "local/adult-income:v1")

    assert deployer.commands[-1] == ("kind", "load", "docker-image", "local/adult-income:v1")
