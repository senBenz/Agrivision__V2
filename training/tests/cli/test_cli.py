import pytest

from agentops.agents.data.images import read_archive_names
from agentops.cli import seed
from agentops.shared.storage import RAW
from tests.conftest import batch_files


def _data_dir(tmp_path):
    data_dir = tmp_path / "plantvillage"
    for name, data in batch_files(per_class=3):
        path = data_dir / "pipeline" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (data_dir / "platform" / "00_class_0").mkdir(parents=True)  # never uploaded
    (data_dir / "platform" / "00_class_0" / "p.jpg").write_bytes(b"platform image")
    (data_dir / "platform_fingerprints.txt").write_text("abc 0123456789abcdef\n")
    return data_dir


def test_seed_uploads_batch_and_fingerprints(storage, tmp_path):
    uploaded = seed(storage, _data_dir(tmp_path))

    assert uploaded == ["raw/plantvillage/batch_1.tar", "raw/plantvillage/platform_fingerprints.txt"]
    storage.download_file(RAW, "plantvillage/batch_1.tar", tmp_path / "batch.tar")
    names = list(read_archive_names(tmp_path / "batch.tar"))
    assert len(names) == 9 and {folder for folder, _ in names} == {"00_class_0", "01_class_1", "02_class_2"}
    assert storage.get_bytes(RAW, "plantvillage/platform_fingerprints.txt") == b"abc 0123456789abcdef\n"


def test_seed_without_a_split_explains_what_to_run(storage, tmp_path):
    with pytest.raises(SystemExit, match="split_plantvillage.py"):
        seed(storage, tmp_path / "missing")


def test_training_config_option_is_validated():
    from agentops.cli import parse_training_config

    config = parse_training_config('{"fine_tune_layers": 30, "epochs": 20, "learning_rate": 1e-4}')
    assert (config.backbone, config.fine_tune_layers, config.epochs, config.learning_rate) == \
        ("mobilenet_v3_small", 30, 20, 1e-4)
    with pytest.raises(SystemExit, match="fine_tune_layers"):
        parse_training_config('{"fine_tune_layers": 500}')
    with pytest.raises(SystemExit, match="not valid JSON"):
        parse_training_config("{fine_tune_layers: 30}")
