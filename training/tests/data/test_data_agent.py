import csv
import io

import pytest

from agentops.agents.data.agent import run_data_agent
from agentops.agents.data.cleaning import CleaningPlan
from agentops.agents.data.profile import DataQualityError, profile_batch
from agentops.agents.data.schema import PLATFORM_FINGERPRINTS_KEY
from agentops.agents.data.images import fingerprint, read_archive
from agentops.shared.storage import DATASETS, RAW
from tests.conftest import FakeLLM, batch_files, make_image_batch, synthetic_image

RAW_KEY = "plantvillage/batch_1.tar"


def _seed(storage, batch, platform_lines: list[str] | None = None):
    storage.upload_file(RAW, RAW_KEY, batch)
    if platform_lines is not None:
        storage.put_bytes(RAW, PLATFORM_FINGERPRINTS_KEY, "".join(line + "\n" for line in platform_lines).encode())


def _index(storage, ref):
    prefix = ref.key.rsplit("/", 1)[0]
    return list(csv.DictReader(io.StringIO(storage.get_bytes(DATASETS, f"{prefix}/index.csv").decode())))


def test_profile_counts_problems(tmp_path):
    first = batch_files()[0]
    extra = [
        ("00_class_0/broken.jpg", b"not an image"),
        ("00_class_0/copy.jpg", first[1]),                                     # exact copy
        ("01_class_1/small.jpg", synthetic_image(1, 999, size=40)),             # under MIN_SIDE
        ("02_class_2/gray.png", synthetic_image(2, 998, mode="L", fmt="PNG")),  # not RGB
    ]
    _, report = profile_batch(make_image_batch(tmp_path, extra=extra), platform=set())
    assert (report["unreadable"], report["exact_duplicates"], report["too_small"], report["not_rgb"]) == (1, 1, 1, 1)
    assert report["images"] == 124
    assert report["platform_leaks"] == 0


def test_platform_images_never_reach_the_splits(storage, tmp_path):
    batch = make_image_batch(tmp_path)
    leaked = [fingerprint(data) for _, data in batch_files()[:3]]
    _seed(storage, batch, [f"{sha} {dhash:016x}" for sha, dhash, _ in leaked])

    ref, report = run_data_agent(RAW_KEY, storage)

    assert report["profile_before"]["platform_leaks"] == 3
    kept = {row["sha256"] for row in _index(storage, ref)}
    assert not kept & {sha for sha, _, _ in leaked}
    assert len(kept) == 117


def test_class_with_too_few_images_fails(storage, tmp_path):
    files = [f for f in batch_files() if not (f[0].startswith("01_") and int(f[0].split("_")[-1][:-4]) >= 5)]
    path = tmp_path / "few.tar"
    from agentops.agents.data.images import write_archive
    write_archive(files, path)
    _seed(storage, path)

    with pytest.raises(DataQualityError, match="01_class_1"):
        run_data_agent(RAW_KEY, storage)
    assert storage.list_keys(DATASETS) == []


def test_empty_batch_fails(storage, tmp_path):
    from agentops.agents.data.images import write_archive
    path = tmp_path / "empty.tar"
    write_archive([("00_class_0/broken.jpg", b"not an image")], path)
    _seed(storage, path)

    with pytest.raises(DataQualityError, match="no readable images"):
        run_data_agent(RAW_KEY, storage)
    assert storage.list_keys(DATASETS) == []


def test_grayscale_and_png_are_kept_and_counted(storage, tmp_path):
    gray = synthetic_image(2, 998, mode="L", fmt="PNG")
    _seed(storage, make_image_batch(tmp_path, extra=[("02_class_2/gray.png", gray)]))

    ref, report = run_data_agent(RAW_KEY, storage)

    assert report["profile_before"]["not_rgb"] == 1
    assert fingerprint(gray)[0] in {row["sha256"] for row in _index(storage, ref)}


def test_agent_versions_by_content(storage, tmp_path):
    _seed(storage, make_image_batch(tmp_path))
    first, report = run_data_agent(RAW_KEY, storage)
    second, _ = run_data_agent(RAW_KEY, storage)
    assert first.version == second.version

    rows = _index(storage, first)
    for folder in ("00_class_0", "01_class_1", "02_class_2"):
        counts = {split: sum(r["class_folder"] == folder and r["split"] == split for r in rows)
                  for split in ("train", "validation", "test")}
        assert abs(counts["train"] - 28) <= 1 and abs(counts["validation"] - 6) <= 1 and abs(counts["test"] - 6) <= 1
    prefix = first.key.rsplit("/", 1)[0]
    assert first.key == f"{prefix}/test.tar"
    assert (first.reference_key, first.validation_key) == (f"{prefix}/train.tar", f"{prefix}/validation.tar")
    assert storage.get_json(DATASETS, f"{prefix}/classes.json") == ["00_class_0", "01_class_1", "02_class_2"]
    assert report["plan_decided_by"] == "rules"

    _seed(storage, make_image_batch(tmp_path, drop=1))
    third, _ = run_data_agent(RAW_KEY, storage)
    assert third.version != first.version


def test_split_archives_hold_the_indexed_images(storage, tmp_path):
    _seed(storage, make_image_batch(tmp_path))
    ref, _ = run_data_agent(RAW_KEY, storage)
    target = tmp_path / "test.tar"
    storage.download_file(DATASETS, ref.key, target)
    members = list(read_archive(target))
    tests = [r for r in _index(storage, ref) if r["split"] == "test"]
    assert len(members) == len(tests)
    assert {fingerprint(data)[0] for _, _, data in members} == {r["sha256"] for r in tests}


def test_agent_uses_valid_llm_plan(storage, tmp_path):
    _seed(storage, make_image_batch(tmp_path))
    llm = FakeLLM({"drop_near_duplicates": True, "min_side": 48, "reason": "strict"})
    _, report = run_data_agent(RAW_KEY, storage, llm=llm)
    assert report["plan_decided_by"] == "llm"
    assert report["plan"]["min_side"] == 48


def test_agent_falls_back_to_rules_on_invalid_llm_plan(storage, tmp_path):
    _seed(storage, make_image_batch(tmp_path))
    _, report = run_data_agent(RAW_KEY, storage, llm=FakeLLM({"min_side": 5000}))
    assert report["plan_decided_by"] == "rules"


def test_plan_rejects_out_of_range_min_side():
    with pytest.raises(ValueError):
        CleaningPlan(min_side=5000)


def test_class_left_with_no_usable_image_fails_by_name(storage, tmp_path):
    """Every image of a class is unreadable: the class must not vanish silently from the dataset."""
    broken = [(f"03_class_3/broken_{i}.jpg", b"not an image %d" % i) for i in range(25)]
    _seed(storage, make_image_batch(tmp_path, extra=broken))

    with pytest.raises(DataQualityError, match="03_class_3"):
        run_data_agent(RAW_KEY, storage)
    assert storage.list_keys(DATASETS) == []


def test_oversized_image_counts_as_unreadable(storage, tmp_path):
    from PIL import Image as PILImage

    buffer = io.BytesIO()
    PILImage.new("RGB", (7000, 7000), (20, 120, 20)).save(buffer, format="PNG")  # 49 MP, small file
    _seed(storage, make_image_batch(tmp_path, extra=[("00_class_0/huge.png", buffer.getvalue())]))

    ref, report = run_data_agent(RAW_KEY, storage)

    assert report["profile_before"]["unreadable"] == 1
    assert len(_index(storage, ref)) == 120


def test_other_formats_are_stored_as_png(storage, tmp_path):
    """image_dataset_from_directory skips .webp/.img files silently: every stored image must be jpg or png."""
    webp = synthetic_image(1, 777, fmt="WEBP")
    _seed(storage, make_image_batch(tmp_path, extra=[("01_class_1/leaf.webp", webp)]))

    ref, _ = run_data_agent(RAW_KEY, storage)

    names = []
    for key in (ref.key, ref.reference_key, ref.validation_key):
        storage.download_file(DATASETS, key, tmp_path / "split.tar")
        names += [name for _, name, _ in read_archive(tmp_path / "split.tar")]
    assert len(names) == 121
    assert all(name.endswith((".jpg", ".png")) for name in names)
