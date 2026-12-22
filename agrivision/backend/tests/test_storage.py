import pytest

from backend.repository.s3_bucket import PhotoMissing


def test_put_get_delete_prefix(store):
    store.put("tmp/a/1.jpg", b"x", "image/jpeg")
    store.put("tmp/b/1.jpg", b"y", "image/jpeg")
    assert store.get("tmp/a/1.jpg") == b"x"

    store.delete_prefix("tmp/a/")

    assert store.list("tmp/") == ["tmp/b/1.jpg"]
    with pytest.raises(PhotoMissing):
        store.get("tmp/a/1.jpg")


def test_expiry_rules(store):
    assert store.expiry_days() == {"tmp/": 1, "high-risk/": 30}


def test_ensure_bucket_twice(store):
    store.ensure_bucket()
    store.ensure_bucket()
    assert store.expiry_days() == {"tmp/": 1, "high-risk/": 30}
