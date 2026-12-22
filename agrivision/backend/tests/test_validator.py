import pytest
from images import HEIC_HEADER, phone_photo, photo

from backend.services.validation.image_validator import check_photo

HEIC = "HEIC photos are not supported. Use JPEG, PNG or WebP."


@pytest.mark.parametrize("name,data,message", [
    ("a.jpg", photo(), None),
    ("IMG_0001.jpg", phone_photo(), None),
    ("a.png", photo(224, 224, "PNG"), None),
    ("a.webp", photo(kind="WEBP"), None),
    ("phone.jpg", photo(8064, 4900), None),  # 39.5 MP: a modern phone, wider than the old 4096 limit
    ("a.jpg", photo(223, 300), "Too small: at least 224 pixels per side."),
    ("a.jpg", photo(8000, 5100), "Too large: at most 40 megapixels."),
    ("a.jpg", b"\0" * (10 * 1024 * 1024 + 1), "Over 10 MB."),
    ("a.jpg", b"", "Empty file."),
    ("a.jpg", b"hello", "Not a readable photo."),
    ("a.jpg", photo(600, 600, quality=95)[:2000], "Not a readable photo."),  # cut-off file
    ("IMG_1.HEIC", HEIC_HEADER, HEIC),
    ("renamed.jpg", HEIC_HEADER, HEIC),
    ("a.gif", photo(kind="GIF"), "Not supported. Use JPEG, PNG or WebP."),
    ("renamed.gif", photo(), None),  # the content decides, not the name
], ids=lambda value: value if isinstance(value, str) else "")
def test_check_photo(name, data, message):
    assert check_photo(name, data) == message
