import io
import uuid

from images import photo
from PIL import Image

from backend.services.processing import batches, kept_copy, upright


def with_exif(width, height, orientation=None, gps=False) -> bytes:
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    if gps:
        exif.get_ifd(0x8825)[1] = "N"
        exif.get_ifd(0x8825)[2] = (33.0, 34.0, 0.0)
    return photo(width, height, exif=exif)


def test_upright_rotates_orientation_6():
    # left half red as stored; orientation 6 means "turn 90 degrees clockwise", so red ends on top
    image = Image.new("RGB", (300, 200), "blue")
    image.paste("red", (0, 0, 150, 200))
    exif = Image.Exif()
    exif[0x0112] = 6
    out = io.BytesIO()
    image.save(out, "JPEG", exif=exif)
    turned = Image.open(io.BytesIO(upright(out.getvalue())))
    assert turned.size == (200, 300)
    assert turned.getpixel((100, 20))[0] > 200 and turned.getpixel((100, 280))[2] > 200


def test_upright_leaves_normal_photo_untouched():
    for data in (photo(), with_exif(300, 240, orientation=1), photo(kind="PNG")):
        assert upright(data) is data


def test_batches_respect_count_and_bytes():
    small = [(uuid.uuid4(), b"x") for _ in range(100)]
    groups = list(batches(small))
    assert [len(g) for g in groups] == [16] * 6 + [4]
    assert [item for g in groups for item in g] == small

    a, big, c = (uuid.uuid4(), b"x" * 10), (uuid.uuid4(), b"x" * 50), (uuid.uuid4(), b"x" * 10)
    assert list(batches([a, big, c], max_bytes=30)) == [[a], [big], [c]]
    assert list(batches([])) == []


def test_kept_copy_is_small_and_has_no_gps():
    source = with_exif(3000, 2000, orientation=6, gps=True)
    assert Image.open(io.BytesIO(source)).getexif().get_ifd(0x8825)  # the test photo does have a position
    copy = Image.open(io.BytesIO(kept_copy(source)))
    assert (copy.format, copy.size) == ("JPEG", (683, 1024))
    assert not copy.getexif()


def test_kept_copy_does_not_enlarge_and_accepts_transparency():
    out = io.BytesIO()
    Image.new("RGBA", (300, 250), (0, 255, 0, 10)).save(out, "PNG")
    assert Image.open(io.BytesIO(kept_copy(out.getvalue()))).size == (300, 250)
