"""Accept or refuse one photo. The content decides, never the file name or the declared type."""

import io

from PIL import Image, UnidentifiedImageError

FORMATS = ("JPEG", "MPO", "PNG", "WEBP")  # MPO: a phone JPEG with a second picture inside
MAX_BYTES = 10 * 1024 * 1024
MIN_SIDE = 224             # the model's input size
MAX_PIXELS = 40_000_000    # the model's own limit
HEIC_BRANDS = (b"heic", b"heix", b"hevc", b"heim", b"heis", b"mif1", b"msf1")

UNREADABLE = "Not a readable photo."


def check_photo(filename: str, data: bytes) -> str | None:
    """The reason to refuse the photo, in words for the farmer, or None when it is fine."""
    if not data:
        return "Empty file."
    if len(data) > MAX_BYTES:
        return "Over 10 MB."
    if data[4:8] == b"ftyp" and data[8:12] in HEIC_BRANDS:
        return "HEIC photos are not supported. Use JPEG, PNG or WebP."
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in FORMATS:
                return "Not supported. Use JPEG, PNG or WebP."
            if min(image.size) < MIN_SIDE:
                return "Too small: at least 224 pixels per side."
            if image.width * image.height > MAX_PIXELS:
                return "Too large: at most 40 megapixels."
            image.load()  # decodes everything: a cut-off file fails here
    except Image.DecompressionBombError:
        return "Too large: at most 40 megapixels."
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return UNREADABLE
    return None
