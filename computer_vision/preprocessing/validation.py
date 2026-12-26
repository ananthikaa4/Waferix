"""Upload validation: format, integrity, resolution and channels."""
import cv2
import numpy as np

MAGIC = {b"\x89PNG\r\n\x1a\n": "png", b"\xff\xd8\xff": "jpeg", b"II*\x00": "tiff",
         b"MM\x00*": "tiff", b"BM": "bmp"}
MIN_SIDE, MAX_SIDE, MAX_BYTES = 128, 8192, 80 * 1024 * 1024


class InvalidImage(ValueError):
    pass


def _declared_size(data, fmt):
    """Read PNG dimensions from the header so huge images are refused before decoding."""
    if fmt == "png" and len(data) >= 24:
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    return None


def decode_image(data: bytes) -> np.ndarray:
    """Return a uint8 image (grey or BGR) or raise InvalidImage."""
    if not data:
        raise InvalidImage("The file is empty.")
    if len(data) > MAX_BYTES:
        raise InvalidImage(f"File is larger than {MAX_BYTES // 1024 // 1024} MB.")
    fmt = next((v for k, v in MAGIC.items() if data.startswith(k)), None)
    if fmt is None:
        raise InvalidImage("Unsupported format. Use PNG, JPEG, TIFF or BMP.")
    size = _declared_size(data, fmt)
    if size and max(size) > MAX_SIDE:
        raise InvalidImage(f"Image is {size[0]}x{size[1]}; the largest side allowed is {MAX_SIDE}px.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise InvalidImage("The image is corrupted and could not be decoded.")
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    h, w = img.shape[:2]
    if min(h, w) < MIN_SIDE or max(h, w) > MAX_SIDE:
        raise InvalidImage(f"Image is {w}x{h}; sides must be between {MIN_SIDE} and {MAX_SIDE}px.")
    return img
