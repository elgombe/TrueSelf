"""Stage 0: load images, check capture quality, locate faces."""

from PIL import Image, ImageFilter, ImageOps, ImageStat

MIN_FACE_SIDE = 160  # px; below this the models are unreliable
MIN_SHARPNESS = 60.0  # edge-map variance; below this the image is likely blurred


def load_image(path):
    img = Image.open(path)
    return ImageOps.exif_transpose(img).convert("RGB")


def quality_check(img, label):
    """Return plain-language quality problems (empty list if none)."""
    issues = []
    w, h = img.size
    if min(w, h) < MIN_FACE_SIDE:
        issues.append(f"The {label} image is too low-resolution ({w}x{h}).")

    edges = img.convert("L").filter(ImageFilter.FIND_EDGES)
    if ImageStat.Stat(edges).var[0] < MIN_SHARPNESS:
        issues.append(f"The {label} image appears blurred.")

    brightness = ImageStat.Stat(img.convert("L")).mean[0]
    if brightness < 40:
        issues.append(f"The {label} image is too dark.")
    elif brightness > 220:
        issues.append(f"The {label} image is overexposed.")
    return issues


def detect_face(img):
    """Crop the main face from a selfie.

    TODO: replace with a real detector (RetinaFace / MTCNN via facenet-pytorch
    or insightface). For now returns a centred square crop.
    """
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def extract_id_portrait(img):
    """Crop the portrait from an ID document image.

    TODO: detect the document, rectify it, then run face detection on the
    portrait region (MIDV-2020 mock IDs). For now reuses detect_face.
    """
    return detect_face(img)
