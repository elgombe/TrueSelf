"""Stage 0: load images, check capture quality, locate faces."""

from PIL import Image, ImageFilter, ImageOps, ImageStat

MIN_FACE_SIDE = 160  # px; below this the models are unreliable
MIN_SHARPNESS = 60.0  # edge-map variance; below this the image is likely blurred
# ID portrait width in px. ml/match_eval.py: at 48 px ArcFace still approves 92%
# of genuine pairs (94% at 64+ px); at 32 px only 76%, and misses 22.5% at FMR 0.1%.
MIN_ID_FACE_PX = 48


def load_image(path):
    img = Image.open(path)
    return ImageOps.exif_transpose(img).convert("RGB")


def quality_check(img, label):
    """Return plain-language quality problems (empty list if none)."""
    issues = []
    w, h = img.size
    if min(w, h) < MIN_FACE_SIDE:
        issues.append(f"The {label} image is too low-resolution ({w}x{h}).")

    # FIND_EDGES leaves the 1px border unfiltered, which inflates the variance
    edges = img.convert("L").filter(ImageFilter.FIND_EDGES).crop((1, 1, w - 1, h - 1))
    if ImageStat.Stat(edges).var[0] < MIN_SHARPNESS:
        issues.append(f"The {label} image appears blurred.")

    brightness = ImageStat.Stat(img.convert("L")).mean[0]
    if brightness < 40:
        issues.append(f"The {label} image is too dark.")
    elif brightness > 220:
        issues.append(f"The {label} image is overexposed.")
    return issues


def crop_face(img, bbox, margin=0.25):
    """Square crop around a detected face bbox, padded by `margin` on each side."""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * (1 + 2 * margin) / 2
    w, h = img.size
    box = (
        max(0, int(cx - half)),
        max(0, int(cy - half)),
        min(w, int(cx + half)),
        min(h, int(cy + half)),
    )
    return img.crop(box)


def face_issues(faces, label):
    """Plain-language problems with the faces found in an image."""
    if not faces:
        return [f"No face was found in the {label} image."]
    if label == "selfie" and len(faces) > 1:
        return ["More than one face is visible in the selfie."]
    if label == "ID document":
        x1, _, x2, _ = faces[0].bbox
        if x2 - x1 < MIN_ID_FACE_PX:
            return ["The photo on the ID is too small to compare reliably. "
                    "Hold the camera closer to the ID so the portrait fills more of the picture."]
    return []
