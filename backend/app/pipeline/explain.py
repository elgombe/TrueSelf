"""Grad-CAM heatmap rendering for the audit report."""

from PIL import Image, ImageOps


def save_heatmap_overlay(face, cam, path, max_alpha=0.65):
    """Overlay a Grad-CAM map on the face crop and save it as PNG.

    `cam` is a greyscale PIL image (0 = no influence, 255 = strongest). The
    overlay's opacity follows the map, so low-influence areas show the
    original photo and only the regions that drove the decision are coloured.
    """
    face = face.convert("RGB")
    cam = cam.convert("L").resize(face.size, Image.BILINEAR)
    colored = ImageOps.colorize(cam, black="#1a237e", mid="#ffeb3b", white="#d50000")
    alpha = cam.point(lambda v: int(v * max_alpha))
    Image.composite(colored, face, alpha).save(path, "PNG")
