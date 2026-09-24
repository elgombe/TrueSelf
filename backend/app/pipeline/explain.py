"""Grad-CAM heatmap rendering for the audit report."""

from PIL import Image, ImageOps


def save_heatmap_overlay(face, cam, path, alpha=0.45):
    """Blend a Grad-CAM map over the face crop and save it as PNG.

    `cam` is a greyscale PIL image (0 = no influence, 255 = strongest), e.g.
    produced by pytorch-grad-cam and converted with Image.fromarray.
    """
    cam = cam.convert("L").resize(face.size, Image.BILINEAR)
    colored = ImageOps.colorize(cam, black="#1a237e", mid="#ffeb3b", white="#d50000")
    Image.blend(face.convert("RGB"), colored, alpha).save(path, "PNG")
