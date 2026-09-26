"""Binary face classifiers (deepfake, presentation-attack) with Grad-CAM.

Checkpoints are self-describing (written by ml/train.py):

    {"format": "trueself-detector/1", "task": "deepfake" | "pad",
     "arch": "efficientnet_b0", "state_dict": ..., "margin": 0.3, "crop": "pad",
     "resize": 256, "img_size": 224, "mean": [...], "std": [...], ...}

The network outputs one logit for "attack" (fake face / spoof). prepare_face()
is the single definition of how a face is cropped for a model; ml/ imports it
so training crops match inference crops exactly.
"""

from pathlib import Path

import numpy as np
from PIL import Image

FORMAT = "trueself-detector/1"
LEGACY_FORMATS = {"trueself-deepfake/1": "deepfake"}


CROP_MODES = ("pad", "fit")


def prepare_face(img, bbox, margin, resize, mode="pad"):
    """Square face crop with `margin` around the face, resized to `resize` px.

    Where the square runs past the image edge:
      pad: fill with black (PIL does this for out-of-bounds crops), keeping the
           face centred and never stretched;
      fit: slide the square back inside the image, shrinking it to the shorter
           side if needed, so every pixel is real. Used for presentation-attack
           detection, where black borders on tightly cropped training data
           became a shortcut the model learned instead of spoof cues.
    """
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * (1 + 2 * margin) / 2
    if mode == "fit":
        w, h = img.size
        half = min(half, w / 2, h / 2)
        cx = min(max(cx, half), w - half)
        cy = min(max(cy, half), h - half)
    elif mode != "pad":
        raise ValueError(f"unknown crop mode {mode!r}")
    box = tuple(int(round(v)) for v in (cx - half, cy - half, cx + half, cy + half))
    return img.crop(box).resize((resize, resize), Image.BICUBIC)


def center_crop(img, size):
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def load_checkpoint(path):
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    fmt = ckpt.get("format")
    if fmt in LEGACY_FORMATS:
        ckpt.setdefault("task", LEGACY_FORMATS[fmt])
    elif fmt != FORMAT:
        raise ValueError(f"{path} is not a TrueSelf detector checkpoint (format {fmt!r})")
    return ckpt


class FaceClassifier:
    """Loads a checkpoint if present; otherwise every prediction is None."""

    task = None

    def __init__(self, weights_path, device=None):
        self.net = None
        self.info = None
        if Path(weights_path).exists():
            self._load(weights_path, device)

    def _load(self, path, device):
        import timm
        import torch

        ckpt = load_checkpoint(path)
        if self.task and ckpt["task"] != self.task:
            raise ValueError(f"{path} is a {ckpt['task']} model, expected {self.task}")
        net = timm.create_model(ckpt["arch"], pretrained=False, num_classes=1)
        net.load_state_dict(ckpt["state_dict"])
        self.device = torch.device(device or "cpu")
        self.net = net.eval().to(self.device)
        self.info = {k: v for k, v in ckpt.items() if k != "state_dict"}
        self._mean = torch.tensor(ckpt["mean"]).view(1, 3, 1, 1).to(self.device)
        self._std = torch.tensor(ckpt["std"]).view(1, 3, 1, 1).to(self.device)

    def _tensor(self, face_img):
        import torch

        x = torch.from_numpy(np.asarray(face_img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
        return (x.to(self.device) - self._mean) / self._std

    def attack_probability(self, img, face):
        """(P(attack), Grad-CAM map, crop the network saw) or Nones."""
        if self.net is None or face is None:
            return None, None, None
        info = self.info
        face_img = prepare_face(img, face.bbox, info["margin"], info["resize"], info.get("crop", "pad"))
        crop = center_crop(face_img, info["img_size"])
        p, cam = self.score_with_cam(crop)
        return p, cam, crop

    def score_with_cam(self, crop):
        """Grad-CAM (Selvaraju et al., 2017) on the backbone's last feature map,
        for the predicted class: regions pushing towards "attack" if the face
        was judged an attack, towards "genuine" otherwise."""
        import torch

        x = self._tensor(crop)
        with torch.enable_grad():
            feats = self.net.forward_features(x)
            feats.retain_grad()
            logit = self.net.forward_head(feats)[0, 0]
            attack = bool(logit.item() > 0)
            (logit if attack else -logit).backward()
            weights = feats.grad.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * feats).sum(dim=1))[0].detach()
        self.net.zero_grad(set_to_none=True)

        p = float(torch.sigmoid(logit.detach()))
        cam = cam / cam.max() if cam.max() > 0 else cam
        cam_img = Image.fromarray((cam.cpu().numpy() * 255).astype(np.uint8)).resize(crop.size, Image.BILINEAR)
        return p, cam_img


class DeepfakeModel(FaceClassifier):
    """Stage 2: face-swapped / AI-generated face detection. score = P(fake)."""

    task = "deepfake"

    def predict(self, img, face):
        p, cam, crop = self.attack_probability(img, face)
        return {"score": p, "cam": cam, "crop": crop}


class PassiveLivenessModel(FaceClassifier):
    """Stage 1 (passive): presentation-attack detection from a single frame —
    printed photos, screen replays, masks. score = P(live) = 1 - P(attack)."""

    task = "pad"

    def predict(self, img, face):
        p, cam, crop = self.attack_probability(img, face)
        return {"score": None if p is None else 1.0 - p, "cam": cam, "crop": crop}
