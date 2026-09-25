"""Stage 2: deepfake detection (face-swapped / AI-generated faces) with Grad-CAM.

The checkpoint is self-describing (written by ml/train.py):

    {"format": "trueself-deepfake/1", "arch": "efficientnet_b0", "state_dict": ...,
     "margin": 0.3, "resize": 256, "img_size": 224, "mean": [...], "std": [...], ...}

prepare_face() is the single definition of how a face is cropped for the
model; ml/extract_faces.py imports it so training crops match inference crops.
"""

from pathlib import Path

import numpy as np
from PIL import Image


FORMAT = "trueself-deepfake/1"


def prepare_face(img, bbox, margin, resize):
    """Square face crop with `margin` padding, resized to `resize` px.

    Parts of the square outside the image are padded with black (PIL does this
    for out-of-bounds crops) rather than clipped, so faces near the edge, or
    already tightly cropped datasets, are never stretched out of shape.
    """
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * (1 + 2 * margin) / 2
    box = tuple(int(round(v)) for v in (cx - half, cy - half, cx + half, cy + half))
    return img.crop(box).resize((resize, resize), Image.BICUBIC)


def center_crop(img, size):
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


class DeepfakeModel:
    def __init__(self, weights_path, device=None):
        self.net = None
        self.info = None
        if Path(weights_path).exists():
            self._load(weights_path, device)

    def _load(self, path, device):
        import timm
        import torch

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt.get("format") != FORMAT:
            raise ValueError(f"{path} is not a {FORMAT} checkpoint")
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

    def predict(self, img, face):
        """img: full PIL selfie; face: DetectedFace. Returns P(fake), a Grad-CAM
        map and the exact crop the network saw (for the heatmap overlay)."""
        if self.net is None or face is None:
            return {"score": None, "cam": None, "crop": None}
        info = self.info
        crop = center_crop(prepare_face(img, face.bbox, info["margin"], info["resize"]), info["img_size"])
        score, cam = self.score_with_cam(crop)
        return {"score": score, "cam": cam, "crop": crop}

    def score_with_cam(self, crop):
        """Grad-CAM (Selvaraju et al., 2017) on the backbone's last feature map,
        for the predicted class: regions pushing towards "fake" if the face was
        judged fake, towards "real" otherwise."""
        import torch

        x = self._tensor(crop)
        with torch.enable_grad():
            feats = self.net.forward_features(x)
            feats.retain_grad()
            logit = self.net.forward_head(feats)[0, 0]
            fake = bool(logit.item() > 0)
            (logit if fake else -logit).backward()
            weights = feats.grad.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * feats).sum(dim=1))[0].detach()
        self.net.zero_grad(set_to_none=True)

        score = float(torch.sigmoid(logit.detach()))
        cam = cam / cam.max() if cam.max() > 0 else cam
        cam_img = Image.fromarray((cam.cpu().numpy() * 255).astype(np.uint8)).resize(crop.size, Image.BILINEAR)
        return score, cam_img
