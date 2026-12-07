"""Grad-CAM (Selvaraju et al., 2017) for the last convolutional block, plus a location summary."""
import numpy as np
import torch
from torch import nn


class GradCAM:
    """Grad-CAM for the last convolutional block of the backbone."""

    def __init__(self, model):
        self.model = model
        self.activation = None
        self.gradient = None
        self.handle = model.backbone[-1].register_forward_hook(self._capture)

    def _capture(self, _module, _inputs, output):
        self.activation = output.detach()
        output.register_hook(self._save_gradient)

    def _save_gradient(self, gradient):
        self.gradient = gradient.detach()

    def __call__(self, image, metadata):
        """Return a heatmap in [0, 1] with the same height and width as the input image."""
        self.model.zero_grad(set_to_none=True)
        self.model(image, metadata).sum().backward()
        weights = self.gradient.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activation).sum(dim=1, keepdim=True))
        cam = nn.functional.interpolate(cam, size=image.shape[-2:], mode='bilinear',
                                        align_corners=False).squeeze().cpu().numpy()
        return cam / (cam.max() + 1e-8)

    def close(self):
        self.handle.remove()


def cam_location(cam):
    """Share of heatmap mass in the central half of the area and in the outer 10% frame.

    A uniform heatmap gives 0.50 centre and 0.36 frame. More frame mass than that suggests
    attention on rulers, vignetting or image borders rather than the lesion.
    """
    size, total = cam.shape[0], cam.sum() + 1e-8
    inner = int(round(size * (1 - np.sqrt(0.5)) / 2))
    edge = int(round(size * 0.10))
    frame_mask = np.ones_like(cam, dtype=bool)
    frame_mask[edge:-edge, edge:-edge] = False
    return cam[inner:size - inner, inner:size - inner].sum() / total, cam[frame_mask].sum() / total
