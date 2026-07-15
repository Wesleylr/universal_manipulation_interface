from unittest import mock

import torch
import torch.nn as nn

from diffusion_policy.model.vision.timm_obs_encoder import TimmObsEncoder


class _DummyVisionModel(nn.Module):
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return image.mean(dim=(-2, -1)).unsqueeze(1)


def _make_encoder(imagenet_norm: bool) -> TimmObsEncoder:
    shape_meta = {
        "obs": {
            "camera0_rgb": {
                "shape": [3, 2, 2],
                "horizon": 1,
                "type": "rgb",
            }
        }
    }
    with mock.patch(
        "diffusion_policy.model.vision.timm_obs_encoder.timm.create_model",
        return_value=_DummyVisionModel(),
    ):
        return TimmObsEncoder(
            shape_meta=shape_meta,
            model_name="vit_dummy",
            pretrained=False,
            frozen=False,
            global_pool="",
            transforms=None,
            imagenet_norm=imagenet_norm,
            feature_aggregation=None,
        )


def test_timm_rgb_transform_applies_imagenet_normalization():
    encoder = _make_encoder(imagenet_norm=True)
    image = torch.tensor(
        [[[[0.0, 0.25], [0.5, 1.0]], [[0.1, 0.2], [0.3, 0.4]], [[0.6, 0.7], [0.8, 0.9]]]],
        dtype=torch.float32,
    )

    actual = encoder.key_transform_map["camera0_rgb"](image)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    torch.testing.assert_close(actual, (image - mean) / std)


def test_timm_rgb_transform_is_identity_when_imagenet_normalization_is_disabled():
    encoder = _make_encoder(imagenet_norm=False)
    image = torch.rand(2, 3, 2, 2)

    actual = encoder.key_transform_map["camera0_rgb"](image)

    torch.testing.assert_close(actual, image)
