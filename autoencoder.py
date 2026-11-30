"""3D PyTorch models for single-channel T1 MRI.

Inputs are floating-point tensors shaped (batch, 1, depth, height, width).
Resample, crop/pad, and intensity-normalize both cohorts consistently before use.
Use the same input_shape and latent_dim when loading pretrained encoder weights.
"""

from math import prod

from torch import Tensor, nn


_CHANNELS = (16, 32, 48, 64)
_DEFAULT_SHAPE = (96, 112, 96)


class T1Encoder(nn.Module):

    def __init__(self, input_shape=_DEFAULT_SHAPE, latent_dim: int = 128):
        super().__init__()
        self.input_shape = tuple(input_shape)
        stride = 2 ** len(_CHANNELS)
        if len(self.input_shape) != 3 or any(
            not isinstance(n, int) or n <= 0 or n % stride for n in self.input_shape
        ):
            raise ValueError(f"input_shape must contain three positive multiples of {stride}")
        if latent_dim < 1:
            raise ValueError("latent_dim must be positive")
        self.latent_dim = latent_dim
        self.feature_shape = (_CHANNELS[-1], *(n // stride for n in self.input_shape))

        layers = []
        in_channels = 1
        for out_channels in _CHANNELS:
            layers.extend([
                nn.Conv3d(in_channels, out_channels, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, out_channels),
                nn.SiLU(),
            ])
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.projection = nn.Linear(prod(self.feature_shape), latent_dim)

    def flattened_features(self, x: Tensor) -> Tensor:
        if x.ndim != 5 or tuple(x.shape[1:]) != (1, *self.input_shape):
            raise ValueError(f"expected (batch, 1, {self.input_shape}), got {tuple(x.shape)}")
        return self.features(x).flatten(start_dim=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.projection(self.flattened_features(x))


class ConvAutoencoder(nn.Module):
    """Reconstruct a T1 volume from its deterministic encoder features."""

    def __init__(self, input_shape=_DEFAULT_SHAPE, latent_dim: int = 128):
        super().__init__()
        self.encoder = T1Encoder(input_shape, latent_dim)
        feature_count = prod(self.encoder.feature_shape)
        self.expand = nn.Linear(latent_dim, feature_count)

        layers = []
        channels = (*reversed(_CHANNELS), 1)
        for in_channels, out_channels in zip(channels, channels[1:]):
            final_layer = out_channels == 1
            layers.append(nn.ConvTranspose3d(
                in_channels, out_channels, 4, stride=2, padding=1, bias=final_layer,
            ))
            if not final_layer:
                layers.extend([nn.GroupNorm(8, out_channels), nn.SiLU()])
        self.decoder = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        latent = self.encoder(x)
        feature_map = self.expand(latent).reshape(-1, *self.encoder.feature_shape)
        return self.decoder(feature_map)


class T1Classifier(nn.Module):
    """Four-class logits from an independently initialized, fine-tunable encoder."""

    def __init__(self, input_shape=_DEFAULT_SHAPE, latent_dim: int = 128, num_classes: int = 4):
        super().__init__()
        self.encoder = T1Encoder(input_shape, latent_dim)
        self.head = nn.Linear(latent_dim, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.encoder(x))
