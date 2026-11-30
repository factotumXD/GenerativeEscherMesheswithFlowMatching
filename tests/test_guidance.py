import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from escher.guidance import _sds_embeddings
from escher.guidance.moss_rfds import MossRFDS


class DummyVAE(nn.Module):
    dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm2d(12, affine=False)
        self.bn.running_mean.fill_(0.25)
        self.bn.running_var.fill_(4)

    def encode(self, pixels):
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: F.avg_pool2d(pixels, 8)))


class OracleFlow(nn.Module):
    """Native MOSS velocity for a known clean destination in each conditioning row."""

    def forward(self, noisy, timestep, destination, mask, skip_layers=()):
        assert not torch.is_grad_enabled()
        assert mask.all()
        sigma = timestep.view(-1, 1, 1, 1) / 1000
        return SimpleNamespace(sample=(noisy - destination) / sigma)


class GuidanceTests(unittest.TestCase):
    def test_rfds_matches_gradient_towards_cfg_destination(self):
        # An oracle in noise time gives exactly clean - destination after RFDS
        # weighting, for every choice of noise and clean time.
        for scale in (1.0, 3.0):
            with self.subTest(scale=scale):
                config = SimpleNamespace(min_t=0.1, max_t=0.8, guidance_scale=scale, uncond_skip_layers=[])
                model = MossRFDS(DummyVAE(), OracleFlow(), 1000, config)
                rgb = torch.rand(2, 32, 16, 3, requires_grad=True)
                pos, neg = torch.rand(2, 12, 2, 1), torch.rand(2, 12, 2, 1)
                mask = torch.ones(2, 1, dtype=torch.bool)
                loss, t = model.train_step(rgb, ((pos, mask), (neg, mask) if scale != 1 else None))
                actual, = torch.autograd.grad(loss, rgb)

                pixels = (2 * rgb - 1).permute(0, 3, 1, 2)
                z = F.avg_pool2d(pixels, 8)
                # Pack the four spatial offsets in the checkpoint's channel order.
                packed = torch.stack([z[:, :, i::2, j::2] for i in range(2) for j in range(2)], dim=2).flatten(1, 2)
                clean = (packed - 0.25) / (4 + model.vae.bn.eps) ** 0.5
                destination = neg + scale * (pos - neg)
                expected, = torch.autograd.grad(0.5 * (clean - destination).square().sum() / 2, rgb)
                torch.testing.assert_close(actual, expected)
                self.assertTrue(((t >= 0.1) & (t <= 0.8)).all())
                self.assertFalse(model.vae.training or model.transformer.training)

    def test_sds_embedding_order_matches_subtile_render_order(self):
        model = SimpleNamespace(text_encoder=object(), get_text_embeds=lambda text: torch.tensor([[int(text)]]))
        embeddings = _sds_embeddings(model, ["1", "2"], "0", images_per_prompt=2)
        self.assertEqual(embeddings.flatten().tolist(), [1, 1, 2, 2, 0, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
