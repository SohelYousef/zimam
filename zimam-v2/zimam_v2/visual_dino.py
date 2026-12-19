"""Fixed, inference-only DINOv2 Small. The caller verifies the exact safetensors file."""
from types import SimpleNamespace
import torch
from torch.nn import functional as F


class Visual(torch.nn.Module):
    """Expose the token sequences used by Sadeem and Yamm without model auto-discovery."""
    def __init__(self, path):
        super().__init__()
        from safetensors.torch import load_file
        weights = load_file(str(path), device="cpu")
        self.params = torch.nn.ParameterDict({
            k.replace(".", "_"): torch.nn.Parameter(v, requires_grad=False)
            for k, v in weights.items()
        })

    def pair(self, name):
        return self.params[name + "_weight"], self.params[name + "_bias"]

    def forward(self, pixels, output_hidden_states=False):
        batch, _, h, w = pixels.shape
        grid = (h // 14, w // 14)
        projected = F.conv2d(pixels, *self.pair("embeddings_patch_embeddings_projection"), stride=14)
        token = self.params["embeddings_cls_token"].expand(batch, -1, -1)
        x = torch.cat((token, projected.flatten(2).transpose(1, 2)), dim=1)
        pos = self.params["embeddings_position_embeddings"]
        if grid != (37, 37):
            patch = pos[:, 1:].reshape(1, 37, 37, 384).permute(0, 3, 1, 2)
            patch = F.interpolate(patch, size=grid, mode="bicubic", align_corners=False)
            pos = torch.cat((pos[:, :1], patch.flatten(2).transpose(1, 2)), dim=1)
        x = x + pos
        states = [x] if output_hidden_states else None
        for i in range(12):
            base = f"encoder_layer_{i}_"
            norm = F.layer_norm(x, (384,), *self.pair(base + "norm1"), eps=1e-6)
            q, k, v = (
                F.linear(norm, *self.pair(base + "attention_attention_" + name))
                .reshape(batch, -1, 6, 64).transpose(1, 2)
                for name in ("query", "key", "value")
            )
            attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(batch, -1, 384)
            proj = F.linear(attn, *self.pair(base + "attention_output_dense"))
            x = x + proj * self.params[base + "layer_scale1_lambda1"]
            norm = F.layer_norm(x, (384,), *self.pair(base + "norm2"), eps=1e-6)
            hidden = F.gelu(F.linear(norm, *self.pair(base + "mlp_fc1")))
            x = x + F.linear(hidden, *self.pair(base + "mlp_fc2")) * self.params[base + "layer_scale2_lambda1"]
            if output_hidden_states:
                states.append(x)
        return SimpleNamespace(
            last_hidden_state=F.layer_norm(x, (384,), *self.pair("layernorm"), eps=1e-6),
            hidden_states=states,
        )
