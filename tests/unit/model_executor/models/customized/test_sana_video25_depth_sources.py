"""SANA-Video 2.5's Attention Residual mixing gives upstream's mixtures at every sublayer of a forward.

The port computes each block output's logits once, when the output is added, and mixes with a weighted sum;
upstream re-stacks and re-normalizes every source at every sublayer and mixes with einsums. A sequence of adds
and partial-block mixes, as one forward runs them, is checked against upstream's definition in fp32 on the CPU.
"""

import pytest

torch = pytest.importorskip("torch")

from xfuser.model_executor.models.customized.sana_video25.transformer import (  # noqa: E402
    BlockAttentionResidual,
)


def _upstream_attend(attn_res, projection, sources, partial_block=None):
    sources = list(sources) + ([partial_block] if partial_block is not None else [])
    if len(sources) == 1:
        return sources[0]
    values = torch.stack(sources, dim=0)
    logits = torch.einsum("d,nbtd->nbt", projection.weight.squeeze(0), attn_res.key_norm(values))
    return torch.einsum("nbt,nbtd->btd", torch.softmax(logits, dim=0), values)


def test_mixtures_match_upstream_across_a_forward():
    torch.manual_seed(0)
    attn_res = BlockAttentionResidual(16)
    with torch.no_grad():
        for parameter in attn_res.parameters():
            parameter.normal_()
    first = torch.randn(2, 5, 16)
    port, reference = attn_res.sources(first), [first]
    with torch.no_grad():
        for _block in range(3):
            partial = None
            for _layer in range(2):
                for name in ("attn_proj", "mlp_proj"):
                    expected = _upstream_attend(attn_res, getattr(attn_res, name), reference, partial)
                    torch.testing.assert_close(port.attend(name, partial), expected, rtol=1e-5, atol=1e-5)
                    delta = torch.randn(2, 5, 16)
                    partial = delta if partial is None else partial + delta
            port.add(partial)
            reference.append(partial)
        expected = _upstream_attend(attn_res, attn_res.final_proj, reference)
        torch.testing.assert_close(port.attend("final_proj"), expected, rtol=1e-5, atol=1e-5)
