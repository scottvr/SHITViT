import torch

from shitvit.attention import enrichment, group_intervention, type_attention, type_counts
from shitvit.variants import build


def _model():
    m = build("E03", 0, dim=32, depth=2, heads=2).eval()
    x = torch.rand(4, 3, 32, 32)
    m.tokenizer.fit(x)
    return m, x


def test_type_attention_rows_sum_to_one():
    m, x = _model()
    maps = type_attention(m, x)
    assert len(maps) == 2 and maps[0].shape == (2, 5, 5)       # CLS + rgb + 3 groups
    assert torch.allclose(maps[0].sum(-1), torch.ones(2, 5), atol=1e-4)
    c = type_counts(m.tokenizer)
    assert c.tolist() == [1, 64, 64, 64, 64]
    e = enrichment(maps[0], c)
    assert e.shape == (2, 5, 5)


def test_interventions_change_only_target_and_restore():
    m, x = _model()
    s = m.tokenizer.grid ** 2
    with torch.no_grad():
        base = m.tokenizer(x)
        with group_intervention(m, "texture", "mean"):
            t = m.tokenizer(x)
        after = m.tokenizer(x)
        with group_intervention(m, "rgb", "shuffle"):
            r = m.tokenizer(x)
    names = m.tokenizer.type_names
    k = names.index("texture")
    assert torch.allclose(base, after)                              # restored
    assert not torch.allclose(t[:, k * s:(k + 1) * s], base[:, k * s:(k + 1) * s])
    other = torch.ones(t.shape[1], dtype=torch.bool)
    other[k * s:(k + 1) * s] = False
    assert torch.allclose(t[:, other], base[:, other])
    assert not torch.allclose(r[:, :s], base[:, :s]) and torch.allclose(r[:, s:], base[:, s:])
