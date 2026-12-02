from __future__ import annotations

import torch

from twinvlm.bezel.terms import smoothness_penalty
from twinvlm.faceting.descriptors import shape_irregularity, volume_change
from twinvlm.faceting.twin import canonical_template


def test_zero_field_is_neutral() -> None:
    template = canonical_template(64)
    displacement = torch.zeros(2, 3, 64, 3)
    assert float(smoothness_penalty(displacement)) == 0.0
    assert torch.allclose(volume_change(template, displacement), torch.zeros(2), atol=1e-5)
    assert torch.allclose(shape_irregularity(displacement), torch.zeros(2), atol=1e-6)


def test_uniform_expansion_grows_volume() -> None:
    template = canonical_template(128)
    displacement = template.view(1, 1, -1, 3).expand(1, 1, -1, -1) * 0.5
    change = volume_change(template, displacement)
    assert float(change[0]) > 0.0


def test_smoothness_nonnegative() -> None:
    torch.manual_seed(0)
    displacement = torch.randn(2, 3, 32, 3)
    assert float(smoothness_penalty(displacement)) >= 0.0


def test_irregularity_increases_with_jitter() -> None:
    torch.manual_seed(0)
    calm = torch.zeros(1, 1, 64, 3)
    jittery = torch.randn(1, 1, 64, 3)
    assert float(shape_irregularity(jittery)) > float(shape_irregularity(calm))
