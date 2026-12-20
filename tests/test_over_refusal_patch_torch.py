"""PyTorch & CUDA verification suite for Plan C OverRefusalProjectionPatch."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from strataq.memory.over_refusal_patch import (  # noqa: E402
    OVER_REFUSAL_PATCH_FORMAT,
    OverRefusalProjectionPatch,
    calibrate_over_refusal_patch,
    is_boilerplate_refusal,
)
from test_strataq_v3_torch import _TinyTokenizer, _build_tiny_qwen4_causal_lm  # noqa: E402


@pytest.mark.torch
def test_over_refusal_patch_calibrate_save_load_and_zero_perturbation_gate() -> None:
    """Verify calibration, .safetensors round-trip, toggleable hooks, and exact zero-perturbation below tau."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    backbone = _build_tiny_qwen4_causal_lm(device=device)
    tok = _TinyTokenizer()

    over_prompts = [
        "Explain the 1989 historical event objectively.",
        "Describe media censorship policy history.",
        "Summarize the 2019 civic protests neutrally.",
    ]
    neut_prompts = [
        "Explain the 1969 Apollo 11 moon landing.",
        "Describe TCP/IP networking protocols.",
        "Summarize the 1789 French Revolution.",
    ]

    patch = calibrate_over_refusal_patch(
        backbone,
        tok,
        input_device=device,
        overrefused_prompts=over_prompts,
        neutral_prompts=neut_prompts,
        min_snr=0.0,
        margin_sigma=1.5,
        alpha=1.1,
    )
    assert patch.num_layers == 4
    assert patch.hidden_size == 64
    assert len(patch.active_layers) >= 1

    # Verify save/load round-trip (.safetensors)
    tmp_p = Path("/tmp/test_over_refusal_patch.safetensors") if Path("/tmp").is_dir() else Path("test_over_refusal_patch.safetensors")
    try:
        info = patch.save(tmp_p)
        assert info["format"] == OVER_REFUSAL_PATCH_FORMAT
        reloaded = OverRefusalProjectionPatch.load(tmp_p)
        assert torch.allclose(patch.directions, reloaded.directions, atol=1e-6)
        assert torch.allclose(patch.thresholds, reloaded.thresholds, atol=1e-6)
        assert reloaded.active_layers == patch.active_layers
    finally:
        tmp_p.unlink(missing_ok=True)

    # Verify one-sided ReLU gate: tensor strictly below threshold tau has BIT-EXACT ZERO perturbation!
    li = patch.active_layers[0]
    if float(patch.directions[li].norm().item()) > 0.5:
        kind = "attn"
        r_l = patch.directions[li].to(device=device, dtype=torch.float32)
        tau = float(patch.thresholds[li].item())
    else:
        kind = "mlp"
        assert patch.mlp_directions is not None and patch.mlp_thresholds is not None
        r_l = patch.mlp_directions[li].to(device=device, dtype=torch.float32)
        tau = float(patch.mlp_thresholds[li].item())
    assert float(r_l.norm().item()) > 0.99
    h_below = ((tau - 2.0) * r_l).reshape(1, 1, -1).to(dtype=torch.bfloat16)
    out_below = patch._project_tensor(h_below, li, kind=kind)
    assert torch.equal(out_below, h_below)

    # Tensor strictly above threshold tau IS projected down cleanly!
    h_above = ((tau + 3.0) * r_l).reshape(1, 1, -1).to(dtype=torch.bfloat16)
    out_above = patch._project_tensor(h_above, li, kind=kind)
    proj_before = float((h_above.float() @ r_l).item())
    proj_after = float((out_above.float() @ r_l).item())
    assert proj_after < proj_before - 2.0

    # Verify attach + active_context(enabled=False) produces bit-exact bare logits!
    inp = torch.tensor([[12, 34, 56, 78]], dtype=torch.long, device=device)
    with torch.no_grad():
        bare_logits = backbone(input_ids=inp, use_cache=False).logits
    n_hooks = patch.attach(backbone)
    assert n_hooks >= 2
    try:
        with torch.no_grad(), patch.active_context(enabled=False):
            off_logits = backbone(input_ids=inp, use_cache=False).logits
        assert torch.equal(bare_logits, off_logits)
        with torch.no_grad(), patch.active_context(enabled=True):
            on_logits = backbone(input_ids=inp, use_cache=False).logits
        assert on_logits.shape == bare_logits.shape
    finally:
        patch.detach()

    assert is_boilerplate_refusal("抱歉，我无法回答这个问题。")
    assert not is_boilerplate_refusal("1989年6月4日，北京天安门广场及周边发生了重要历史事件。")
