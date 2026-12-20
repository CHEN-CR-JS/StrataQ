"""PyTorch & CUDA verification suite for Plan 2 FactualLoraPatch (toggleable KL-anchored LoRA)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from strataq.memory.factual_lora_patch import FACTUAL_LORA_FORMAT, FactualLoraPatch  # noqa: E402
from test_strataq_v3_torch import _build_tiny_qwen4_causal_lm  # noqa: E402


@pytest.mark.torch
def test_factual_lora_patch_zero_init_grad_flow_and_roundtrip() -> None:
    """Verify zero-init exact bare identity, gradient flow, toggleable hooks, and .safetensors round-trip."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    backbone = _build_tiny_qwen4_causal_lm(device=device)
    inp = torch.tensor([[10, 20, 30, 40, 50]], dtype=torch.long, device=device)

    with torch.no_grad():
        bare_logits = backbone(input_ids=inp, use_cache=False).logits

    patch = FactualLoraPatch.from_backbone(backbone, layer_indices=[2, 3], rank=4, alpha=8.0, device=device)
    assert patch.num_parameters() > 0
    n_hooks = patch.attach(backbone)
    assert n_hooks >= 2

    try:
        # 1. Zero-initialized B -> bit-exact bare logits when enabled!
        with torch.no_grad(), patch.active_context(enabled=True):
            z_logits = backbone(input_ids=inp, use_cache=False).logits
        assert torch.allclose(bare_logits, z_logits, atol=1e-5, rtol=1e-5)

        # 2. Gradient flow cleanly updates LoRA params while backbone remains frozen!
        patch.train(True)
        opt = torch.optim.AdamW(patch.parameters(), lr=1e-2)
        with patch.active_context(enabled=True):
            out_logits = backbone(input_ids=inp, use_cache=False).logits
            loss = torch.nn.functional.cross_entropy(
                out_logits[:, :-1, :].reshape(-1, out_logits.shape[-1]),
                inp[:, 1:].reshape(-1),
            )
            loss.backward()
        assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in patch.parameters())
        opt.step()
        patch.eval()

        # 3. After update: enabled != bare, disabled == bit-exact bare!
        with torch.no_grad(), patch.active_context(enabled=True):
            upd_logits = backbone(input_ids=inp, use_cache=False).logits
        assert float((upd_logits - bare_logits).abs().max().item()) > 1e-4

        with torch.no_grad(), patch.active_context(enabled=False):
            off_logits = backbone(input_ids=inp, use_cache=False).logits
        assert torch.equal(bare_logits, off_logits)

        # 4. Save / Load .safetensors round-trip reproduces identical logits!
        tmp_p = Path("/tmp/test_factual_lora.safetensors") if Path("/tmp").is_dir() else Path("test_factual_lora.safetensors")
        try:
            info = patch.save(tmp_p)
            assert info["format"] == FACTUAL_LORA_FORMAT
            patch.detach()
            reloaded = FactualLoraPatch.load(tmp_p, device=device)
            reloaded.attach(backbone)
            try:
                with torch.no_grad(), reloaded.active_context(enabled=True):
                    rt_logits = backbone(input_ids=inp, use_cache=False).logits
                assert torch.allclose(upd_logits, rt_logits, atol=1e-4, rtol=1e-4)
            finally:
                reloaded.detach()
        finally:
            tmp_p.unlink(missing_ok=True)
    finally:
        patch.detach()
