"""FP8 dequantization unit tests.

Verifies:
1. weight_dequant_cpu mathematical correctness
2. weight_dequant_cpu output dtype
3. dequant_fp8_state_dict end-to-end
4. BF16 passthrough
5. Missing scale key raises an error
"""

import pytest
import torch


class TestWeightDequantCPU:
    """weight_dequant_cpu() test suite."""

    def test_basic_dequant_correctness(self):
        """Basic dequant: bf16[i,j] = fp8[i,j].to(bf16) * scale_inv[i//128, j//128]."""
        from areal.experimental.models.archon.fp8_checkpoint import weight_dequant_cpu

        # Create a simple 128×128 block with scale_inv = 2.0
        M, N = 128, 128
        x_bf16 = torch.randn(M, N, dtype=torch.bfloat16)
        x_fp8 = x_bf16.to(torch.float8_e4m3fn)
        scale_inv = torch.tensor([[2.0]], dtype=torch.float32)

        result = weight_dequant_cpu(x_fp8, scale_inv, block_size=128)

        # Result should approximately equal fp8 value * 2.0
        expected = x_fp8.to(torch.bfloat16) * 2.0
        torch.testing.assert_close(result, expected.to(torch.bfloat16), rtol=0, atol=0)

    def test_output_dtype_is_dst_dtype(self):
        """Output dtype matches the specified dst_dtype."""
        from areal.experimental.models.archon.fp8_checkpoint import weight_dequant_cpu

        x_fp8 = torch.zeros(128, 128, dtype=torch.float8_e4m3fn)
        scale_inv = torch.ones(1, 1, dtype=torch.float32)

        result = weight_dequant_cpu(x_fp8, scale_inv, dst_dtype=torch.bfloat16)
        assert result.dtype == torch.bfloat16

    def test_multi_block_dequant(self):
        """Multi-block dequant with different scales per block."""
        from areal.experimental.models.archon.fp8_checkpoint import weight_dequant_cpu

        M, N = 256, 256  # 2×2 blocks
        x_fp8 = torch.ones(M, N, dtype=torch.float8_e4m3fn)
        # 4 blocks with different scales
        scale_inv = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)

        result = weight_dequant_cpu(x_fp8, scale_inv, block_size=128)

        # Check per-block values
        assert result.dtype == torch.bfloat16
        # block [0,0]: 1.0 * 1.0 = 1.0
        torch.testing.assert_close(
            result[:128, :128].float().mean(),
            torch.tensor(1.0),
            rtol=1e-2,
            atol=1e-2,
        )
        # block [0,1]: 1.0 * 2.0 = 2.0
        torch.testing.assert_close(
            result[:128, 128:256].float().mean(),
            torch.tensor(2.0),
            rtol=1e-2,
            atol=1e-2,
        )

    def test_non_aligned_dimensions(self):
        """Non-128-aligned dimensions are handled correctly (truncated)."""
        from areal.experimental.models.archon.fp8_checkpoint import weight_dequant_cpu

        M, N = 200, 300  # ceil(200/128)=2, ceil(300/128)=3
        x_fp8 = torch.ones(M, N, dtype=torch.float8_e4m3fn)
        scale_inv = torch.ones(2, 3, dtype=torch.float32)

        result = weight_dequant_cpu(x_fp8, scale_inv, block_size=128)
        assert result.shape == (200, 300)
        assert result.dtype == torch.bfloat16


class TestDequantFP8StateDict:
    """dequant_fp8_state_dict() test suite."""

    def _make_fp8_state_dict(self):
        """Create a state dict containing FP8 weights."""
        M, N = 256, 512
        weight_bf16 = torch.randn(M, N, dtype=torch.bfloat16)
        weight_fp8 = weight_bf16.to(torch.float8_e4m3fn)
        scale_inv = torch.ones(M // 128, N // 128, dtype=torch.float32)

        return {
            "model.layers.0.q_proj.weight": weight_fp8,
            "model.layers.0.q_proj.weight_scale_inv": scale_inv,
        }

    def test_dequant_replaces_fp8_with_bf16(self):
        """FP8 weights are replaced with BF16."""
        from areal.experimental.models.archon.fp8_checkpoint import (
            dequant_fp8_state_dict,
        )

        sd = self._make_fp8_state_dict()
        result = dequant_fp8_state_dict(sd)

        assert result["model.layers.0.q_proj.weight"].dtype == torch.bfloat16

    def test_dequant_removes_scale_keys(self):
        """Scale inverse keys are removed after dequantization."""
        from areal.experimental.models.archon.fp8_checkpoint import (
            dequant_fp8_state_dict,
        )

        sd = self._make_fp8_state_dict()
        result = dequant_fp8_state_dict(sd)

        assert "model.layers.0.q_proj.weight_scale_inv" not in result

    def test_bf16_passthrough(self):
        """A pure BF16 state dict is returned unchanged (same object)."""
        from areal.experimental.models.archon.fp8_checkpoint import (
            dequant_fp8_state_dict,
        )

        sd = {
            "model.layers.0.q_proj.weight": torch.randn(256, 512, dtype=torch.bfloat16),
        }
        result = dequant_fp8_state_dict(sd)
        assert result is sd  # same object, not modified

    def test_missing_scale_key_raises(self):
        """KeyError raised when an FP8 weight has no matching scale key."""
        from areal.experimental.models.archon.fp8_checkpoint import (
            dequant_fp8_state_dict,
        )

        sd = {
            "model.layers.0.q_proj.weight": torch.zeros(
                256, 512, dtype=torch.float8_e4m3fn
            ),
            # weight_scale_inv is intentionally missing
        }

        with pytest.raises(KeyError, match="no matching scale"):
            dequant_fp8_state_dict(sd)

    def test_preserves_non_fp8_keys(self):
        """Non-FP8 keys are unaffected by dequantization."""
        from areal.experimental.models.archon.fp8_checkpoint import (
            dequant_fp8_state_dict,
        )

        sd = self._make_fp8_state_dict()
        sd["model.norm.weight"] = torch.randn(256, dtype=torch.bfloat16)

        result = dequant_fp8_state_dict(sd)

        assert "model.norm.weight" in result
        assert result["model.norm.weight"].dtype == torch.bfloat16
