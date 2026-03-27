"""FP8 Checkpoint detection and preparation unit tests.

Verifies:
1. _detect_fp8_checkpoint detection logic
2. _prepare_fp8_state_dict placeholder creation
3. Scale shape computation correctness
4. Edge case handling
"""

import json

import torch


class TestDetectFP8Checkpoint:
    """_detect_fp8_checkpoint() test suite."""

    def test_detect_fp8_with_scale_inv_keys(self, tmp_path):
        """Returns True when index.json contains _scale_inv keys."""
        from areal.experimental.models.archon.fp8_checkpoint import (
            _detect_fp8_checkpoint,
        )

        index = {
            "weight_map": {
                "model.layers.0.self_attn.q_proj.weight": "model-00001.safetensors",
                "model.layers.0.self_attn.q_proj.weight_scale_inv": "model-00001.safetensors",
            }
        }
        index_path = tmp_path / "model.safetensors.index.json"
        index_path.write_text(json.dumps(index))

        assert _detect_fp8_checkpoint(str(tmp_path)) is True

    def test_detect_bf16_checkpoint(self, tmp_path):
        """Returns False when index.json has no _scale_inv keys."""
        from areal.experimental.models.archon.fp8_checkpoint import (
            _detect_fp8_checkpoint,
        )

        index = {
            "weight_map": {
                "model.layers.0.self_attn.q_proj.weight": "model-00001.safetensors",
                "model.layers.0.self_attn.k_proj.weight": "model-00001.safetensors",
            }
        }
        index_path = tmp_path / "model.safetensors.index.json"
        index_path.write_text(json.dumps(index))

        assert _detect_fp8_checkpoint(str(tmp_path)) is False

    def test_detect_no_index_file(self, tmp_path):
        """Returns False when index.json is absent."""
        from areal.experimental.models.archon.fp8_checkpoint import (
            _detect_fp8_checkpoint,
        )

        assert _detect_fp8_checkpoint(str(tmp_path)) is False

    def test_detect_single_file_fp8_checkpoint(self, tmp_path):
        from safetensors.torch import save_file

        from areal.experimental.models.archon.fp8_checkpoint import (
            _detect_fp8_checkpoint,
        )

        tensors = {
            "model.layers.0.self_attn.q_proj.weight": torch.zeros(
                256, 512, dtype=torch.float8_e4m3fn
            ),
            "model.layers.0.self_attn.q_proj.weight_scale_inv": torch.ones(
                2, 4, dtype=torch.float32
            ),
        }
        save_file(tensors, tmp_path / "model.safetensors")

        assert _detect_fp8_checkpoint(str(tmp_path)) is True

    def test_detect_single_file_bf16_checkpoint(self, tmp_path):
        from safetensors.torch import save_file

        from areal.experimental.models.archon.fp8_checkpoint import (
            _detect_fp8_checkpoint,
        )

        tensors = {
            "model.layers.0.self_attn.q_proj.weight": torch.randn(
                256, 512, dtype=torch.bfloat16
            )
        }
        save_file(tensors, tmp_path / "model.safetensors")

        assert _detect_fp8_checkpoint(str(tmp_path)) is False

    def test_detect_empty_weight_map(self, tmp_path):
        """Returns False when index.json exists but weight_map is empty."""
        from areal.experimental.models.archon.fp8_checkpoint import (
            _detect_fp8_checkpoint,
        )

        index = {"weight_map": {}}
        index_path = tmp_path / "model.safetensors.index.json"
        index_path.write_text(json.dumps(index))

        assert _detect_fp8_checkpoint(str(tmp_path)) is False


class TestPrepareFP8StateDict:
    """_prepare_fp8_state_dict() test suite."""

    def _make_index_and_state_dict(self, tmp_path, dim0=256, dim1=512):
        """Create test index.json and hf_state_dict."""
        weight_key = "model.layers.0.self_attn.q_proj.weight"
        scale_key = "model.layers.0.self_attn.q_proj.weight_scale_inv"

        index = {
            "weight_map": {
                weight_key: "model-00001.safetensors",
                scale_key: "model-00001.safetensors",
            }
        }
        index_path = tmp_path / "model.safetensors.index.json"
        index_path.write_text(json.dumps(index))

        hf_state_dict = {
            weight_key: torch.empty(dim0, dim1, dtype=torch.bfloat16),
        }
        return hf_state_dict, weight_key, scale_key

    def test_prepare_creates_correct_placeholders(self, tmp_path):
        from areal.experimental.models.archon.fp8_checkpoint import (
            _prepare_fp8_state_dict,
        )

        hf_state_dict, weight_key, scale_key = self._make_index_and_state_dict(
            tmp_path, dim0=256, dim1=512
        )
        result = _prepare_fp8_state_dict(hf_state_dict, str(tmp_path))

        assert result[weight_key].dtype == torch.float8_e4m3fn
        assert scale_key in result
        assert result[scale_key].dtype == torch.float32
        assert result[scale_key].shape == (2, 4)  # 256/128, 512/128

    def test_scale_shape_non_aligned(self, tmp_path):
        """Scale shape uses ceiling division for non-128-aligned dimensions."""
        from areal.experimental.models.archon.fp8_checkpoint import (
            _prepare_fp8_state_dict,
        )

        hf_state_dict, _, scale_key = self._make_index_and_state_dict(
            tmp_path, dim0=300, dim1=500
        )
        result = _prepare_fp8_state_dict(hf_state_dict, str(tmp_path))

        # ceil(300/128)=3, ceil(500/128)=4
        assert result[scale_key].shape == (3, 4)

    def test_no_index_file_passthrough(self, tmp_path):
        """State dict is returned unchanged when index.json is absent."""
        from areal.experimental.models.archon.fp8_checkpoint import (
            _prepare_fp8_state_dict,
        )

        original = {"some.weight": torch.empty(128, 128, dtype=torch.bfloat16)}
        result = _prepare_fp8_state_dict(original, str(tmp_path))
        assert result is original

    def test_missing_weight_key_warns(self, tmp_path):
        """A warning (not a crash) is emitted when scale_inv has no matching weight key."""
        from unittest.mock import patch

        from areal.experimental.models.archon.fp8_checkpoint import (
            _prepare_fp8_state_dict,
        )

        scale_key = "model.layers.0.missing.weight_scale_inv"
        index = {"weight_map": {scale_key: "model-00001.safetensors"}}
        index_path = tmp_path / "model.safetensors.index.json"
        index_path.write_text(json.dumps(index))

        hf_state_dict = {"other.weight": torch.randn(128, 128, dtype=torch.bfloat16)}
        # AReaL uses a custom logger; patch the module-level logger to capture the warning.
        with patch(
            "areal.experimental.models.archon.fp8_checkpoint.logger"
        ) as mock_logger:
            result = _prepare_fp8_state_dict(hf_state_dict, str(tmp_path))

        assert "other.weight" in result  # other keys preserved
        warning_msgs = [str(call) for call in mock_logger.warning.call_args_list]
        assert any("no matching weight" in msg for msg in warning_msgs)

    def test_prepare_from_single_file_safetensors(self, tmp_path):
        from safetensors.torch import save_file

        from areal.experimental.models.archon.fp8_checkpoint import (
            _prepare_fp8_state_dict,
        )

        weight_key = "model.layers.0.self_attn.q_proj.weight"
        scale_key = "model.layers.0.self_attn.q_proj.weight_scale_inv"
        tensors = {
            weight_key: torch.zeros(256, 512, dtype=torch.float8_e4m3fn),
            scale_key: torch.ones(2, 4, dtype=torch.float32),
        }
        save_file(tensors, tmp_path / "model.safetensors")

        hf_state_dict = {weight_key: torch.empty(256, 512, dtype=torch.bfloat16)}
        result = _prepare_fp8_state_dict(hf_state_dict, str(tmp_path))

        assert result[weight_key].dtype == torch.float8_e4m3fn
        assert scale_key in result
        assert result[scale_key].dtype == torch.float32
