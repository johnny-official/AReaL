"""Checkpoint load integration unit tests.

Verifies:
1. BF16 checkpoint path is unaffected
2. FP8 checkpoint triggers auto-detection -> prepare -> dequant
3. Full detect -> prepare -> dequant call chain
4. No config flag drives the behaviour (checkpoint contents decide)

Note: these tests mock DCP and the engine; no GPU required.
"""

import json
from dataclasses import dataclass, field
from unittest.mock import patch

import torch


@dataclass
class _FakeFP8Config:
    exclude_modules: list[str] = field(
        default_factory=lambda: ["output", "tok_embeddings", "router"]
    )
    include_experts: bool = False


@dataclass
class _FakeArchonConfig:
    fp8: _FakeFP8Config = field(default_factory=_FakeFP8Config)


@dataclass
class _FakeConfig:
    dtype: str = "bfloat16"
    archon: _FakeArchonConfig = field(default_factory=_FakeArchonConfig)


def _simulate_load_flow(
    config: _FakeConfig,
    hf_state_dict: dict[str, torch.Tensor],
    path: str,
) -> dict[str, torch.Tensor]:
    """Simulate the FP8 load flow inside load_model_from_hf.

    Behaviour is driven by checkpoint contents, not by any config flag.
    Returns the processed hf_state_dict.
    """
    from areal.experimental.models.archon.fp8_checkpoint import (
        _detect_fp8_checkpoint,
        _prepare_fp8_state_dict,
        dequant_fp8_state_dict,
    )

    # Auto-detect: no config flag consulted.
    _is_fp8_ckpt = _detect_fp8_checkpoint(path)
    if _is_fp8_ckpt:
        hf_state_dict = _prepare_fp8_state_dict(hf_state_dict, path)

    # Simulate dcp.load() -- data already in place for test purposes.

    if _is_fp8_ckpt:
        hf_state_dict = dequant_fp8_state_dict(
            hf_state_dict,
            target_dtype=getattr(torch, config.dtype),
        )

    return hf_state_dict


class TestCheckpointLoadIntegration:
    """Checkpoint load integration tests."""

    def test_bf16_checkpoint_passthrough(self, tmp_path):
        """BF16 checkpoint does not trigger FP8 processing."""
        index = {
            "weight_map": {
                "model.layers.0.q_proj.weight": "model-00001.safetensors",
            }
        }
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))

        config = _FakeConfig()
        sd = {
            "model.layers.0.q_proj.weight": torch.randn(256, 512, dtype=torch.bfloat16)
        }

        result = _simulate_load_flow(config, sd, str(tmp_path))

        assert result["model.layers.0.q_proj.weight"].dtype == torch.bfloat16

    def test_no_index_file_passthrough(self, tmp_path):
        """Missing index.json -> no FP8 processing, state dict unchanged."""
        config = _FakeConfig()
        sd = {"some.weight": torch.randn(128, 128, dtype=torch.bfloat16)}

        with patch(
            "areal.experimental.models.archon.fp8_checkpoint._prepare_fp8_state_dict"
        ) as mock_prepare:
            result = _simulate_load_flow(config, sd, str(tmp_path))
            mock_prepare.assert_not_called()

        assert result["some.weight"].dtype == torch.bfloat16

    def test_full_flow_fp8_to_bf16(self, tmp_path):
        """Full flow: FP8 state dict -> prepare -> dequant -> all BF16."""
        from areal.experimental.models.archon.fp8_checkpoint import (
            _prepare_fp8_state_dict,
            dequant_fp8_state_dict,
        )

        weight_key = "model.layers.0.q_proj.weight"
        scale_key = "model.layers.0.q_proj.weight_scale_inv"
        index = {
            "weight_map": {
                weight_key: "model-00001.safetensors",
                scale_key: "model-00001.safetensors",
            }
        }
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))

        sd = {weight_key: torch.randn(256, 512, dtype=torch.bfloat16)}

        # Step 1: prepare -- change dtype + add scale placeholder
        sd = _prepare_fp8_state_dict(sd, str(tmp_path))
        assert sd[weight_key].dtype == torch.float8_e4m3fn
        assert scale_key in sd

        # Simulate dcp.load -- fill with data
        sd[weight_key] = torch.zeros(256, 512, dtype=torch.float8_e4m3fn)
        sd[scale_key] = torch.ones(2, 4, dtype=torch.float32)

        # Step 2: dequant
        sd = dequant_fp8_state_dict(sd, target_dtype=torch.bfloat16)
        assert sd[weight_key].dtype == torch.bfloat16
        assert scale_key not in sd

    def test_full_flow_single_file_fp8_to_bf16(self, tmp_path):
        from safetensors.torch import save_file

        from areal.experimental.models.archon.fp8_checkpoint import (
            _detect_fp8_checkpoint,
            _prepare_fp8_state_dict,
            dequant_fp8_state_dict,
        )

        weight_key = "model.layers.0.q_proj.weight"
        scale_key = "model.layers.0.q_proj.weight_scale_inv"

        original_bf16 = torch.randn(256, 512, dtype=torch.bfloat16)
        weight_fp8 = original_bf16.to(torch.float8_e4m3fn)
        scale_inv = torch.ones(2, 4, dtype=torch.float32)
        save_file(
            {weight_key: weight_fp8, scale_key: scale_inv},
            tmp_path / "model.safetensors",
        )

        assert _detect_fp8_checkpoint(str(tmp_path)) is True

        sd = {weight_key: torch.empty(256, 512, dtype=torch.bfloat16)}
        sd = _prepare_fp8_state_dict(sd, str(tmp_path))
        assert sd[weight_key].dtype == torch.float8_e4m3fn
        assert scale_key in sd

        sd[weight_key] = weight_fp8
        sd[scale_key] = scale_inv

        sd = dequant_fp8_state_dict(sd, target_dtype=torch.bfloat16)
        assert sd[weight_key].dtype == torch.bfloat16
        assert scale_key not in sd
