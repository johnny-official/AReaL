from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from areal.utils.logging import getLogger

logger = getLogger("ArchonFP8")

_FP8_BLOCK = 128


def enable_fp8_linear(
    model: nn.Module,
    *,
    exclude_fqns: set[str] | None = None,
    use_triton: bool = True,
) -> None:
    """Enable FP8 blockwise matmul for eligible nn.Linear modules.

    Patches the forward of each eligible nn.Linear to use torchao's
    ``fp8_blockwise_mm`` (on-the-fly FP8 quantization, no weight conversion).
    Must be called on a meta-device model, before parallelism is applied.

    Args:
        model: Model residing on the meta device.
        exclude_fqns: FQN substrings to exclude (remain BF16).
            Defaults to ``{"output", "router", "score"}``.
        use_triton: Use Triton GEMM kernel instead of cuBLAS.
    """
    from torchao.prototype.blockwise_fp8_training.linear import fp8_blockwise_mm

    if exclude_fqns is None:
        exclude_fqns = {"output", "router", "score"}

    converted_count = 0
    total_linear = 0
    for fqn, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        total_linear += 1
        if not _is_eligible(mod, fqn, exclude_fqns):
            continue
        _patch_fp8_forward(mod, fp8_blockwise_mm, use_triton)
        converted_count += 1

    logger.info(
        f"FP8 linear: patched {converted_count}/{total_linear} nn.Linear modules"
    )


def enable_fp8_experts(model: nn.Module, *, use_triton: bool = True) -> None:
    """Enable FP8 blockwise matmul for MoE expert modules."""
    from areal.experimental.models.archon.moe.grouped_experts import GroupedExperts

    converted_count = 0
    skipped_count = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, GroupedExperts):
            continue
        if mod.dim % _FP8_BLOCK != 0 or mod.hidden_dim % _FP8_BLOCK != 0:
            logger.warning(
                f"Skipping FP8 for {name}: dimensions "
                f"({mod.dim}, {mod.hidden_dim}) not {_FP8_BLOCK}-aligned"
            )
            skipped_count += 1
            continue
        mod.use_fp8 = True
        mod.use_triton = use_triton
        converted_count += 1

    logger.info(
        f"FP8 experts: enabled for {converted_count} GroupedExperts modules"
        + (
            f", skipped {skipped_count} (not {_FP8_BLOCK}-aligned)"
            if skipped_count
            else ""
        )
    )


def _is_eligible(mod: nn.Linear, fqn: str, exclude_fqns: set[str]) -> bool:
    for exclude in exclude_fqns:
        if exclude in fqn:
            return False
    if mod.bias is not None:
        return False
    if mod.in_features % _FP8_BLOCK != 0 or mod.out_features % _FP8_BLOCK != 0:
        logger.warning(
            f"Skipping FP8 for {fqn}: dimensions "
            f"({mod.in_features}, {mod.out_features}) not {_FP8_BLOCK}-aligned"
        )
        return False
    return True


def _patch_fp8_forward(mod: nn.Linear, fp8_blockwise_mm, use_triton: bool) -> None:
    """Replace mod.forward with FP8 blockwise matmul (padding + fp8_blockwise_mm).

    Captures ``mod`` (not ``mod.weight``) so FSDP weight swaps are visible
    at call time.
    """

    def _forward(
        x: torch.Tensor,
        _mod: nn.Linear = mod,
        _mm=fp8_blockwise_mm,
        _tri: bool = use_triton,
    ) -> torch.Tensor:
        leading = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1])
        m = x.shape[0]
        pad = (_FP8_BLOCK - m % _FP8_BLOCK) % _FP8_BLOCK
        if pad > 0:
            x = F.pad(x, (0, 0, 0, pad))
        out = _mm.apply(x, _mod.weight, _FP8_BLOCK, x.dtype, _tri)
        if pad > 0:
            out = out[:m]
        return out.view(*leading, -1)

    mod.forward = _forward  # type: ignore[assignment]
