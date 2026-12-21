# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""RFC #1222: the ``model_compilation`` GR switch forces an eager forward.

When ``gr.model_compilation`` is False the CUDA/ROCm platform finalization
must force ``compilation_config.mode`` to ``NONE`` so the model runs without
automatic ``torch.compile``.  The default (True) preserves the historical
compiled path.  The switch is independent of the Beam pool: it applies even
when ``beam_max_width`` is unset.
"""

from __future__ import annotations

import pytest

from types import SimpleNamespace
from typing import Any

from vllm.config import CompilationConfig, CompilationMode
from vllm_gr.platforms import cuda_family

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _config(model_compilation: bool) -> Any:
    """A minimal host carrying the ``model_compilation`` GR setting.

    The flag is placed directly in ``additional_config`` (rather than through
    ``GRConfig.write_to_vllm_config``) so the parse is not served from a stale
    per-config cache.
    """
    return SimpleNamespace(
        additional_config={"vllm_gr": {"gr": {"model_compilation": model_compilation}}},
        compilation_config=CompilationConfig(mode=CompilationMode.VLLM_COMPILE),
    )


def test_model_compilation_false_forces_eager() -> None:
    config = _config(model_compilation=False)
    assert config.compilation_config.mode is CompilationMode.VLLM_COMPILE
    cuda_family.check_and_update_gr_config(config, "CUDA")
    assert config.compilation_config.mode is CompilationMode.NONE


def test_model_compilation_true_preserves_compile() -> None:
    config = _config(model_compilation=True)
    cuda_family.check_and_update_gr_config(config, "CUDA")
    assert config.compilation_config.mode is CompilationMode.VLLM_COMPILE


def test_model_compilation_default_is_compile() -> None:
    # An engine that never sets the flag keeps the historical compiled path.
    config = SimpleNamespace(
        additional_config={"vllm_gr": {"gr": {}}},
        compilation_config=CompilationConfig(mode=CompilationMode.VLLM_COMPILE),
    )
    cuda_family.check_and_update_gr_config(config, "CUDA")
    assert config.compilation_config.mode is CompilationMode.VLLM_COMPILE
