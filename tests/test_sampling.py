"""--temperature and --seed: reproducible sampling for olmOCR runs."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from olmocr.pipeline import (
    TEMPERATURE_BY_ATTEMPT,
    sampling_overrides,
    try_single_page,
    vllm_server_command,
)

pytestmark = pytest.mark.xfail(strict=True, reason="skeleton: --temperature/--seed not implemented yet")


def make_args(**kw):
    base = dict(temperature=None, seed=None, max_page_retries=8, target_longest_image_dim=1288,
                guided_decoding=False, server="http://localhost:30000/v1", model="olmocr",
                port=30024, tensor_parallel_size=1, data_parallel_size=1,
                gpu_memory_utilization=None, max_model_len=16384)
    base.update(kw)
    return SimpleNamespace(**base)


class TestSamplingOverrides:
    @pytest.mark.parametrize("attempt", range(len(TEMPERATURE_BY_ATTEMPT) + 2))
    def test_defaults_follow_the_schedule(self, attempt):
        expected = TEMPERATURE_BY_ATTEMPT[min(attempt, len(TEMPERATURE_BY_ATTEMPT) - 1)]
        assert sampling_overrides(make_args(), attempt) == {"temperature": expected}

    def test_temperature_replaces_the_first_attempt_only(self):
        args = make_args(temperature=0.0)
        assert sampling_overrides(args, 0) == {"temperature": 0.0}
        assert sampling_overrides(args, 3) == {"temperature": TEMPERATURE_BY_ATTEMPT[3]}

    def test_seed_is_offset_by_attempt(self):
        args = make_args(seed=1234)
        assert sampling_overrides(args, 0)["seed"] == 1234
        assert sampling_overrides(args, 2)["seed"] == 1236

    def test_seed_zero_is_a_seed(self):
        assert sampling_overrides(make_args(seed=0), 0)["seed"] == 0

    def test_args_without_the_new_fields(self):
        """Callers built before these options existed (e.g. tests' MockArgs)."""
        assert sampling_overrides(SimpleNamespace(), 0) == {"temperature": TEMPERATURE_BY_ATTEMPT[0]}


class TestVllmServerCommand:
    def test_no_seed(self):
        cmd = vllm_server_command("m", make_args())
        assert cmd[:3] == ["vllm", "serve", "m"]
        assert "--seed" not in cmd

    def test_seed_and_passthrough(self):
        cmd = vllm_server_command("m", make_args(seed=7, gpu_memory_utilization=0.85), ["--enforce-eager"])
        assert cmd[cmd.index("--seed") + 1] == "7"
        assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.85"
        assert cmd[-1] == "--enforce-eager"


@pytest.mark.asyncio
async def test_try_single_page_sends_temperature_and_seed():
    sent = {}

    async def fake_apost(url, json_data, api_key=None):
        sent.update(json_data)
        return 500, "stop here"

    query = {"model": "olmocr", "messages": [], "max_tokens": 10, "temperature": 0.0}
    with patch("olmocr.pipeline.build_page_query", AsyncMock(return_value=query)), \
            patch("olmocr.pipeline.apost", side_effect=fake_apost):
        result = await try_single_page(make_args(temperature=0.0, seed=42), "x.pdf", "x.pdf", 1, attempt=0, rotation=0)
    assert result is None
    assert sent["temperature"] == 0.0
    assert sent["seed"] == 42
