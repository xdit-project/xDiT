"""Tests of the xDiT settings of B (instance_b_new.md: 1) and of the field `reference` (instance_b_new.md: 3)."""

import copy
import json
import os

import pytest

from harness.reference_dtype import REFERENCE_DTYPES, make_reference
from harness.settings import InstanceSettings, instance_settings_a, instance_settings_b, merge_settings
from harness.testing.import_probe import probe_imports
from harness.xdit_runner import parse_flags

HARNESS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

# The keys of instance_b_new.md: 1.3, written again, so that a key that the code loses fails a test.
REMOVED_KEYS = """
gemm_config use_fp8_text_encoder fp8_precision_override_prefix_patterns fp8_precision_override_suffix_patterns
use_fp8_gemms use_fp4_gemms use_int8_gemms
cache_method cache_config use_teacache use_fbcache
use_fp8_comms fp8_comms_scale fp8_comms_safety_factor
use_hybrid_attn_schedule hybrid_attn_schedule hybrid_attn_low_precision_backend hybrid_attn_high_precision_backend
num_hybrid_attn_high_precision_steps use_hybrid_gemm_schedule num_hybrid_gemm_high_precision_steps
attention_a2a attention_a2a_hadamard attention_a2a_output ulysses_a2a ulysses_sdma_head_groups
ulysses_sdma_group_streams ulysses_sdma_overlap_qkv
solattn_beta solattn_beta_schedule solattn_tilt_rank sparseattn_block_size mha_v4_kv_splits
use_sparseattn_head_balance use_spargeattn_head_balance
spargeattn_simthreshold spargeattn_cdfthreshold spargeattn_reorder_sequence use_spargeattn_static_block_mask
sol_attn_tau sol_attn_thresh_type sol_attn_kv_splits sol_attn_sink_tokens sol_attn_sink_start
vsa_block_size vsa_top_k vsa_top_k_ratio vsa_drop_rates vsa_prob_threshold vsa_reorder_sequence
use_vsa_static_block_mask use_vsa_first_frame_mask vsa_collect_density
bsa_sparsity bsa_cdf_threshold use_ssta_sparse_text_to_image
vdn_window_backend
""".split()

LAYER_2_KEYS = ["warmup_calls", "num_iterations", "use_torch_compile"]

# The settings of the two entries of index.md: 2.2.3 that matter here, in the order of the entries.
DEFAULT_ENTRY_ARGS = {
    "height": 720,
    "ulysses_degree": 8,
    "use_parallel_vae": True,
    "num_iterations": 1,
    "use_torch_compile": True,
    "attention_backend": "aiter_bf16",
}
QUANTIZED_ENTRY_ARGS = {
    "height": 720,
    "ulysses_degree": 8,
    "use_parallel_vae": True,
    "num_iterations": 1,
    "use_torch_compile": True,
    "attention_backend": "aiter_mxfp6",
    "cross_attention_backend": "aiter_bf16",
    "gemm_quantization": "low=fp4,high=fp6",
    "memory_efficient_replicated_load": True,
}


def merged_settings(args=None, **fields):
    entry = {"name": "config", "model": "some/model", **fields}
    if args is not None:
        entry["args"] = args
    return merge_settings(entry, None)


def settings_b(merged, self_attention_backend="sdpa_efficient", cross_attention_backend=None):
    return instance_settings_b(
        merged, self_attention_backend=self_attention_backend, cross_attention_backend=cross_attention_backend
    )


# The settings.


def test_quantized_entry():
    result = settings_b(merged_settings(QUANTIZED_ENTRY_ARGS))

    assert isinstance(result, InstanceSettings)
    assert list(result.settings["args"].items()) == [
        ("height", 720),
        ("ulysses_degree", 8),
        ("use_parallel_vae", True),
        ("num_iterations", 1),
        ("use_torch_compile", False),
        ("attention_backend", "sdpa_efficient"),
        ("gemm_quantization", "none"),
        ("memory_efficient_replicated_load", True),
        ("warmup_calls", 0),
    ]


def test_default_entry_gets_new_keys_after_those_of_layer_2():
    result = settings_b(merged_settings(DEFAULT_ENTRY_ARGS))

    assert list(result.settings["args"].items()) == [
        ("height", 720),
        ("ulysses_degree", 8),
        ("use_parallel_vae", True),
        ("num_iterations", 1),
        ("use_torch_compile", False),
        ("attention_backend", "sdpa_efficient"),
        ("warmup_calls", 0),
        ("gemm_quantization", "none"),
    ]


def test_settings_without_args():
    assert settings_b(merged_settings()).settings["args"] == {
        "warmup_calls": 0,
        "num_iterations": 1,
        "use_torch_compile": False,
        "attention_backend": "sdpa_efficient",
        "gemm_quantization": "none",
    }


@pytest.mark.parametrize("key", REMOVED_KEYS)
def test_key_is_removed(key):
    result = settings_b(merged_settings({"height": 720, key: "value", "width": 1280}))

    assert result.settings == settings_b(merged_settings({"height": 720, "width": 1280})).settings
    assert key in result.expected_fields


def test_named_cross_attention_backend_replaces_that_of_the_entry():
    args = settings_b(merged_settings(QUANTIZED_ENTRY_ARGS), "sdpa", "sdpa_math").settings["args"]

    assert (args["attention_backend"], args["cross_attention_backend"]) == ("sdpa", "sdpa_math")
    # The replaced key keeps its position.
    assert [key for key in args if key in QUANTIZED_ENTRY_ARGS] == list(QUANTIZED_ENTRY_ARGS)


def test_named_cross_attention_backend_is_added():
    args = settings_b(merged_settings(DEFAULT_ENTRY_ARGS), cross_attention_backend="sdpa").settings["args"]

    assert args["cross_attention_backend"] == "sdpa"


def test_key_with_another_spelling_stays():
    result = settings_b(merged_settings({"cross-attention-backend": "aiter_bf16"}))

    assert result.settings["args"]["cross-attention-backend"] == "aiter_bf16"
    assert "cross_attention_backend" in result.expected_fields


@pytest.mark.parametrize("cross_attention_backend", [None, "sdpa"])
def test_layer_3_changes_no_other_setting(cross_attention_backend):
    kept_args = {
        "nproc_per_node": 4,
        "ulysses_degree": 2,
        "ring_degree": 2,
        "data_parallel_degree": 1,
        "tensor_parallel_degree": 1,
        "text_encoder_tp_degree": 1,
        "use_cfg_parallel": True,
        "vae_dtype": "float32",
        "memory_efficient_replicated_load": True,
        "memory_efficient_sharding": True,
        "a_later_option": [1, {"k": None}],
    }
    changed_args = {**dict.fromkeys(REMOVED_KEYS, "value"), "attention_backend": "a", "gemm_quantization": "fp8"}
    merged = merged_settings({**changed_args, **kept_args}, num_gpus=8, runner="xdit", tags=["t"], revision="r")

    settings = settings_b(merged, cross_attention_backend=cross_attention_backend).settings

    before = instance_settings_a(merged).settings
    assert {**settings, "args": None} == {**before, "args": None}
    assert {key: settings["args"].get(key) for key in kept_args} == kept_args
    set_by_layer_3 = {"attention_backend", "gemm_quantization"}
    if cross_attention_backend is not None:
        set_by_layer_3.add("cross_attention_backend")
    assert set(settings["args"]) == {*kept_args, *LAYER_2_KEYS, *set_by_layer_3}


def test_positional_backend_is_type_error():
    # Only one backend is positional, so that the call has all arguments and only their form is wrong.
    with pytest.raises(TypeError):
        instance_settings_b(merged_settings(), "sdpa", cross_attention_backend=None)


def test_input_stays_unchanged_and_unshared():
    merged = merged_settings({**QUANTIZED_ENTRY_ARGS, "use_teacache": True, "config": {"a": [1]}}, tags=["t"])
    before = copy.deepcopy(merged)

    result = settings_b(merged)
    assert merged == before
    assert list(merged["args"]) == list(before["args"])

    result.settings["args"]["config"]["a"].append(2)
    result.settings["tags"].append("u")
    assert merged == before


# The fields of the rank input that check the settings.


@pytest.mark.parametrize(
    ("cross_attention_backend", "cross_attention_flags"),
    [(None, []), ("sdpa_math", ["--cross_attention_backend", "sdpa_math"])],
)
def test_expected_flags_and_fields(cross_attention_backend, cross_attention_flags):
    merged = merged_settings({**QUANTIZED_ENTRY_ARGS, "use_teacache": True})

    result = settings_b(merged, "sdpa", cross_attention_backend)

    # `use_torch_compile` is False, which gives no flag.
    assert result.expected_flags == [
        *("--model", "some/model"),
        *("--warmup_calls", "0"),
        *("--num_iterations", "1"),
        *("--attention_backend", "sdpa"),
        *cross_attention_flags,
        *("--gemm_quantization", "none"),
    ]
    assert sorted(result.expected_fields) == sorted(
        [*LAYER_2_KEYS, "attention_backend", "cross_attention_backend", "gemm_quantization", *REMOVED_KEYS]
    )


def test_expected_fields_are_dest_names_of_the_xdit_parser():
    # The check of the rank finds a mismatch in each run of B for a name that the parser does not have
    # (instance_a_3_4.md: 3.4.3).
    result = settings_b(merged_settings())

    assert set(result.expected_fields) - vars(parse_flags(result.expected_flags)).keys() == set()


# The field `reference`.


def test_reference_dtypes():
    assert sorted(REFERENCE_DTYPES) == ["bfloat16", "float16", "float32"]


@pytest.mark.parametrize("dtype", REFERENCE_DTYPES)
def test_reference_holds_only_the_dtype_as_strict_json(dtype):
    reference = make_reference(dtype)

    assert reference == {"dtype": dtype}
    assert json.loads(json.dumps(reference, allow_nan=False)) == reference


# Import isolation.


@pytest.mark.parametrize("name", ["settings", "reference_dtype"])
def test_import_does_not_load_torch_or_xfuser(name):
    probe = probe_imports(f"harness.{name}")

    assert probe.files[f"harness.{name}"] == os.path.join(HARNESS_DIR, f"{name}.py")
    assert probe.loaded("torch", "xfuser") == []
