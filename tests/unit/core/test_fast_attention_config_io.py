from xfuser.core.fast_attention import FastAttnMethod
from xfuser.core.fast_attention.utils import load_config_file, save_config_file


def test_fast_attention_config_file_round_trip(tmp_path):
    expected = [
        [FastAttnMethod.FULL_ATTN, FastAttnMethod.OUTPUT_SHARE],
        [FastAttnMethod.RESIDUAL_WINDOW_ATTN_CFG_SHARE, FastAttnMethod.FULL_ATTN_CFG_SHARE],
    ]
    config_path = tmp_path / "nested" / "fast_attn.json"

    save_config_file(expected, str(config_path))

    assert load_config_file(str(config_path)) == expected
