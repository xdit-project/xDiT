from xfuser.compat import lazy_exports

__getattr__, __dir__ = lazy_exports(
    globals(),
    {
        ".fast_attn_state": (
            "get_fast_attn_state",
            "get_fast_attn_enable",
            "get_fast_attn_step",
            "get_fast_attn_calib",
            "get_fast_attn_threshold",
            "get_fast_attn_window_size",
            "get_fast_attn_coco_path",
            "get_fast_attn_use_cache",
            "get_fast_attn_config_file",
            "get_fast_attn_layer_name",
            "initialize_fast_attn_state",
        ),
        ".attn_layer": (
            "xFuserFastAttention",
            "FastAttnMethod",
        ),
        "xfuser.model_executor.fast_attention_calibration": ("fast_attention_compression",),
    },
)
