"""MAGI-1.1 variant selection without loading its checkpoint."""

from types import SimpleNamespace

from xfuser.model_executor.models.customized import magi1


class _FakeConfig:
    seen = []

    @classmethod
    def from_json(cls, path):
        cls.seen.append(path)
        runtime = SimpleNamespace(
            load=None,
            t5_pretrained=None,
            vae_pretrained=None,
            t5_device=None,
            window_size=4,
            num_frames=96,
            video_size_h=256,
            video_size_w=448,
            num_steps=8,
            seed=0,
        )
        engine = SimpleNamespace(cp_size=None, cp_strategy=None, pp_size=None, kv_offload=None)
        return SimpleNamespace(
            runtime_config=runtime, model_config=SimpleNamespace(num_query_groups=8), engine_config=engine
        )


def test_released_magi1_1_variants_use_the_24b_config_and_their_own_checkpoint(monkeypatch, tmp_path):
    for name in ("24B_distill_quant", "24B_base"):
        path = tmp_path / "example" / "24B" / f"{name}_config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")

    snapshot = tmp_path / "snapshot"
    monkeypatch.setattr(magi1, "_checkout_root", lambda: tmp_path)
    monkeypatch.setattr(magi1, "_snapshot_dir", lambda: snapshot)
    monkeypatch.setattr(
        magi1,
        "_import_upstream",
        lambda: (_FakeConfig, lambda seed: None, lambda config: None, lambda config: None, None, None, None),
    )
    _FakeConfig.seen.clear()

    for variant, config_name, checkpoint in (
        ("24B_1.1_distill_quant", "24B_distill_quant", "magi1.1/24B_distill_quant"),
        ("24B_1.1_base", "24B_base", "magi1.1/24B_base"),
    ):
        runtime = magi1.Magi1Runtime(variant, world_size=1, t5_device="cpu", kv_offload=False)
        assert _FakeConfig.seen[-1] == str(tmp_path / "example" / "24B" / f"{config_name}_config.json")
        assert runtime.config.runtime_config.load == str(snapshot / "ckpt" / checkpoint)
        assert runtime.config.engine_config.cp_size == 1
