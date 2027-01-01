import pytest

from xfuser.config.args import FlexibleArgumentParser, xFuserArgs


@pytest.mark.parametrize("register", [xFuserArgs.add_cli_args, xFuserArgs.add_runner_args])
def test_spd_cli_preserves_explicit_stage_scales(register):
    parser = register(FlexibleArgumentParser())
    args = xFuserArgs.from_cli_args(
        parser.parse_args(
            ["--model", "m", "--use-spd", "--spd-scales", "0.25", "0.5", "1", "--spd-tolerance", "0.05"]
            + ["--spd-full-steps", "3"]
        )
    )

    assert args.use_spd
    assert args.spd_scales == (0.25, 0.5, 1.0)
    assert args.spd_tolerance == 0.05
    assert args.spd_full_steps == 3


@pytest.mark.parametrize("tolerance", [float("nan"), float("inf"), -0.1, 0, 1, 1.1])
def test_spd_rejects_invalid_error_tolerance(tolerance):
    with pytest.raises(ValueError, match="spd_tolerance"):
        xFuserArgs(use_spd=True, spd_tolerance=tolerance)


def test_spd_rejects_negative_full_size_steps():
    with pytest.raises(ValueError, match="spd_full_steps"):
        xFuserArgs(use_spd=True, spd_full_steps=-1)


@pytest.mark.parametrize(
    "scales",
    [(), (0, 1), (-0.5, 1), (0.5, 0.5, 1), (1, 0.5), (0.5,), (float("nan"), 1), (float("inf"), 1), (True,)],
)
def test_spd_rejects_invalid_stage_scales(scales):
    with pytest.raises(ValueError, match="spd_scales"):
        xFuserArgs(use_spd=True, spd_scales=scales)


@pytest.mark.parametrize("window", [-1, float("inf"), float("nan")])
def test_spd_rejects_an_invalid_window_scale(window):
    with pytest.raises(ValueError, match="spd_window"):
        xFuserArgs(model="unused", spd_window=window)
