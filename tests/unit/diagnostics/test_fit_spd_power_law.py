"""The power-law fit recovers the law that generated the captured latents."""

import json

import pytest
import torch

from xfuser.core.spectral_progressive_diffusion import idct_2d


@pytest.fixture(scope="module")
def fit_script():
    from scripts.diagnostics import fit_spd_power_law

    return fit_spd_power_law


def capture(path, hw, amplitude, beta, *, channels=(16,), terminal_sigma=0.0, excluded_frames=()):
    """Gaussian latents whose DCT coefficients have the power ``amplitude * frequency**-beta``."""
    h, w = hw
    frequency = torch.hypot(
        torch.arange(h).double()[:, None] / (2 * h),
        torch.arange(w).double()[None] / (2 * w),
    )
    scale = (amplitude * frequency.clamp(min=0.5 / max(h, w)) ** -beta).sqrt()
    noise = torch.randn(1, *channels, h, w, generator=torch.Generator().manual_seed(h), dtype=torch.float64)
    cells = idct_2d(noise * scale).float()
    for frame in excluded_frames:
        cells[:, :, frame] = 100.0
    record = dict(
        representation="sampler_cells",
        cells=cells,
        terminal_sigma=terminal_sigma,
        excluded_frames=list(excluded_frames),
    )
    torch.save(record, path)
    return str(path)


def test_fit_recovers_the_law_from_square_wide_and_video_latents(fit_script, tmp_path, capsys):
    paths = [
        capture(tmp_path / "square.pt", (96, 96), 0.064, 1.5),
        capture(tmp_path / "wide.pt", (64, 128), 0.064, 1.5),
        capture(tmp_path / "video.pt", (64, 64), 0.064, 1.5, channels=(16, 3), excluded_frames=(0,)),
    ]

    fit_script.main(paths)

    result = json.loads(capsys.readouterr().out)
    for law in (result, *result["captures"]):
        assert law["amplitude"] == pytest.approx(0.064, rel=0.1)
        assert law["beta"] == pytest.approx(1.5, abs=0.05)
        assert law["rms_log_error"] < 0.1
    assert [law["grid"] for law in result["captures"]] == [[96, 96], [64, 128], [64, 64]]


def test_fit_refuses_latents_that_still_hold_noise(fit_script, tmp_path):
    with pytest.raises(ValueError, match="needs clean latents"):
        fit_script.main([capture(tmp_path / "noisy.pt", (32, 32), 1.0, 1.0, terminal_sigma=0.1)])


def test_fit_refuses_degenerate_shell_profiles(fit_script):
    with pytest.raises(ValueError, match="non-finite or non-positive shell power"):
        fit_script.fit([(torch.tensor([0.1, 0.2]), torch.tensor([0.0, 1.0]))])
    with pytest.raises(ValueError, match="non-finite or non-positive shell power"):
        fit_script.fit([(torch.tensor([0.1, 0.2]), torch.tensor([float("nan"), 1.0]))])
    with pytest.raises(ValueError, match="at least two distinct frequency shells"):
        fit_script.fit([(torch.tensor([0.2]), torch.tensor([1.0]))])
    with pytest.raises(ValueError, match="no frequency shells"):
        fit_script.fit([(torch.tensor([]), torch.tensor([]))])
