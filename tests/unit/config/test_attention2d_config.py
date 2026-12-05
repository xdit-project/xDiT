"""Attention2D degrees survive both parsers and define the SP process count."""

import pytest

from xfuser.config.args import FlexibleArgumentParser, xFuserArgs
from xfuser.config.config import SequenceParallelConfig


@pytest.mark.parametrize("builder", [xFuserArgs.add_cli_args, xFuserArgs.add_runner_args])
def test_attention2d_cli_degrees_reach_the_parallel_config(builder):
    parser = builder(FlexibleArgumentParser())
    parsed = parser.parse_args(
        [
            "--model",
            "Wan2.1-T2V-1.3B",
            "--ulysses-degree",
            "2",
            "--attn2d-row-degree",
            "2",
            "--attn2d_col_degree=2",
        ]
    )
    args = xFuserArgs.from_cli_args(parsed)
    args.world_size = args.dit_parallel_size = 8
    config = args._build_parallel_config()
    assert config.sp_degree == 8
    assert config.ulysses_degree == 2
    assert config.ring_degree == 1
    assert (config.attn2d_row_degree, config.attn2d_col_degree) == (2, 2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ulysses_degree": 0},
        {"ring_degree": 0},
        {"attn2d_row_degree": 0},
        {"attn2d_col_degree": -1},
    ],
)
def test_nonpositive_sequence_degrees_are_refused(kwargs):
    with pytest.raises(ValueError, match="greater than or equal to 1"):
        SequenceParallelConfig(**kwargs)


def test_attention2d_and_ring_are_mutually_exclusive():
    with pytest.raises(ValueError, match="Attention2D and Ring"):
        SequenceParallelConfig(ring_degree=2, attn2d_row_degree=2)
