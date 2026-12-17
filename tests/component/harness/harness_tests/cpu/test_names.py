import os

import pytest

from harness.names import (
    NAME_MAX,
    CONFIG_NAME_MAX,
    check_basename_length,
    check_config_name,
    check_roots,
    config_dir,
    data_file_name,
    metrics_file_path,
    parse_data_file_name,
    parse_metrics_file_path,
    parse_rank_log_name,
    parse_tstcase_id,
    path_id_from_file_part,
    path_id_to_file_part,
    rank_log_name,
    tstcase_id,
)


@pytest.mark.parametrize(
    "identifier",
    [
        "pipe.transformer.blocks[0]",
        "call:part/segment",
        "name with spaces",
        "call\0id",
        ".hidden",
        "-first",
        "中文/路径",
        "\ud800",
    ],
)
def test_file_codec_round_trip(identifier):
    encoded = path_id_to_file_part(identifier)

    assert path_id_from_file_part(encoded) == identifier
    assert encoded
    assert not encoded.startswith((".", "-"))
    assert all(character.isascii() and character not in "/\0 :*?[]" for character in encoded)


@pytest.mark.parametrize(
    "part",
    [
        "",
        ".",
        "-name",
        "%",
        "%2",
        "%2f",
        "%41",
        "%FF",
        "%C3",
        "%GG",
        "中文",
        "a+b",
        "a/b",
    ],
)
def test_file_codec_rejects_values_it_cannot_produce(part):
    with pytest.raises(ValueError):
        path_id_from_file_part(part)


def test_file_codec_rejects_empty_identifier():
    with pytest.raises(ValueError):
        path_id_to_file_part("")


@pytest.mark.parametrize(
    ("identifier", "encoded"),
    [
        ("pipe.Transformer_2:5.blocks[-1]", "pipe.Transformer_2@5.blocks{-1}"),
        (".a", "%2Ea"),
        ("-a", "%2Da"),
        ("é", "%C3%A9"),
    ],
)
def test_file_codec_encodes_as_fd40_defines(identifier, encoded):
    assert path_id_to_file_part(identifier) == encoded
    assert path_id_from_file_part(encoded) == identifier


@pytest.mark.parametrize(
    "case_id",
    [
        "pipe.transformer.blocks[0]",
        "pipe.transformer.blocks[-1]",
        ".first",
        "-first",
        "case:name+suffix",
        "a/b",
        "中文",
        "\udfff",
    ],
)
def test_case_id_round_trip(case_id):
    test_id = tstcase_id("config-1.0", case_id)

    assert parse_tstcase_id(test_id) == ("config-1.0", case_id)


@pytest.mark.parametrize("case_id", ["pipe.transformer_2:5[0]", "pipe.transformer.blocks[-1]", "Pipe.X"])
def test_case_id_leaves_allowed_ascii_unchanged(case_id):
    assert tstcase_id("config", case_id) == f"config/{case_id}"


@pytest.mark.parametrize(("case_id", "part"), [("pipe.é", "pipe.+C3+A9"), ("a/b", "a+2Fb")])
def test_case_id_encodes_other_characters_as_pi50_defines(case_id, part):
    assert tstcase_id("config", case_id) == f"config/{part}"


@pytest.mark.parametrize("part", ["", "+", "+2", "+2f", "+41", "+FF", "+C3", "+GG", "中文", "a/b"])
def test_case_id_rejects_values_it_cannot_produce(part):
    with pytest.raises(ValueError):
        parse_tstcase_id(f"config/{part}")


def test_case_id_rejects_empty_identifier():
    with pytest.raises(ValueError):
        tstcase_id("config", "")


@pytest.mark.parametrize("test_id", ["config", "config/part/extra", ".bad/case", "-bad/case"])
def test_case_id_rejects_bad_syntax(test_id):
    with pytest.raises(ValueError):
        parse_tstcase_id(test_id)


@pytest.mark.parametrize(
    "name",
    ["a", "_", "A.b-c_d", "1config", "a" * CONFIG_NAME_MAX],
)
def test_valid_config_names(name):
    assert check_config_name(name) == name


@pytest.mark.parametrize(
    "name",
    ["", ".", "..", ".a", "-a", "a/b", "a:b", "é", "a" * (CONFIG_NAME_MAX + 1), None, 1],
)
def test_invalid_config_names(name):
    with pytest.raises(ValueError):
        check_config_name(name)


def test_ascii_basename_length_boundary():
    assert check_basename_length("a" * NAME_MAX) == "a" * NAME_MAX
    with pytest.raises(ValueError):
        check_basename_length("a" * (NAME_MAX + 1))


def test_cjk_basename_length_boundary():
    assert len(("你" * 85).encode()) == NAME_MAX
    assert check_basename_length("你" * 85) == "你" * 85
    with pytest.raises(ValueError):
        check_basename_length("你" * 85 + "a")


def test_metrics_file_path_ascii_length_boundary(tmp_path):
    case_id = "a" * (NAME_MAX - len(".jsonl"))
    path = metrics_file_path(str(tmp_path), "config", case_id)

    assert len(os.path.basename(path).encode()) == NAME_MAX
    with pytest.raises(ValueError):
        metrics_file_path(str(tmp_path), "config", case_id + "b")


def test_metrics_file_path_cjk_length_boundary(tmp_path):
    case_id = "a" * 6 + "你" * 27
    path = metrics_file_path(str(tmp_path), "config", case_id)

    assert len(path_id_to_file_part(case_id).encode()) == NAME_MAX - len(".jsonl")
    assert len(os.path.basename(path).encode()) == NAME_MAX
    with pytest.raises(ValueError):
        metrics_file_path(str(tmp_path), "config", case_id + "b")


def test_metrics_file_path_round_trip(tmp_path):
    path = metrics_file_path(str(tmp_path / "metrics"), "config-1", "中文/case")

    assert path == os.path.join(
        config_dir(str(tmp_path / "metrics"), "config-1"),
        path_id_to_file_part("中文/case") + ".jsonl",
    )
    assert parse_metrics_file_path(path) == ("config-1", "中文/case")


# Roots whose names share a prefix are still separate directories (FD10).
@pytest.mark.parametrize(("data_name", "metrics_name"), [("data", "metrics"), ("data", "data2"), ("data2", "data")])
def test_roots_must_be_separate(tmp_path, data_name, metrics_name):
    data = tmp_path / data_name
    metrics = tmp_path / metrics_name
    data.mkdir()
    metrics.mkdir()

    assert check_roots(str(data), str(metrics)) == (
        os.path.realpath(data),
        os.path.realpath(metrics),
    )


@pytest.mark.parametrize("nested_side", ["data", "metrics"])
def test_roots_reject_nesting(tmp_path, nested_side):
    outer = tmp_path / "outer"
    inner = outer / "inner"
    inner.mkdir(parents=True)

    if nested_side == "data":
        roots = (inner, outer)
    else:
        roots = (outer, inner)
    with pytest.raises(ValueError):
        check_roots(*(str(path) for path in roots))


def test_roots_reject_equal_paths_and_symlinks(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(data, target_is_directory=True)

    with pytest.raises(ValueError):
        check_roots(str(data), str(data))
    with pytest.raises(ValueError):
        check_roots(str(data), str(alias))


@pytest.mark.parametrize(("instance", "rank", "expected"), [("B", 12, "B_rank_12.jsonl"), ("A", 0, "A_rank_0.jsonl")])
def test_rank_log_name_round_trip(instance, rank, expected):
    name = rank_log_name(instance, rank)

    assert name == expected
    assert parse_rank_log_name(name) == (instance, rank)


@pytest.mark.parametrize("name", ["C_rank_1.jsonl", "A_rank_-1.jsonl", "A_rank_01.jsonl", "A_rank_1.pt"])
def test_rank_log_name_rejects_bad_names(name):
    with pytest.raises(ValueError):
        parse_rank_log_name(name)


@pytest.mark.parametrize(("instance", "rank"), [("C", 0), ("A", True), ("A", -1), ("A", 1.0)])
def test_rank_log_name_rejects_bad_values(instance, rank):
    with pytest.raises(ValueError):
        rank_log_name(instance, rank)


@pytest.mark.parametrize(
    ("instance", "rank", "call_id", "content_id"),
    [
        ("A", 3, "call_with_under:scores", "output.pt"),
        ("B", 0, "pipe:1.vae:0.decode:1", "Inputs-2.pt"),
    ],
)
def test_data_file_name_round_trip(instance, rank, call_id, content_id):
    name = data_file_name(instance, rank, call_id, content_id)

    assert parse_data_file_name(name) == (instance, rank, call_id, content_id)


@pytest.mark.parametrize(
    "name",
    [
        "C_1_call_output.pt",
        "A_01_call_output.pt",
        "A_-1_call_output.pt",
        "A_1_call_bad/content.pt",
        "A_1_call",
    ],
)
def test_data_file_name_rejects_bad_names(name):
    with pytest.raises(ValueError):
        parse_data_file_name(name)


@pytest.mark.parametrize(
    ("instance", "rank", "call_id", "content_id"),
    [
        ("C", 0, "call", "output.pt"),
        ("A", True, "call", "output.pt"),
        ("A", -1, "call", "output.pt"),
        ("A", 0, "call", "bad_content.pt"),
        ("A", 0, "", "output.pt"),
    ],
)
def test_data_file_name_rejects_bad_values(instance, rank, call_id, content_id):
    with pytest.raises(ValueError):
        data_file_name(instance, rank, call_id, content_id)


@pytest.mark.parametrize("path", ["config/case.pt", "config.jsonl", ".bad/config.jsonl"])
def test_metrics_file_path_rejects_bad_names(path):
    with pytest.raises(ValueError):
        parse_metrics_file_path(path)
