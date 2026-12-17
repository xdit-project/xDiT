import email

import pytest

from harness.testing.import_probe import probe_imports


def test_probe_reports_the_loaded_package_and_its_submodules():
    probe = probe_imports("email.mime.text")

    assert probe.loaded("email", "not_a_loaded_package") == ["email"]
    assert "email.mime.text" in probe.submodules("email")
    assert probe.submodules("not_a_loaded_package") == []


def test_probe_gives_the_file_of_each_imported_module():
    probe = probe_imports("email")

    assert probe.files == {"email": email.__file__}


def test_probe_of_missing_module_raises_with_its_name():
    with pytest.raises(RuntimeError, match="no_such_module_for_import_probe"):
        probe_imports("no_such_module_for_import_probe")
