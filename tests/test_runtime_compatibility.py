"""Verify tracing and requirements compatibility without model weights or network."""
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch
from packaging.markers import default_environment
from packaging.requirements import Requirement

from utils import general, torch_utils


def test_missing_jit_trace_uses_eager_model(monkeypatch, caplog):
    model = object()
    traced = Mock()
    monkeypatch.setattr(torch_utils, "torch", SimpleNamespace(jit=SimpleNamespace()))
    monkeypatch.setattr(torch_utils, "TracedModel", traced)

    with caplog.at_level(logging.WARNING):
        result = torch_utils.trace_model_if_supported(model, "cpu", 640)

    assert result is model
    traced.assert_not_called()
    assert "using eager inference instead" in caplog.text


def test_trace_available_preserves_original_behavior(monkeypatch):
    model = object()
    traced = Mock()
    monkeypatch.setattr(torch_utils, "torch", SimpleNamespace(jit=SimpleNamespace(trace=Mock())))
    monkeypatch.setattr(torch_utils, "TracedModel", traced)

    result = torch_utils.trace_model_if_supported(model, "cpu", 640)

    traced.assert_called_once_with(model, "cpu", 640)
    assert result is traced.return_value


def test_no_trace_explicitly_disables_tracing(monkeypatch, caplog):
    model = object()
    traced = Mock()
    monkeypatch.setattr(torch_utils, "torch", SimpleNamespace(jit=SimpleNamespace(trace=Mock())))
    monkeypatch.setattr(torch_utils, "TracedModel", traced)

    assert torch_utils.trace_model_if_supported(model, "cpu", 640, enabled=False) is model
    traced.assert_not_called()
    assert "using eager inference" not in caplog.text


def test_requirements_support_local_torch_versions_and_comments(monkeypatch, tmp_path):
    versions = Mock(side_effect={"torch": "2.16.0+cu132", "packaging": "25.0"}.__getitem__)
    install = Mock()
    monkeypatch.setattr(general.metadata, "version", versions)
    monkeypatch.setattr(general.subprocess, "check_output", install)
    requirements = tmp_path / "requirements.txt"
    requirements.write_text(
        "# Comment\ntorch>=1.7.0,!=1.12.0\npackaging>=20.0  # runtime\n"
        "excluded>=1\nskipped; python_version < '3.0'\n",
        encoding="utf-8",
    )

    general.check_requirements(requirements, exclude=("EXCLUDED",))

    assert [call.args[0] for call in versions.call_args_list] == ["torch", "packaging"]
    install.assert_not_called()


def test_requirements_install_with_current_python(monkeypatch):
    def version(name):
        if name == "missing":
            raise general.metadata.PackageNotFoundError(name)
        return "1.0"

    install = Mock(return_value="installed")
    monkeypatch.setattr(general.metadata, "version", version)
    monkeypatch.setattr(general.subprocess, "check_output", install)

    general.check_requirements(["missing>=2", "old>=2"])

    assert [call.args[0] for call in install.call_args_list] == [
        [sys.executable, "-m", "pip", "install", "missing>=2"],
        [sys.executable, "-m", "pip", "install", "old>=2"],
    ]


def test_torch_numpy_bridge():
    # A successful import alone does not guarantee PyTorch's NumPy ABI works.
    image = np.arange(12, dtype=np.float32).reshape(3, 4)
    tensor = torch.from_numpy(image)
    np.testing.assert_array_equal(tensor.numpy(), image)


def test_intel_macos_numpy_and_opencv_constraints():
    requirements = Path(__file__).resolve().parents[1] / "requirements.txt"
    entries = [
        Requirement(line.split("  #", 1)[0].strip())
        for line in requirements.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]

    def allowed(name, version, system, machine):
        environment = default_environment()
        environment.update(sys_platform=system, platform_machine=machine)
        selected = [r for r in entries if r.name == name and
                    (r.marker is None or r.marker.evaluate(environment))]
        assert selected
        return all(r.specifier.contains(version) for r in selected)

    assert allowed("numpy", "1.26.4", "darwin", "x86_64")
    assert not allowed("numpy", "2.6.0", "darwin", "x86_64")
    assert allowed("opencv-python", "4.11.0.86", "darwin", "x86_64")
    assert not allowed("opencv-python", "4.12.0.88", "darwin", "x86_64")
    for system, machine in (("darwin", "arm64"), ("linux", "aarch64"),
                            ("linux", "x86_64"), ("win32", "AMD64")):
        assert allowed("numpy", "2.6.0", system, machine)
        assert allowed("opencv-python", "4.12.0.88", system, machine)
