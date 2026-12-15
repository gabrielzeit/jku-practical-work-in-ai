"""Phase 1 scaffold and environment tests."""

import shutil
import subprocess

import pytest

import airfoil_ml


def test_package_import() -> None:
    """Package imports cleanly and exposes version."""
    assert airfoil_ml.__version__ == "0.1.0"


@pytest.mark.integration
def test_xfoil_binary_available() -> None:
    """XFoil binary is installed and responds to quit command."""
    xfoil_path = shutil.which("xfoil")
    assert xfoil_path is not None, "xfoil binary not found on PATH"
    proc = subprocess.run(
        [xfoil_path],
        input="QUIT\n",
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert proc.returncode == 0
    assert "XFOIL" in proc.stdout.upper()
