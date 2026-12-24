from pathlib import PureWindowsPath

import pytest

from osu_vision.transport.wsl import private_ipv4, project_location


def test_project_location_handles_both_unc_names_and_spaces():
    for server in ("wsl.localhost", "wsl$"):
        root = PureWindowsPath(f"//{server}/Ubuntu/srv/project space")
        assert project_location(root) == ("Ubuntu", "/srv/project space")


def test_project_location_rejects_non_wsl_paths():
    with pytest.raises(ValueError):
        project_location(PureWindowsPath("C:/projects/osu"))


@pytest.mark.parametrize(
    "address",
    ["0.0.0.0", "8.8.8.8", "224.0.0.1", "localhost", "::1"],  # noqa: S104
)
def test_transport_rejects_wildcard_public_and_non_ipv4_addresses(address):
    with pytest.raises(ValueError):
        private_ipv4(address)


@pytest.mark.parametrize("address", ["127.0.0.1", "172.18.0.2"])
def test_transport_accepts_loopback_and_guest_nat_address(address):
    assert private_ipv4(address) == address
