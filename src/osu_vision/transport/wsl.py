"""Resolve this project's WSL location and private NAT transport address."""

import json
import subprocess
from ipaddress import IPv4Address
from pathlib import PurePath

# Zero outside Windows, where the flag does not exist.
NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def private_ipv4(value: str) -> str:
    address = IPv4Address(value)
    if (
        address.is_unspecified
        or address.is_multicast
        or not address.is_private
    ):
        raise ValueError(
            "Transport requires a specific private or loopback IPv4 address"
        )
    return str(address)


def project_location(root: PurePath) -> tuple[str, str]:
    parts = str(root).replace("\\", "/").strip("/").split("/")
    if len(parts) < 3 or parts[0].lower() not in ("wsl.localhost", "wsl$"):
        raise ValueError(
            "Run with Windows Python from the WSL project's UNC path"
        )
    return parts[1], "/" + "/".join(parts[2:])


def direct_address(distro: str) -> str:
    # `ip route get` consults the routing table; it sends no network packets.
    route = subprocess.check_output(
        [
            "wsl.exe",
            "-d",
            distro,
            "--exec",
            "ip",
            "-j",
            "route",
            "get",
            "1.1.1.1",
        ],
        text=True,
        timeout=10,
        creationflags=NO_WINDOW,
    )
    return private_ipv4(json.loads(route)[0]["prefsrc"])
