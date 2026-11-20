"""Resolve the Huawei MaaS credential only when an online role needs it."""

from getpass import getpass
import os
import subprocess
import sys


def read_key(*, interactive=True):
    key = os.environ.get("MAAS_API_KEY", "").strip()
    if key:
        return key
    if sys.platform == "darwin":
        result = subprocess.run(
            [
                "/usr/bin/security",
                "find-generic-password",
                "-s",
                "memory-harness.huawei-maas",
                "-a",
                "MAAS_API_KEY",
                "-w",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    if interactive and sys.stdin.isatty():
        key = getpass("MaaS key: ").strip()
        if key:
            return key
    raise ValueError("缺少华为云密钥，请设置 MAAS_API_KEY 或在交互终端隐藏输入。")
