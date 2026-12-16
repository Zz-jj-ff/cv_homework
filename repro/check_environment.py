"""Read-only environment diagnostics. No model downloads or API calls."""

import sys
import os
from importlib import metadata
from pathlib import Path
from shutil import which

print("Python", sys.version.split()[0], "reference 3.10.20")
for line in Path(__file__).with_name("constraints.txt").read_text().splitlines():
    package, expected = line.split("==")
    try:
        actual = metadata.version(package)
    except metadata.PackageNotFoundError:
        actual = "missing"
    if actual != expected:
        print("Version difference", package, actual, "reference", expected)
for cmd in ("nvidia-smi", "vulkaninfo", "llama-server"):
    print(cmd, which(cmd) or "not on PATH")
for name in ("objects", "embodiments", "background_texture"):
    folder = Path("assets") / name
    print(folder, "present" if folder.is_dir() else "missing")
print("Vulkan ICD override", os.getenv("VK_ICD_FILENAMES", "system default"))
