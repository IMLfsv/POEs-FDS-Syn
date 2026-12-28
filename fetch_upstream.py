"""Download only the upstream Python modules used in the experiment."""

import hashlib
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError

SOURCES = {
    "poe/__init__.py": (
        "https://raw.githubusercontent.com/AllenPu/POEs/b4c0789d04a74f4269bb597783316963389b9b38/codes/adience_poe/poe/__init__.py",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    "poe/probordiloss.py": (
        "https://raw.githubusercontent.com/AllenPu/POEs/b4c0789d04a74f4269bb597783316963389b9b38/codes/adience_poe/poe/probordiloss.py",
        "81f3c2ccf9562d1dec439c0be157a62fba8ed7f2019e3240b959cdde3cfb24b8",
    ),
    "poe/vgg.py": (
        "https://raw.githubusercontent.com/AllenPu/POEs/b4c0789d04a74f4269bb597783316963389b9b38/codes/adience_poe/poe/vgg.py",
        "4048f2398fa32b37a22ad1ee040e8f8df592d5f4f526918217799f4200f53078",
    ),
    "fds.py": (
        "https://raw.githubusercontent.com/YyzHarry/imbalanced-regression/a6fdc45d45c04e6f5c40f43925bc66e580911084/imdb-wiki-dir/fds.py",
        "88c442e733aad1e3c90a6c8e25137b90beb6b9ddce615945118dcb0c3f7afd84",
    ),
    "utils.py": (
        "https://raw.githubusercontent.com/YyzHarry/imbalanced-regression/a6fdc45d45c04e6f5c40f43925bc66e580911084/imdb-wiki-dir/utils.py",
        "597a37753d46c7199127a78d2f26548a3ab2359a10d3b028b11f253af29e2f10",
    ),
}


def fetch(base, opener=urlopen):
    for filename, (url, expected) in SOURCES.items():
        dest = base / filename
        if dest.exists():
            if hashlib.sha256(dest.read_bytes()).hexdigest() == expected:
                print("Verified", filename)
                continue
            raise ValueError(
                f"Unexpected local file {dest}. Move it aside before retrying."
            )
        if expected == hashlib.sha256(b"").hexdigest():
            data = b""
        else:
            try:
                with opener(url, timeout=30) as response:
                    data = response.read()
            except (URLError, TimeoutError):
                owner, repo, commit, path = url.split("githubusercontent.com/")[1].split("/", 3)
                alternate = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}?ref={commit}"
                request = Request(alternate, headers={"Accept": "application/vnd.github.raw+json"})
                with opener(request, timeout=30) as response:
                    data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"SHA256 mismatch for {url}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        print("Fetched", filename)


if __name__ == "__main__":
    fetch(Path(__file__).resolve().parent / "upstream")
