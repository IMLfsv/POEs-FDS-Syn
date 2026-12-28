import hashlib
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

POE = "AllenPu/POEs/b4c0789d04a74f4269bb597783316963389b9b38/codes/adience_poe"
DIR = "YyzHarry/imbalanced-regression/a6fdc45d45c04e6f5c40f43925bc66e580911084/imdb-wiki-dir"
SOURCES = {
    "poe/__init__.py": (POE, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    "poe/probordiloss.py": (POE, "81f3c2ccf9562d1dec439c0be157a62fba8ed7f2019e3240b959cdde3cfb24b8"),
    "poe/vgg.py": (POE, "4048f2398fa32b37a22ad1ee040e8f8df592d5f4f526918217799f4200f53078"),
    "fds.py": (DIR, "88c442e733aad1e3c90a6c8e25137b90beb6b9ddce615945118dcb0c3f7afd84"),
    "utils.py": (DIR, "597a37753d46c7199127a78d2f26548a3ab2359a10d3b028b11f253af29e2f10"),
}


def download(path):
    try:
        with urlopen(f"https://raw.githubusercontent.com/{path}", timeout=30) as response:
            return response.read()
    except (URLError, TimeoutError):
        owner, repo, commit, filename = path.split("/", 3)
        url = f"https://api.github.com/repos/{owner}/{repo}/contents/{filename}?ref={commit}"
        request = Request(url, headers={"Accept": "application/vnd.github.raw+json"})
        with urlopen(request, timeout=30) as response:
            return response.read()


def fetch(base):
    for filename, (source, expected) in SOURCES.items():
        dest = base / filename
        if dest.exists():
            data = dest.read_bytes()
        elif filename == "poe/__init__.py":
            data = b""
        else:
            data = download(f"{source}/{filename}")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"SHA256 mismatch for {filename}")
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        print(filename)


if __name__ == "__main__":
    fetch(Path(__file__).resolve().parent / "upstream")
