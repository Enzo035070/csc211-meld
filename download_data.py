"""Download the MELD_audio dataset files into data/raw/.

Usage:  python download_data.py

Standard library only. Safe to re-run: files that are already complete are
skipped, interrupted ones are fetched again.
"""
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://huggingface.co/datasets/ajyy/MELD_audio/resolve/main"
RAW_DIR = Path(__file__).parent / "data" / "raw"

# repo path to size in bytes and sha256 from the Hugging Face file listing
FILES = {
    "train.csv": (1105502, None),
    "dev.csv": (120071, None),
    "test.csv": (290841, None),
    "archive/dev.tar.gz": (
        121095370, "1b04cc9368d66a24442666eaa32a8c2da19332fd769c9b1aa02258a605748678"),
    "archive/test.tar.gz": (
        315241247, "aef4ba7ea47a9c2b7653db869fcbc677cb50e795f46ec1e00077a3214de1ee66"),
    "archive/train.tar.gz": (
        1087456563, "ddf650657ed9232b27bd4789adcfc504156df3f87d4b6073c37de637b9f97aa9"),
}


def download(url, dest, size):
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "csc211-meld-setup"})
    with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as f:
        done = 0
        while chunk := response.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            print(f"\r  {done / 1e6:8.1f} / {size / 1e6:.1f} MB", end="", flush=True)
    print()
    part.replace(dest)


def main(base_url=BASE_URL, raw_dir=RAW_DIR, files=FILES):
    raw_dir.mkdir(parents=True, exist_ok=True)
    for remote, (size, _) in files.items():
        dest = raw_dir / Path(remote).name
        if dest.exists() and dest.stat().st_size == size:
            print(f"have  {dest.name}")
            continue
        print(f"fetch {dest.name}")
        download(f"{base_url}/{remote}", dest, size)
        if dest.stat().st_size != size:
            sys.exit(f"{dest.name}: got {dest.stat().st_size:,} bytes, "
                     f"expected {size:,}. Run this again.")
    print(f"\nAll files are in {raw_dir}\nNext: python prepare_data.py")


if __name__ == "__main__":
    main()
