"""Fetch and verify the three original MATLAB files, preserving partial downloads."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
PROJECT = 'https://data.matr.io/1/projects/5c48dd2bc625d700019f3204'
MIRROR = 'https://huggingface.co/datasets/bsebench-org/severson-2019-raw/resolve/main/'


def fetch(entry):
    dest = RAW / entry['path']
    source = dest if dest.exists() else dest.with_suffix('.mat.part')
    if not dest.exists() and (not source.exists() or source.stat().st_size < entry['size']):
        subprocess.run(['curl', '-fLsS', '--retry', '3', '-C', '-', '-o', str(source),
                        MIRROR + dest.name + '?download=true&t=' + str(int(time.time()))], check=True)
    with source.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != entry['sha256']:
        raise ValueError(f'Checksum mismatch: inspect {source} before retrying.')
    source.replace(dest)
    print('Verified', dest.name, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--download', action='store_true')
    p.add_argument('--fetch-only', action='store_true')
    args = p.parse_args()
    RAW.mkdir(exist_ok=True, parents=True)
    files = json.loads((ROOT / 'configs/sources.json').read_text())
    try:
        if args.download:
            with concurrent.futures.ThreadPoolExecutor(3) as pool:
                list(pool.map(fetch, files))
        else:
            for entry in files:
                if not (RAW / entry['path']).exists():
                    raise FileNotFoundError(entry['path'])
                fetch(entry)
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        sys.exit(f'{err}\nOpen {PROJECT}, download the three MATLAB batches into {RAW}:\n'
                 + '\n'.join(f['path'] for f in files) + '\nThen run python scripts/setup_data.py')
    if not args.fetch_only:
        subprocess.run([sys.executable, '-m', 'src.preprocessing'], cwd=ROOT, check=True)
