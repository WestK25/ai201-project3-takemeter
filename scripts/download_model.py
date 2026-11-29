"""Fetch and verify the saved checkpoint from the public GitHub release."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import shutil
import subprocess
import zipfile

import requests
from takemeter.common import ROOT, sha256


def fetch(info, archive):
    """Download the release asset over HTTPS; fall back to the GitHub CLI if that fails."""
    url = f"https://github.com/{info['repository']}/releases/download/{info['tag']}/{info['asset']}"
    try:
        with requests.get(url, stream=True, timeout=(10, 60)) as response:
            response.raise_for_status()
            with archive.open('wb') as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    output.write(chunk)
    except requests.RequestException as error:
        print(f'Direct download failed ({type(error).__name__}). Trying the GitHub CLI.')
        subprocess.run([
            'gh', 'release', 'download', info['tag'], '--repo', info['repository'],
            '--pattern', info['asset'], '--dir', str(archive.parent), '--clobber',
        ], check=True)


def main():
    info = json.loads((ROOT/'artifacts/model_release.json').read_text())
    target = ROOT/'models/takemeter'
    if target.exists():
        if all((target/name).is_file() and sha256(target/name)==digest for name,digest in info['files'].items()):
            print('Existing selected model verified; nothing downloaded.'); return
        raise RuntimeError('Existing model differs from the release; preserve it and choose a clean checkout.')
    cache = ROOT/'.cache'; cache.mkdir(exist_ok=True)
    archive = cache/info['asset']
    fetch(info, archive)
    if sha256(archive) != info['archive_sha256']: raise ValueError('Archive checksum mismatch')
    staging = cache/'model-extract'
    staging.mkdir(exist_ok=False)
    try:
        with zipfile.ZipFile(archive) as bundle:
            expected = {'takemeter/'+name for name in info['files']}
            if set(bundle.namelist()) != expected: raise ValueError('Unexpected archive members')
            bundle.extractall(staging)
        unpacked = staging/'takemeter'
        for name,digest in info['files'].items():
            if sha256(unpacked/name)!=digest: raise ValueError('Model file checksum mismatch')
        target.parent.mkdir(exist_ok=True)
        shutil.move(str(unpacked), str(target))
    finally:
        shutil.rmtree(staging)
    print('Selected model downloaded and all checksums verified.')

if __name__ == '__main__': main()
