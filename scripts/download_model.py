"""Fetch and verify the saved checkpoint from the authenticated GitHub release."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json, shutil, subprocess, zipfile
from takemeter.common import ROOT, sha256


def main():
    info = json.loads((ROOT/'artifacts/model_release.json').read_text())
    target = ROOT/'models/takemeter'
    if target.exists():
        if all((target/name).is_file() and sha256(target/name)==digest for name,digest in info['files'].items()):
            print('Existing selected model verified; nothing downloaded.'); return
        raise RuntimeError('Existing model differs from the release; preserve it and choose a clean checkout.')
    cache = ROOT/'.cache'; cache.mkdir(exist_ok=True)
    archive = cache/info['asset']
    subprocess.run(['gh', 'release', 'download', info['tag'], '--repo', info['repository'], '--pattern', info['asset'], '--dir', str(cache), '--clobber'], check=True)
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
