"""Bundle the selected model for a GitHub release, keeping weights out of Git."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json, zipfile
from takemeter.common import ROOT, sha256, save_json

if __name__ == '__main__':
    selection = json.loads((ROOT/'artifacts/model_selection.json').read_text())
    folder = ROOT/'models/takemeter'
    assert sha256(folder/'model.safetensors') == selection['weights_sha256']
    members = sorted(p for p in folder.iterdir() if p.is_file())
    manifest = {p.name:sha256(p) for p in members}
    archive = ROOT/'.cache/takemeter-model.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as out:
        for p in members: out.write(p, 'takemeter/'+p.name)
    save_json(ROOT/'artifacts/model_release.json', {'repository':'WestK25/ai201-project3-takemeter',
              'tag':'v1.0.0', 'asset':archive.name, 'archive_sha256':sha256(archive),
              'weights_sha256':selection['weights_sha256'], 'files':manifest,
              'visibility':'public; the release asset downloads over HTTPS without a GitHub login'})
    print(f'Model archive: {archive.stat().st_size:,} bytes; per-file checksums saved.')
