"""The committed annotation audit must match its source files and must not
have altered the released labels."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from audit_annotation_quality import build_report  # noqa: E402
from takemeter.common import sha256  # noqa: E402


def _json(path):
    return json.loads((ROOT / path).read_text())


def test_committed_audit_matches_recomputation():
    assert _json('evidence/annotation_quality_audit.json') == json.loads(json.dumps(build_report()))


def test_audit_left_released_labels_unchanged():
    manifest = _json('artifacts/split_manifest.json')
    assert sha256(ROOT / 'data/labeled_posts.csv') == manifest['dataset_sha256']
    assert _json('evidence/annotation_quality_audit.json')['reference_labels_changed'] == 0


def test_blind_labels_cover_dataset_without_reference_columns():
    with open(ROOT / 'data/labeled_posts.csv', newline='', encoding='utf-8') as handle:
        ids = {row['id'] for row in csv.DictReader(handle)}
    rows = _json('evidence/annotation_crosscheck/blind_labels.json')['rows']
    assert {r['id'] for r in rows} == ids and len(rows) == len(ids)
    allowed = {'analysis', 'reasoned_opinion', 'reaction', 'exclude'}
    assert all(r['label'] in allowed for r in rows)
    assert all(set(r) == {'id', 'label', 'confidence', 'runner_up', 'quote_heavy', 'reason'} for r in rows)


def test_adjudications_are_well_formed():
    rows = _json('evidence/annotation_crosscheck/adjudication.json')['rows']
    verdicts = {'reference_supported', 'blind_supported', 'both_defensible', 'neither'}
    assert len({r['id'] for r in rows}) == len(rows) == 67
    for r in rows:
        assert r['verdict'] in verdicts and r['severity'] in {'boundary', 'clear_error'}
        if r['verdict'] == 'reference_supported':
            assert r['best_label'] == r['reference_label']
        if r['verdict'] == 'blind_supported':
            assert r['best_label'] == r['blind_label']
