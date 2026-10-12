import numpy as np
import pandas as pd
import pytest
from scripts.calibration import summarize
from scripts.compute_agreement import compute


def test_calibration_known_answer_and_endpoints():
    result = summarize([0., .4, .55, .7, .85, 1.], [0, 0, 1, 1, 1, 1])
    assert sum(b['count'] for b in result['bins']) == 6
    assert [b['count'] for b in result['bins']] == [1, 1, 1, 1, 2]
    assert np.isclose(result['ece'], (0+.4+.45+.3+.15)/6)

@pytest.mark.parametrize('confidence,correct', [([], []), ([np.nan], [1]), ([1.1], [1]), ([.5], [2]), ([.5], [])])
def test_calibration_invalid_inputs(confidence, correct):
    with pytest.raises(ValueError): summarize(confidence, correct)


def annotation_frame():
    labels = ['analysis', 'reasoned_opinion', 'reaction'] * 12
    return pd.DataFrame(dict(id=range(36), text=['Real reference placeholder for unit fixture']*36,
                             primary_label=labels, second_annotator_label=labels))

def test_agreement_known_answer():
    frame = annotation_frame()
    assert compute(frame)['cohens_kappa'] == 1
    frame.loc[0, 'second_annotator_label'] = 'reaction'
    result = compute(frame)
    assert result['agreement_percentage'] == pytest.approx(35/36*100)
    assert result['cohens_kappa'] == pytest.approx((35/36-1/3)/(1-1/3))
    assert len(result['disagreements']) == 1


def test_agreement_pending_has_no_score():
    frame = annotation_frame(); frame['second_annotator_label'] = ''
    result = compute(frame)
    assert result['status'] == 'PENDING' and 'cohens_kappa' not in result
    frame.loc[0, 'second_annotator_label'] = 'analysis'
    assert compute(frame)['status'] == 'PENDING'


def test_agreement_invalid_label_and_duplicate():
    frame = annotation_frame(); frame.loc[0, 'second_annotator_label'] = 'fake'
    with pytest.raises(ValueError): compute(frame)
    frame = annotation_frame(); frame.loc[0, 'id'] = 1
    with pytest.raises(ValueError): compute(frame)
