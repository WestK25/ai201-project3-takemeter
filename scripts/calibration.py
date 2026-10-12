"""Descriptive reliability analysis; no test-set temperature fitting."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from takemeter.common import ROOT, save_json, sha256


def summarize(confidence, correct):
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if confidence.ndim != 1 or confidence.shape != correct.shape or not len(confidence):
        raise ValueError("Equal nonempty one-dimensional arrays required")
    if not np.isfinite(confidence).all() or not ((confidence >= 0) & (confidence <= 1)).all():
        raise ValueError("Confidence must be finite and within [0, 1]")
    if not np.isin(correct, [0, 1]).all():
        raise ValueError("Correctness must be binary")
    bins = []
    for lo, hi in zip([0, .4, .55, .7, .85], [.4, .55, .7, .85, 1.]):
        mask = (confidence >= lo) & ((confidence <= hi) if hi == 1 else (confidence < hi))
        n = int(mask.sum())
        mean = float(confidence[mask].mean()) if n else None
        acc = float(correct[mask].mean()) if n else None
        bins.append(dict(lower=lo, upper=hi, count=n, mean_confidence=mean, accuracy=acc,
                         gap=None if not n else acc - mean))
    ece = sum(b['count'] / len(confidence) * abs(b['gap']) for b in bins if b['count'])
    order = np.argsort(confidence, kind='stable')
    groups = [order[:len(order)//2], order[len(order)//2:]]
    return dict(n=len(confidence), bins=bins, ece=ece,
                mean_confidence=float(confidence.mean()), accuracy=float(correct.mean()),
                lower_half_accuracy=float(correct[groups[0]].mean()) if len(groups[0]) else None,
                upper_half_accuracy=float(correct[groups[1]].mean()),
                interpretation='Descriptive calibration on the locked test set; no recalibration was fitted.')


def main():
    frame = pd.read_csv(ROOT/'artifacts/finetuned_predictions.csv')
    result = summarize(frame.confidence, frame.correct.astype(int))
    result['predictions_sha256'] = sha256(ROOT/'artifacts/finetuned_predictions.csv')
    save_json(ROOT/'artifacts/calibration.json', result)
    pd.DataFrame(result['bins']).to_csv(ROOT/'artifacts/calibration.csv', index=False)
    frame[['id', 'confidence', 'correct']].to_csv(ROOT/'artifacts/calibration_raw.csv', index=False)
    used = [b for b in result['bins'] if b['count']]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], '--', color='gray', label='Perfect calibration')
    ax.plot([b['mean_confidence'] for b in used], [b['accuracy'] for b in used], 'o-', label='TakeMeter')
    for b in used:
        ax.annotate(f"n={b['count']}", (b['mean_confidence'], b['accuracy']), xytext=(5, 6), textcoords='offset points')
    ax.set(xlabel='Mean softmax confidence', ylabel='Observed accuracy', xlim=(0, 1), ylim=(0, 1.05),
           title=f"Test-set reliability · ECE {result['ece']:.3f}")
    ax.legend(); fig.tight_layout(); fig.savefig(ROOT/'calibration_plot.png', dpi=180); plt.close(fig)
    print(f"Calibration: {result['n']} examples; ECE={result['ece']:.4f}")

if __name__ == '__main__': main()
