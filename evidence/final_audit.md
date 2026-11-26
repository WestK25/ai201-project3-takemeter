# My rubric self-audit

I used Codex to run this evidence-based self-audit. It does not award my grade.

| Item | Points | Status | Evidence |
|---|---:|---|---|
| Label Taxonomy | 3 | PASS | README taxonomy, two examples per label, planning boundary rules |
| Annotated Dataset | 4 | PENDING | 300 real source-linked rows; validator and provenance tests; 100/100/100 balance; 50 hard cases; three README cases. Technical checks passed. Personal review of the annotation pool is pending. |
| Fine-Tuning Pipeline | 2 | PASS | Completed MPS training history; validation-only epoch selection; live saved-model inference test |
| Baseline Comparison | 2 | PASS | Actual Scout 404 evidence; gpt-oss-120b replacement; zero-shot prompt; identical 45 test IDs |
| Evaluation / Error Analysis | 5 | PASS | Actual accuracy, per-class precision/recall/F1, Markdown/PNG matrix, four real detailed errors, quantified pattern; quality targets honestly missed |
| planning.md | 4 | PASS | Planning commit b9d7330 precedes final dataset commit 1c1103d; stretch plan commit 1407b6b precedes implementation |
| AI Usage / Spec Reflection | 2 | PASS | First-person AI disclosure with concrete annotation, stress-test and error-analysis examples; honest pending personal review; Scout divergence |
| Demo Recording | 3 | PENDING | PENDING — recording required; README retains the video placeholder and application instructions; verified interface examples are preserved |
| Confidence Calibration | 1 stretch | PASS | Five fixed bins, count/mean/accuracy/gap, ECE, raw probabilities and validated plot |
| Error Pattern Analysis | 1 stretch | PASS | All 16 errors counted; 9/15 middle-class failures; length, quote and difficulty groups; causal claims avoided |
| Deployed Interface | 1 stretch | PASS | Gradio locally launched and tested over HTTP, four predictions, empty-input rejection, clean stop. This is local deployment; persistent public hosting is not claimed. |
| Inter-Annotator Reliability | 1 stretch | PENDING | PENDING — actual independent second-person labels required; 36 real rows, blind sheet and tested kappa tool prepared |

Required: 18/25 points supported; 7 pending across the annotation review and demo categories. Stretch: 3/4 implemented and tested; 1 pending for independent labels.

Tests: 52 passed, 0 failed, 0 skipped. Secret scan: PASS.

PENDING; approval of the original brief is recorded, later personal reviews are not fabricated.

Self-audit against the supplied rubric, not an awarded grade. Interface point uses local deployment; public-hosting interpretation requires additional work.
