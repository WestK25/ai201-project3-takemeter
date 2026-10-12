# My final TakeMeter status

- Local repository: `/Users/kylewest/Documents/Howard/Courses/Senior Year/AI Course/Project 3/ai201-project3-takemeter`
- GitHub: https://github.com/WestK25/ai201-project3-takemeter (private), branch `main`.
- Dataset: **300** real Hacker News comments; **100 analysis / 100 reasoned_opinion / 100 reaction**; 50 hard cases.
- Locked splits: **210 train / 45 validation / 45 test**, stratified, seed 42.
- Actual baseline: **openai/gpt-oss-120b**. The required Scout request returned HTTP 404 / model_not_found.
- Baseline accuracy: **66.67%**; macro-F1 **0.5894**.
- Fine-tuned DistilBERT accuracy: **64.44%**; macro-F1 **0.6375**.
- Training: Apple MPS; learning rate 2e-5; microbatch 4 × accumulation 4; weight decay 0.01; 9 completed epochs; validation-selected epoch 6.
- Tests: **52 passed / 0 failed / 0 skipped**, plus 0 test errors.
- Required self-audit: **22/25 supported**, **3 points pending for the recording**, no failed criteria.
- Stretch: **3/4 implemented and tested** — calibration, quantified error patterns, and a locally deployed Gradio interface. The interface was stopped cleanly after its HTTP smoke test. I do not claim a persistent public URL.
- Storage at finalization: approximately **11.6 GiB** free.

## What I recovered

I preserved the original planning and setup commits and reused the valid 300-row dataset, raw sources, annotation evidence, and cached base model. The earlier storage shortage caused a failed download and iCloud-evicted packages/Git files. Codex restored the original Git objects with matching hashes and rebuilt only the disposable Project 3 environment. The resumed environment passed imports and pip check; Git fsck passed. The completed download loaded and ran inference. I also recovered from a Groq rate limit using cached responses and pacing, and from MPS memory exhaustion using fixed padding and cache cleanup. Projects 1 and 2 were not modified.

## GitHub delivery

I verified the pushed commit `af68b9b553dab31a797427087c9aa57f56bea412` against remote main, and verified the private release asset by downloading it and checking its SHA-256. The final delivery check is repeated after committing this report so local and remote main agree.

My selected checkpoint is distributed as the private `v1.0.0` GitHub release asset `takemeter-model.zip`, with checksums in artifacts/model_release.json. It is not stored as a huge Git blob. The normal app uses the existing local checkpoint; an authorized fresh checkout can run `python scripts/download_model.py`.

## My genuine remaining steps

1. I personally review the concrete dataset, results, interpretations, interface, README, and audit packet in **HUMAN_REVIEW.md**. My initial community/taxonomy approval is recorded; these later reviews are not fabricated.
2. I record the **3–5 minute demo**, add the real link to README.md, and commit/push that update.
3. If I want the independent-annotation bonus, I obtain actual second-person labels for the 36-row blind sample, then run the agreement script. The second labels remain blank.
4. I ensure the instructor can access the private repository and my video. The interface stretch is a tested local deployment; any separate requirement for persistent public hosting would need that additional deployment.

My original accuracy, macro-F1, and minimum-class-F1 quality targets were missed. Those results are final for this experiment; I do not tune on its test set or revise its labels to improve the score.

## My exact demo command

```bash
cd "/Users/kylewest/Documents/Howard/Courses/Senior Year/AI Course/Project 3/ai201-project3-takemeter"
source .venv/bin/activate
python app.py
```

URL: **http://127.0.0.1:7860**. I stop the app with Ctrl+C after recording.

Demo script: **[DEMO_SCRIPT.md](DEMO_SCRIPT.md)**, located at `/Users/kylewest/Documents/Howard/Courses/Senior Year/AI Course/Project 3/ai201-project3-takemeter/DEMO_SCRIPT.md`.

I can review the full evidence in [README.md](README.md), [the rubric audit](evidence/final_audit.md), [test results](evidence/pytest_results.json), and [recovery notes](evidence/recovery.md).
