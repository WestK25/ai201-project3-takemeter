# My independent annotation plan

I prepared 36 real comments, with 12 examples per AI-assisted reference label. I have not obtained a second person's labels, so I am not claiming this bonus yet.

I will give another person `data/inter_annotator_blind.csv` and the definitions and boundary rules in `planning.md`. I will not show `primary_label`, predictions, or annotation notes before they finish. They should label every row independently with `analysis`, `reasoned_opinion`, or `reaction`, without AI assistance, and return the CSV. I will record who labeled it and when, with their consent; I will not invent their identity or responses.

I will join their returned labels to `data/inter_annotator_sample.csv` by `id`, never by row position, preserving the reference labels. Then I will run:

```bash
source .venv/bin/activate
python scripts/compute_agreement.py
```

The script requires the entire sample to be labeled and at least 30 examples. It rejects invalid labels and duplicate IDs. It reports agreement percentage, Cohen's kappa, individual disagreements, and counts by disagreement pair. With blank or incomplete labels, it reports PENDING and no made-up agreement score. A degenerate kappa is reported as null rather than a misleading number.

My primary labels were AI-assisted. Agreement with one independent person is informative, but it is not agreement between two independently labeling humans. If the instructor requires two human annotators, I will obtain both sets independently before claiming that interpretation of the bonus.
