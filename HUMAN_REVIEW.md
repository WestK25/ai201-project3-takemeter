# Human involvement and review status

I directed the project and approved Hacker News and the initial taxonomy in my project brief. This record distinguishes those decisions from personal review and automated checks.

| Area | Recorded status |
| --- | --- |
| Community and initial taxonomy | approved in project brief |
| Label boundaries and representative examples | pending |
| Personal decisions on all 376 AI-assisted annotations | pending |
| Dataset distribution and annotation audit | pending |
| Evaluation and error interpretation | pending |
| Interface and project documentation | pending |

The statuses above come from [the review record](evidence/human_review.json). Later personal reviews remain pending because their completion has not been confirmed.

I used Codex for implementation, annotation assistance, evaluation and automated interface tests. I used Claude for the second-pass annotation audit (a blind re-label of all 300 comments and adjudication of 67 disagreements) and for re-deriving the reported metrics from raw predictions. Those activities are disclosed in [README.md](README.md) and in the [annotation quality audit](evidence/annotation_quality_audit.md). They are automated checks, recorded separately from the personal reviews in the table above.

The audit's clear-error rows (such as `hn_50042531`) and Codex's earlier flag on `hn_50041348` are recommendations for human adjudication. The locked labels and reported metrics are unchanged.
