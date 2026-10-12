# My label stress tests

I used Codex to generate these **synthetic** boundary cases before full annotation. They are not Hacker News comments and never enter the training, validation, or test CSVs. The review here is Codex's inspection; my own confirmation is recorded separately.

| Synthetic comment | Proposed label | Boundary I am testing |
|---|---|---|
| This database is garbage. | reaction | Strong tone supplies no support. |
| This database is garbage because it is terrible. | reaction | “Because” followed by a synonym is not a meaningful reason. |
| I avoid this database because my import crashed twice. | reasoned_opinion | One meaningful personal experience supports a judgment. |
| Imports run in one transaction, so a single malformed row aborts the batch. Staging rows first lets me validate them before committing, trading extra storage for recoverability. | analysis | A mechanism and concrete tradeoff link evidence to a choice. |
| Great, another benchmark: https://example.com. | reaction | A URL alone does not establish evidential support. |
| This benchmark reports 40 ms for A and 80 ms for B under the same workload, so A halves latency in that test. | analysis | A short comparison can be analysis when evidence is tied to a conclusion. |
| Someone wrote “caching reduces database reads but risks stale state.” What nonsense. | reaction | The quoted person's analysis is not the author's reasoning. |
| I like this library; its API is familiar. | reasoned_opinion | A compact but meaningful reason needs no technical depth. |
| Will this library support ARM next year? | exclude | Pure information-seeking questions sit outside the target labels. |
| AI will replace this product, so selling it now makes sense. | reasoned_opinion | A speculative premise still supplies one reason; I do not score truth. |

I kept the original three definitions. I made the operational rules explicit: inspect the author's contribution, require a reason that adds information, and do not use length, tone, technical terms, or links as automatic labels.
