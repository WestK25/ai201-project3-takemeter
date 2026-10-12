# My annotation audit

I used Qwen for 170 initial annotations and Codex for 206 additional initial annotations. Codex also performed a full-text consistency review of 86 Qwen-annotated comments. These are AI reviews; I track my own human review separately.

I retained 300 comments from 32 stories, with 100 examples per label (33.33% each). All 300 labels are AI-assisted. There are 50 hard cases.

Codex inspected 86 full comments, made 26 label corrections in the candidate pool, and retained 79 inspected examples in the dataset. The initial model was qwen/qwen3.8-27b + Codex; the zero-shot baseline uses a different model family.

I checked IDs, missing fields, normalized exact duplicates, source URLs, class balance, and hard-case count. No validation errors remained. I preserve original and corrected labels in separate CSVs.

I removed 0 normalized exact duplicates during collection. The final CSV has no duplicate IDs or normalized exact text. I have not claimed that fuzzy similarity guarantees independence.

## Corrections

- hn_50051846: reasoned_opinion → analysis. A decade of use, price, condition and bootloader support combine into a recommendation with a stated future tradeoff.
- hn_50051494: reaction → analysis. A specific linked commit and the claim about its authorship supply checkable evidence for the negative judgment; factual verification is outside this task.
- hn_50047779: exclude → reaction. Praise followed by an unanswered question does not develop support.
- hn_50052496: analysis → reaction. The long reasoning belongs to the quoted opponent; the author adds ridicule and says the logic is unparseable.
- hn_50052518: reaction → reasoned_opinion. The recommendation includes a brief functional reason and a clunkiness caveat, without a mechanism.
- hn_50044500: reasoned_opinion → analysis. Personal encounters, anticipatory research incentives and a distinction between lobbying and scientists develop a defended position.
- hn_50049573: reasoned_opinion → analysis. A mechanism links detectability, entropy and shared iPhone properties to fingerprint uniqueness.
- hn_50037878: exclude → reaction. A list of liked books states preferences without reasons.
- hn_50031632: reasoned_opinion → analysis. Multiple levels of responsibility and a recurring scapegoating experience support system-wide reform.
- hn_50048714: reasoned_opinion → analysis. The author develops an explicit security-versus-workflow tradeoff and contrasts different audiences.
- hn_50051667: reasoned_opinion → analysis. The code example gives specific checkable support for the claim that macros avoid separate syntax and files.
- hn_50051763: reaction → reasoned_opinion. The exposed unencrypted key is a meaningful reason for the feeling of incompleteness, even though the consequences are not developed.
- hn_50007841: exclude → reasoned_opinion. The concern about oversight includes a substantive misuse scenario in cash-constrained families; it is more than a pure request for information.
- hn_50041644: exclude → reasoned_opinion. The missing-build observation has a specific proposed reason, strict kernel/eBPF requirements, before the follow-up question.
- hn_50042501: reasoned_opinion → analysis. A concrete month, strike count and named targets support the interpretation of retaliation; this is evidence-linked reasoning without a claim that I verified its truth.
- hn_50048866: reasoned_opinion → analysis. Three concrete videos support an observational conclusion about filming access, with an explicit qualification about restricted travel.
- hn_50050430: reasoned_opinion → analysis. Existing darkroom equipment explains the low incremental setup cost, while a two-country plate supply explains the remaining bottleneck.
- hn_50009182: reasoned_opinion → analysis. Specific programs, funding amounts, verification status and a teacher-outcome example develop several connected reasons to support the charity.
- hn_50042530: analysis → reasoned_opinion. The judgment of unsurprising follows one concise subset argument: stopping all network traffic also stops its bots. It does not develop that support further.
- hn_50051769: exclude → reasoned_opinion. The practical goal of learning Korean and the writing-speed constraint give a meaningful reason for a qualified usefulness judgment.
- hn_50041335: exclude → reaction. Gratitude and an invitation to file issues are a supportive response with no substantive reasoning, consistent with other acknowledgments.
- hn_50052599: reasoned_opinion → analysis. Two concrete safety design comparisons support the preference; insulated sleeves are explicitly linked to preventing contact with live pins.
- hn_50007040: reasoned_opinion → reaction. The text repeats admiration and calls the impact tangible without giving a concrete supporting example or developing the scale-versus-impact observation.
- hn_49989929: reasoned_opinion → analysis. The author links ad-supported economics to return visits, then broader tool access to increased copying. The connected causal claims develop the position even if debatable.
- hn_50044336: reasoned_opinion → analysis. The edited article and unchanged URL provide specific checkable evidence for the stated suspicion about removal; the political interpretation is not fact-checked.
- hn_50050148: reasoned_opinion → analysis. The argument connects attestation requirements, security updates, institutional adoption and accelerated device replacement to commercial incentives.

## Limits

I balanced the dataset intentionally, so the label proportions do not estimate real Hacker News prevalence. I evaluate agreement with AI-assisted reference labels, not an objective measure of reasoning quality. Human review and independent inter-annotator agreement must be reported separately.
