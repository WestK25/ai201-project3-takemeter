# My error analysis

I used Codex to inspect the actual incorrect predictions and draft these interpretations. They are hypotheses about failure, not measurements, and HUMAN_REVIEW.md records how the work was divided.

The locked test set contains 16 errors among 45 comments.

| Gold → prediction | Errors | Share of all errors | Share of gold class |
|---|---:|---:|---:|
| reasoned_opinion → reaction | 5 | 31.2% | 33.3% |
| reaction → reasoned_opinion | 4 | 25.0% | 26.7% |
| reasoned_opinion → analysis | 4 | 25.0% | 26.7% |
| analysis → reasoned_opinion | 3 | 18.8% | 20.0% |

| Group | Examples | Errors | Error rate |
|---|---:|---:|---:|
| short_30_words_or_fewer | 22 | 8 | 36.4% |
| over_30_words | 23 | 8 | 34.8% |
| starts_with_quote | 4 | 3 | 75.0% |
| does_not_start_with_quote | 41 | 13 | 31.7% |
| hard_reference_cases | 5 | 4 | 80.0% |
| other_reference_cases | 40 | 12 | 30.0% |

## hn_50052200

Along those same lines, I still don't really understand why so many people call it 110v and 220v when the US hasn't been those voltages for around 100 years and it's been 120v and 240v for about 60 years (it was gradually stepped up the voltage starting in the 1930s).

Reference: **analysis**; prediction: **reasoned_opinion**; confidence: **0.5951**.

Probabilities: analysis=0.2873, reasoned_opinion=0.5951, reaction=0.1177

Why the reference follows the taxonomy: The author challenges the 110/220-volt terminology using specific historical voltage levels and an approximate timeline. That checkable evidence is explicitly tied to the conclusion, which meets analysis even in one paragraph; the classifier does not verify whether the history is true.

AI-drafted interpretation: A plausible explanation is that the opening expression of confusion and the short, conversational wording may have outweighed the dates and evidence. The probabilities show uncertainty rather than a decisive rejection of analysis.

A future improvement: A next step would be to add training examples of concise evidence-backed claims, paired with similarly short unsupported claims, and have people independently review the evidence-versus-opinion boundary.

## hn_50042014

I am happy with my Poco F3 with lineageos. Also converted my moms phone, and works better for sure than that chinese crap bloat

Reference: **reasoned_opinion**; prediction: **reaction**; confidence: **0.5865**.

Probabilities: analysis=0.0436, reasoned_opinion=0.3699, reaction=0.5865

Why the reference follows the taxonomy: The recommendation is supported by the author’s own phone use and experience converting a family member’s phone, including a brief performance comparison. That is a meaningful personal reason without an extended mechanism, so the reference is reasoned_opinion.

AI-drafted interpretation: A plausible explanation is that the emotive closing language and positive opening may have led the model to emphasize sentiment over the supporting experience. This is a hypothesis from the text, not an attribution measurement.

A future improvement: A next step would be to add examples that keep personal experience constant while varying positive, negative, and neutral wording, then validate whether the model relies less on sentiment.

## hn_50048156

My interpretation of this is something like: if LLMs are to be mega useful token counts need to increase by many orders of magnitude -> broad adoption (and spending) would require token costs to drop by many orders of magnitude -> before the common folk get mega useful tools existing GPUs will be worthless

Reference: **analysis**; prediction: **reasoned_opinion**; confidence: **0.4969**.

Probabilities: analysis=0.4228, reasoned_opinion=0.4969, reaction=0.0802

Why the reference follows the taxonomy: The comment explicitly links usefulness to larger token volumes, broad adoption to lower token prices, and those economics to the claimed obsolescence of current GPUs. Multiple connected causal steps meet analysis even though the prediction is speculative.

AI-drafted interpretation: A plausible explanation is that the hedged opening and compact arrow notation may have made the model treat the causal chain as a loosely supported opinion. Confidence is low enough that this is a useful borderline example.

A future improvement: A next step would be to add compact causal-chain examples in both prose and arrow notation, with counterexamples that merely list opinions, and compare them on a new validation set.

## hn_50052549

> And when it comes to customer support things become even sadder looking. One or two guys in a Discord chatroom cannot support a global user base, especially when those two guys are hunting for underage children to speak to on Discord (yes, I have seen what vibe coders do). > Instead of hurling hate speech and bile at thousands of software engineers who lead innovation at large companies (Adobe, Autodesk, Maxxon, Celsys, and others), show them some gratitude for their efforts. They are the engineers who innovate and everyone else follows. Just because they work at a big company doesn't mean they are committing human rights abuses. We have a generation brainwashed by envy and hate instead of urging everyone to be greater and bigger. I mean okay vibe coded photoshop clones is one thing but arguing your enemies are pedos and you're good guys that deserve all the gratitude in the world is not a great way to make an argument. There are many good valid points in the whole insanity of the whole trend imo but this article drifts a LOT.

Reference: **reasoned_opinion**; prediction: **analysis**; confidence: **0.8636**.

Probabilities: analysis=0.8636, reasoned_opinion=0.1036, reaction=0.0327

Why the reference follows the taxonomy: The long initial passages are quotations. The author’s own contribution judges the article’s argumentative style, explains that accusation and self-praise weaken it, and briefly acknowledges valid points. That support is meaningful but not deeply developed, so the reference label stays reasoned_opinion under the author-contribution rule.

AI-drafted interpretation: A plausible explanation is that quoted length and argumentative vocabulary may have inflated the model’s estimate of reasoning depth. The 0.86 confidence makes this a clear overconfident boundary error; this single prediction cannot prove that quotes caused it.

A future improvement: A next step would be to preserve quotation boundaries in preprocessing and add contrastive quote-heavy examples labeled by the author’s contribution. Any new preprocessing would need a new train/validation experiment and a fresh untouched test set.

Post-hoc descriptive patterns from 45 comments. Mechanism explanations are hypotheses; no statistical or causal claim.
