# My TakeMeter plan

## Community and goal

I chose Hacker News because it is public, text-heavy, and full of technical discussions that fit my AI/Computer Engineering interests. Its official Firebase API makes it possible to collect traceable comments without scraping private accounts. I want to distinguish how much a comment supports its position, rather than whether I agree with it or whether it sounds positive.

I directed Codex to implement the workflow. My project brief approves Hacker News and the starting three-label taxonomy. I have not yet completed the later example, result, and interface reviews; I will record those separately instead of presenting automated checks as human review.

## Label definitions and examples

I use these definitions exactly in the zero-shot prompt. These six examples are **synthetic planning examples**, not dataset rows.

- **analysis:** A post/comment that develops a claim through multiple connected reasons, a concrete mechanism or tradeoff, or specific externally checkable evidence, so a reader can follow how the support leads to the conclusion.
  - “Caching saves repeated database reads, but invalidation becomes harder when several writers update the same key. A short TTL limits stale reads at the cost of more misses.”
  - “Moving the compiler pass earlier removes redundant branches before register allocation. That reduces live ranges, so the allocator spills fewer values.”
- **reasoned_opinion:** A post/comment that states a judgment or position and gives at least one meaningful supporting reason, example, or personal experience, but does not develop the support deeply enough to count as full analysis.
  - “I prefer this editor because its keyboard shortcuts are easier for me to remember.”
  - “I would avoid that host; my small site went down twice last week.”
- **reaction:** A post/comment whose main function is approval, disapproval, prediction, emotional response, joke, snark, or unsupported judgment, with little or no substantive reasoning offered.
  - “This launch is a complete disaster.”
  - “Finally, something useful!”

## Hardest anticipated edge case and decision rule

I expect the hardest boundary to be a confident technical opinion with one plausible reason. I will look for actual support in the comment itself. If I can identify a linked causal explanation, a concrete tradeoff, or evidence explicitly tied to a conclusion, I will use analysis. One meaningful but undeveloped reason or personal experience will be reasoned_opinion. Unsupported reactions, rhetorical questions, jokes, and conclusions without support will be reaction. Length, technical vocabulary, a link alone, and the word “because” do not decide the label. Quoted text is context; I will label the author's contribution. I will exclude pure information-seeking questions and context-dependent fragments when none of these definitions fits. Factual truth is not verified by this classifier.

I will inspect 36 real comments before full annotation and record any clarified boundaries. I will keep generated stress tests in evidence/label_stress_test.md, outside the training data.

## Collection and annotation plan

I plan to collect a larger candidate pool through https://hacker-news.firebaseio.com/v0/ using top, best, Ask HN, and Show HN stories and their comment trees. I will retain item IDs, story IDs, URLs, and raw API responses, remove dead/deleted comments, clean HTML/entities/whitespace, and remove exact duplicates. I target 270–300 labeled comments from multiple stories, ideally 90–100 per class. I will sample by label only after annotation, never relabel an example merely to balance the classes. I require every class to be at least 20% if the collected pool permits it, and no class above 70%.

I will use an explicitly disclosed AI-assisted initial labeling pass. I will preserve reasoning notes, easy/medium/hard difficulty, exclusions, corrections, and audit counts. I will ask for a representative and difficult-case human review; if it does not occur, that review stays pending. I will not claim independent human gold labels for an AI-assisted dataset.

## Training and evaluation plan

I will stratify 70% train, 15% validation, and 15% test with random_state=42, lock IDs and SHA-256 hashes, and prohibit overlap. This is a comment-level split; related threads may appear in multiple partitions, which limits claims about generalization to unseen stories.

I will fine-tune distilbert-base-uncased locally with Python 3.12, preferring CUDA, then Apple Silicon MPS, then CPU. My starting configuration is learning rate 2e-5, batch size 16, weight decay 0.01, and 3 epochs. I will select checkpoints using validation macro-F1. If the first validation run underfits, I may extend a separately recorded run to at most 10 epochs with patience 3, or try learning rate 5e-5. I will make this decision before opening test predictions, record every run, and choose by validation macro-F1 alone. I will use a 256-token input limit and report truncation.

I will first make a real Groq request for meta-llama/llama-4-scout-17b-16e-instruct. If the account reports genuine unavailability, I will retain its sanitized response and use the documented replacement openai/gpt-oss-120b. I will use only definitions and output instructions in the zero-shot prompt: no labeled examples, training data, or test gold labels. Both models will use the same locked test IDs.

I will report accuracy, macro precision/recall/F1, per-class precision/recall/F1/support, and a confusion matrix. Accuracy is easy to explain; macro-F1 gives each class equal weight; per-class recall reveals classes the model misses. I will inspect actual mistakes after final model selection, and use a separate clearly marked challenge set only if fewer than three genuine test errors exist.

My success thresholds are accuracy >= 0.70, macro-F1 >= 0.68, every class F1 >= 0.55, a higher-confidence group that is at least as accurate as the lower-confidence group, and no class above 70%. These are targets, not promises. I will publish results even when targets are missed.

## AI Tool Plan

I will use Codex to stress-test label boundaries with synthetic examples and inspect 36 real comments. I will use AI assistance for initial annotation, followed by consistency, representative, difficult-case, and duplicate audits. I will use Codex to compare all actual errors and suggest patterns supported by counts. I will distinguish Codex's inspection from my own human review, and I will revise or confirm proposed interpretations only after I actually review the evidence.

## Planned delivery

I will preserve planning-before-data chronology in Git, provide a reproducible pipeline and pinned environment, and prepare a 3–5 minute script with actual predictions. I will leave the video link blank until recording. I will plan stretch implementation in a separate later commit before building those features.

## Resource adjustment before training

I found that this Mac has 8 GB of unified memory and very little free disk space. Before looking at any test predictions, I changed the training execution to one run with at most 10 epochs, patience 3 on validation macro-F1, learning rate 2e-5, microbatch size 4 and four accumulation steps (effective batch size 16). I enabled gradient checkpointing and will retain only the best validation checkpoint. This avoids keeping several complete model copies and gives the small dataset enough optimization steps; the test set still plays no role in selection. I use a local symlink for the selected model instead of duplicating its weights.

## Stretch Feature Plan

I will measure confidence calibration on the locked test predictions after model selection using five fixed probability bins, counts, mean confidence, bin accuracy, signed gaps, and expected calibration error. I will preserve the raw probabilities and show a reliability plot; I will not tune confidence on the test set.

I will examine all actual mistakes and quantify label-confusion, length, and difficulty patterns. These are descriptive findings from a small test set, not proven causal explanations. I will build a Gradio interface around the saved model, exercise it through the real local HTTP API, record correct and incorrect demo outputs, and stop the server after testing.

I will prepare a stratified 36-comment inter-annotator sample with blank second-person labels and an agreement/kappa script. I will keep the reference labels hidden from the independent labeling sheet and leave this bonus pending until another person actually completes it.

### Memory recovery before model selection

The first MPS run finished three epochs, then exhausted Metal memory during epoch four. I preserved its configuration, history, and checkpoint as a failed run. I will repeat the same predeclared optimization with fixed 256-token padding and clear unused MPS cache after each epoch, limiting changing tensor shapes. This is a resource correction, not a choice based on test results. Failed runs will be excluded from final selection.
