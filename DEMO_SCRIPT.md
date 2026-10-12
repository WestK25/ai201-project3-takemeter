# My TakeMeter demo script

I aim for 4 minutes. I complete my review in HUMAN_REVIEW.md before recording, and I do not claim the video is already recorded.

## Before recording

```bash
cd "/Users/kylewest/Documents/Howard/Courses/Senior Year/AI Course/Project 3/ai201-project3-takemeter"
source .venv/bin/activate
python app.py
```

I open **http://127.0.0.1:7860** and keep README.md, artifacts/evaluation_results.json, confusion_matrix.png, and calibration_plot.png ready. These expected outputs came from the current saved checkpoint; small displayed rounding differences are normal.

## 0:00–0:35 — My goal and dataset

“I built TakeMeter to classify reasoning depth in Hacker News comments. I use analysis, reasoned opinion, and reaction. I collected 300 real comments with AI-assisted labels, balanced at 100 each, and locked 210 training, 45 validation, and 45 test examples. I directed the project and used Codex for substantial implementation and analysis.”

## 0:35–2:15 — My live examples

I paste the four inputs below or use their example buttons, then click Classify. I show all class probabilities. I explain a correct example and the final incorrect example using the reference taxonomy, not whether I agree with the comment.

### Example 1: hn_50042531

```text
The US is still responsible for almost 50% of traffic of which the top are Amazon, Google, Microsoft, Cloudlare. https://radar.cloudflare.com/bots
```

Expected prediction: **analysis**. Confidence: **0.5270**. Reference: **analysis**. Correct: **True**.

My explanation: The comment provides a specific statistical claim (50% traffic) and identifies the specific entities responsible (Amazon, Google, etc.), supported by a direct link to the source data.
### Example 2: hn_50046210

```text
I like that the game used real sites of building proposals. The "historic laundromat" is one I immediately spotted.
```

Expected prediction: **reasoned_opinion**. Confidence: **0.4904**. Reference: **reasoned_opinion**. Correct: **True**.

My explanation: The author states a positive judgment about the game's use of real sites and supports it with a specific personal example of recognizing a particular location.
### Example 3: hn_50009901

```text
You are a decent person. Bravo.
```

Expected prediction: **reaction**. Confidence: **0.8149**. Reference: **reaction**. Correct: **True**.

My explanation: A brief compliment without a supporting reason.
### Example 4: hn_50052200

```text
Along those same lines, I still don't really understand why so many people call it 110v and 220v when the US hasn't been those voltages for around 100 years and it's been 120v and 240v for about 60 years (it was gradually stepped up the voltage starting in the 1930s).
```

Expected prediction: **reasoned_opinion**. Confidence: **0.5951**. Reference: **analysis**. Correct: **False**.

My explanation: The author challenges the 110/220-volt terminology using specific historical voltage levels and an approximate timeline. That checkable evidence is explicitly tied to the conclusion, which meets analysis even in one paragraph; the classifier does not verify whether the history is true. I think the opening expression of confusion and the short, conversational wording may have outweighed the dates and evidence. The probabilities show uncertainty rather than a decisive rejection of analysis.

## 2:15–3:05 — My real evaluation

“I fine-tuned DistilBERT on Apple MPS and selected epoch 6 using validation macro-F1. Test accuracy was 64.44% with macro-F1 0.6375. Groq's openai/gpt-oss-120b baseline scored 66.67% accuracy and 0.5894 macro-F1 on the same test set. Scout returned model_not_found, which I saved. Fine-tuning improved macro-F1 but lost one correct prediction overall. My original quality targets were not met.”

I show the Markdown confusion matrix and PNG. “Nine of the fifteen reasoned-opinion examples were misclassified. The middle boundary is the main weakness.”

## 3:05–3:40 — My confidence and limitations

I show calibration_plot.png. “ECE is 0.0648. The higher-confidence half was more accurate, but confidence is not a guarantee, and the highest bin contains only three comments. My labels are AI-assisted, and related stories span splits. I prepared 36 examples for another person to label independently; that bonus remains pending.”

## 3:40–4:15 — My workflow and evidence

I show planning.md and evidence/final_audit.md. I explain the preserved planning-before-data Git history, tests, honest AI usage, and recovery from storage and MPS memory failures. I use the actual human-review status; I do not say I reviewed every row or wrote every line myself.

## After recording

I stop Gradio with Ctrl+C, upload the video, replace `Demo Video: [ADD LINK AFTER RECORDING]` in README.md with the actual link, update the demo criterion, and commit/push that small change. I check that the instructor can access both the private repository and video.
