"""Local Gradio interface for the selected, saved TakeMeter model."""
import argparse
import json
from functools import lru_cache
import gradio as gr
from takemeter.common import ROOT, TAXONOMY
from takemeter.inference import Predictor

@lru_cache(maxsize=1)
def get_predictor():
    return Predictor()

def classify(text):
    try:
        result = get_predictor().predict(text)
    except (ValueError, FileNotFoundError) as exc:
        raise gr.Error(str(exc)) from exc
    note = 'The first 256 tokens were used; the end of this comment was truncated.' if result['truncated'] else 'The full comment fits within the model’s input limit.'
    return result['predicted_label'], result['confidence'], result['probabilities'], note

def build_ui():
    path = ROOT/'data/demo_examples.json'
    examples = [[item['text']] for item in json.loads(path.read_text())] if path.exists() else []
    with gr.Blocks(title='TakeMeter') as demo:
        gr.Markdown('# TakeMeter\nHow much does this comment develop its reasoning?')
        gr.Markdown('\n\n'.join(f'**{name}:** {definition}' for name, definition in TAXONOMY.items()))
        text = gr.Textbox(label='Post or comment', lines=7, placeholder='Paste a comment to classify…')
        button = gr.Button('Classify', variant='primary')
        with gr.Row():
            label = gr.Textbox(label='Predicted label')
            confidence = gr.Number(label='Softmax confidence (0–1)', precision=4)
        probabilities = gr.Label(label='Class probabilities', num_top_classes=3)
        note = gr.Markdown()
        button.click(classify, inputs=text, outputs=[label, confidence, probabilities, note], api_name='classify')
        if examples: gr.Examples(examples, inputs=text)
        gr.Markdown('This model classifies support in the wording. It does not verify factual truth. Confidence is a model score, not a guarantee of correctness.')
    return demo.queue(default_concurrency_limit=1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=7860)
    args = parser.parse_args()
    build_ui().launch(server_name='127.0.0.1', server_port=args.port, show_error=True)
