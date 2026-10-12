"""Launch the actual app, call its HTTP API, and close it cleanly."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json, socket, time
import requests
from gradio_client import Client
from app import build_ui
from takemeter.common import ROOT, save_json, sha256

def main():
    examples = json.loads((ROOT/'data/demo_examples.json').read_text())
    demo = build_ui()
    results = []
    try:
        demo.launch(server_name='127.0.0.1', server_port=7860, prevent_thread_lock=True, quiet=True)
        response = requests.get('http://127.0.0.1:7860', timeout=15)
        response.raise_for_status()
        client = Client('http://127.0.0.1:7860', verbose=False)
        for item in examples:
            label, confidence, probabilities, note = client.predict(item['text'], api_name='/classify')
            assert label == item['predicted_label']
            assert abs(confidence-item['confidence']) <= 0.000051  # UI displays four decimal places
            results.append(dict(id=item['id'], predicted_label=label, confidence=confidence, probabilities=probabilities, note=note, status='PASS'))
        rejected_empty = False
        try: client.predict('   ', api_name='/classify')
        except Exception as exc:
            rejected_empty = 'nonempty comment' in str(exc)
        assert rejected_empty, 'Empty input did not produce the intended error'
    finally:
        demo.close()
    with socket.socket() as sock:
        stopped = sock.connect_ex(('127.0.0.1', 7860)) != 0
    assert stopped, 'Gradio socket remains open'
    save_json(ROOT/'evidence/interface_smoke_test.json', dict(status='PASS', url='http://127.0.0.1:7860', http_status=response.status_code,
        examples=results, empty_input_rejected=rejected_empty, process_stopped_cleanly=stopped,
        deployment='Local Gradio server; stopped after smoke test as requested',
        weights_sha256=sha256(ROOT/'models/takemeter/model.safetensors'), checked_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    print(f'PASS: {len(results)} HTTP predictions, empty input rejection, clean shutdown.')

if __name__ == '__main__': main()
