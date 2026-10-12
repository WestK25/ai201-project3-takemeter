from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json
from takemeter.inference import Predictor
p=argparse.ArgumentParser();p.add_argument('text');args=p.parse_args()
print(json.dumps(Predictor().predict(args.text),indent=2))
