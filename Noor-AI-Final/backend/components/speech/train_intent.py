"""(Re)train and save the intent classifier ONCE (owner's training data/templates in stt_model.py).
python train_intent.py [models_dir]   -> models/intent_svm.joblib   (~3-20 min; e5-base embeddings)"""
import sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stt_model as sm
cfg = sm.PipelineConfig(); cfg.model_dir = Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "models")
pipe = sm.BlindAssistantPipeline(cfg)          # sets the entity masker exactly as at run time
t = time.time(); pipe.intent.load_embedder(); pipe.intent.train(); p = pipe.intent.save()
print("saved", p, f"{time.time()-t:.0f}s", {k: v for k, v in pipe.intent.metrics.items() if k != "errors"})
