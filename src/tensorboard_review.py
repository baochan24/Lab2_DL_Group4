"""Export measured historical results to separate TensorBoard runs; optional checkpoint inference."""
import argparse
import csv
import json
from pathlib import Path
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--output", type=Path, default=Path("outputs/tensorboard_review"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    if bool(args.checkpoint) != bool(args.config):
        parser.error("--checkpoint and --config must be supplied together")
    target = args.output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for history in sorted(args.runs.glob("*/history.csv")):
        with SummaryWriter(str(target / history.parent.name)) as w:
            w.add_text("Provenance", str(history) + " | historical epoch metrics, not live batch logs", 0)
            with history.open(encoding="utf-8-sig") as file:
                for row in csv.DictReader(file):
                    e = int(row["epoch"])
                    tl,vl,ta,va = [float(row[k]) for k in ("train_loss","val_loss","train_accuracy","val_accuracy")]
                    for tag,v in [("Loss/train",tl),("Loss/val",vl),("Accuracy/train",ta),("Accuracy/val",va),("Gap/accuracy_pp",100*(ta-va)),("Gap/loss",vl-tl)]:
                        w.add_scalar(tag,v,e)
            config_path = history.parent / "config.json"
            if config_path.is_file():
                cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
                for key in ("learning_rate","batch_size"):
                    if cfg.get(key) is not None:
                        w.add_scalar("Config/"+key,float(cfg[key]),0)
            metrics_path = history.parent / "metrics.json"
            if metrics_path.is_file():
                m = json.loads(metrics_path.read_text(encoding="utf-8-sig"))
                for key in ("training_time_sec","best_epoch"):
                    if m.get(key) is not None: w.add_scalar("Summary/"+key,float(m[key]),0)
                for key in ("accuracy","precision","recall","f1_score","test_loss"):
                    if key in m.get("final_test",{}): w.add_scalar("Test/"+key,float(m["final_test"][key]),0)
    if args.checkpoint:
        import torch
        from src.models import build_model
        from src.data import build_dataloaders
        from src.evaluate import evaluate_model
        cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
        cfg.update(pretrained=False, device="cuda" if torch.cuda.is_available() else "cpu", data_dir="data", num_workers=0,
                   evaluation_tensorboard_dir=str(target/"checkpoint_inference"), monitor_graph=args.graph)
        model = build_model(cfg)
        model.load_state_dict(torch.load(args.checkpoint,map_location="cpu",weights_only=True)["model_state_dict"])
        print(evaluate_model(model,build_dataloaders(cfg)["test"],cfg))
    print("TensorBoard review:", target)

if __name__ == "__main__":
    main()
