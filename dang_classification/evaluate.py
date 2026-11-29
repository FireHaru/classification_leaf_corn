"""Evaluate a saved classification checkpoint on a selected split."""
import argparse
import csv
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE.parent / "Ban_Giao_Du_Lieu_Cuong_2026_11_21" / "Ban_Giao_Du_Lieu_Cuong_2026_11_21"
sys.path.insert(0, str(DATA_ROOT / "code"))
from datasets import CLASSES, make_loader  # noqa: E402
from models import build_model  # noqa: E402


def classification_metrics(y_true, y_pred, n_classes):
    matrix = [[0] * n_classes for _ in range(n_classes)]
    for y, p in zip(y_true, y_pred): matrix[y][p] += 1
    scores=[]
    for i in range(n_classes):
        tp=matrix[i][i]; fp=sum(matrix[r][i] for r in range(n_classes))-tp
        fn=sum(matrix[i])-tp; precision=tp/(tp+fp) if tp+fp else 0.0
        recall=tp/(tp+fn) if tp+fn else 0.0
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
        scores.append((precision, recall, f1))
    total=sum(map(sum,matrix)); accuracy=sum(matrix[i][i] for i in range(n_classes))/total if total else 0.0
    return {"accuracy": accuracy, "macro_precision": sum(x[0] for x in scores)/n_classes,
            "macro_recall": sum(x[1] for x in scores)/n_classes,
            "macro_f1": sum(x[2] for x in scores)/n_classes, "confusion_matrix": matrix}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--split",choices=("validation","test"),default="test"); p.add_argument("--data-root",type=Path,default=DATA_ROOT)
    p.add_argument("--output-dir",type=Path,default=None); p.add_argument("--batch-size",type=int,default=32); a=p.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint=torch.load(a.checkpoint,map_location=device,weights_only=False)
    if tuple(checkpoint["class_names"]) != tuple(CLASSES): raise ValueError("Checkpoint class order does not match data loader")
    model=build_model(checkpoint["model_name"],pretrained=False).to(device); model.load_state_dict(checkpoint["state_dict"]); model.eval()
    loader=make_loader("classification",a.split,a.batch_size,root=a.data_root); ys=[]; ps=[]
    with torch.inference_mode():
        for x,y in loader: ys.extend(y.tolist()); ps.extend(model(x.to(device)).argmax(1).cpu().tolist())
    result=classification_metrics(ys,ps,len(CLASSES)); result.update({"split":a.split,"n":len(ys),"class_names":list(CLASSES)})
    out=a.output_dir or a.checkpoint.parent; out.mkdir(parents=True,exist_ok=True)
    (out/f"{a.split}_metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    with (out/f"{a.split}_confusion_matrix.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f); w.writerow(["true \\ predicted",*CLASSES]); w.writerows([[CLASSES[i],*result["confusion_matrix"][i]] for i in range(len(CLASSES))])
    print(json.dumps(result,indent=2))


if __name__ == "__main__": main()
