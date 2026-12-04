"""FL36 mAP50 with the base repo's evaluate_detections (same metric as the published OD_Image_* repos).
Input: COCO-format detections JSON (image_id/category_id from fl36_to_coco.py, bbox xywh, score)."""
import argparse, importlib.util, json, os, sys
from pathlib import Path
import numpy as np
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m
base = Path(os.environ["BASE"]); sys.path.insert(0, str(base))
metrics = load("fl36_metrics", base / "common/metrics.py"); geometry = load("fl36_geometry", base / "common/geometry.py")
ap = argparse.ArgumentParser(); ap.add_argument("dets"); ap.add_argument("--out", required=True)
ap.add_argument("--model", required=True); ap.add_argument("--meta", default="{}")
a = ap.parse_args()
gt = json.load(open(Path(os.environ["COCOJ"]) / "test.json"))
names = [c["name"] for c in sorted(gt["categories"], key=lambda c: c["id"])]
n = len(gt["images"])
def xyxy(b): return [b[0], b[1], b[0] + b[2], b[1] + b[3]]
G = [{"boxes": [], "labels": [], "ignore": []} for _ in range(n)]
for x in gt["annotations"]:
    g = G[x["image_id"]]; g["boxes"].append(xyxy(x["bbox"])); g["labels"].append(x["category_id"]); g["ignore"].append(bool(x["iscrowd"]))
D = [{"boxes": [], "scores": [], "labels": []} for _ in range(n)]
for x in json.load(open(a.dets)):
    d = D[x["image_id"]]; d["boxes"].append(xyxy(x["bbox"])); d["scores"].append(x["score"]); d["labels"].append(x["category_id"])
cv = lambda L: [{k: np.asarray(v, dtype=bool if k == "ignore" else (np.int64 if k == "labels" else np.float32)).reshape(-1, 4) if k == "boxes" else
                 np.asarray(v, dtype=bool if k == "ignore" else (np.int64 if k == "labels" else np.float32)) for k, v in e.items()} for e in L]
res = metrics.evaluate_detections(cv(D), cv(G), names, geometry.box_iou_2d, 0.5)
s = res.get("summary", res); m = s["mAP"]; thr = float(os.environ.get("PASS_MAP50", 0.60))
out = {"model": a.model, "mAP50": round(m, 4), "pass": m >= thr, "threshold": thr, **json.loads(a.meta)}
Path(a.out).write_text(json.dumps(out, indent=1)); print(json.dumps(out))
