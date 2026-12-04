"""Dump FL36 test detections (COCO results JSON) from an RT-DETR-family run (RT-DETRv2 / D-FINE / DEIM).
Follows the upstream tools/inference/torch_inf.py: Resize 640x640 + ToTensor, deploy model + postprocessor."""
import argparse, json, os, sys
from pathlib import Path
import torch, torchvision.transforms as T
from PIL import Image
ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True); ap.add_argument("-c", "--config", required=True)
ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("-u", "--update", nargs="+", default=[])
a = ap.parse_args()
os.chdir(a.repo); sys.path.insert(0, a.repo)
try:
    from engine.core import YAMLConfig; from engine.core.yaml_utils import parse_cli
except ImportError:
    from src.core import YAMLConfig; from src.core.yaml_utils import parse_cli
cfg = YAMLConfig(a.config, **parse_cli(a.update))
for k in ("HGNetv2", "PResNet"):
    if k in cfg.yaml_cfg: cfg.yaml_cfg[k]["pretrained"] = False
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
cfg.model.load_state_dict(ck["ema"]["module"] if "ema" in ck else ck["model"])
model, post = cfg.model.deploy().cuda().eval(), cfg.postprocessor.deploy().eval()
gt = json.load(open(Path(os.environ["COCOJ"]) / "test.json")); img_dir = Path(os.environ["FL36"]) / "JPEGImages"
tf = T.Compose([T.Resize((640, 640)), T.ToTensor()]); res = []
with torch.no_grad():
    for im in gt["images"]:
        img = Image.open(img_dir / im["file_name"]).convert("RGB"); w, h = img.size
        labels, boxes, scores = post(model(tf(img)[None].cuda()), torch.tensor([[w, h]]).cuda())
        for l, b, s in zip(labels[0].tolist(), boxes[0].tolist(), scores[0].tolist()):
            if s >= 0.001:
                res.append({"image_id": im["id"], "category_id": int(l), "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": s})
Path(a.out).write_text(json.dumps(res)); print(len(res), "detections ->", a.out)
