"""FashionLetters36 (VOC layout) -> COCO JSON (trainval.json, test.json) for upstream DETR codebases.
Category ids are 0..35 in base-repo class order. Train excludes 'difficult' objects (base convention);
test keeps them with iscrowd=1 so COCO tools ignore them; FL36 mAP50 is computed by fl36_eval.py anyway."""
import json, os, sys, xml.etree.ElementTree as ET
from pathlib import Path
sys.path.insert(0, os.environ["BASE"])
from common.config import FL36_CLASSES
root = Path(os.environ["FL36"]); out = Path(os.environ["COCOJ"]); out.mkdir(parents=True, exist_ok=True)
cid = {n.lower(): i for i, n in enumerate(FL36_CLASSES)}
for split in ("trainval", "test"):
    ids = (root / "ImageSets/Main" / f"{split}.txt").read_text().split()
    imgs, anns = [], []
    for k, s in enumerate(ids):
        r = ET.parse(root / "Annotations" / f"{s}.xml").getroot()
        w, h = int(r.find("size/width").text), int(r.find("size/height").text)
        imgs.append({"id": k, "file_name": f"{s}.jpg", "width": w, "height": h})
        for o in r.findall("object"):
            d = o.find("difficult"); diff = d is not None and int(d.text) == 1
            if diff and split == "trainval":
                continue
            b = [float(o.find(f"bndbox/{t}").text) for t in ("xmin", "ymin", "xmax", "ymax")]
            anns.append({"id": len(anns) + 1, "image_id": k, "category_id": cid[o.find("name").text.lower()],
                         "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "area": (b[2] - b[0]) * (b[3] - b[1]),
                         "iscrowd": int(diff)})
    cats = [{"id": i, "name": n} for i, n in enumerate(FL36_CLASSES)]
    (out / f"{split}.json").write_text(json.dumps({"images": imgs, "annotations": anns, "categories": cats}))
    print(split, len(imgs), "images", len(anns), "boxes")
