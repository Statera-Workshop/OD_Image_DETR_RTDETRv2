#!/usr/bin/env bash
# Env detr_rtfam: RT-DETRv2, D-FINE, DEIM, RT-DETRv4 (pure PyTorch). Safe to re-run.
set -eo pipefail
source "$(dirname "$0")/paths.sh"
eval "$(conda shell.bash hook)"
ENV=detr_rtfam
conda env list | grep -q "^$ENV " || conda create -y -n $ENV python=3.11
conda env config vars set -n $ENV PYTHONNOUSERSITE=1 PHYSICAL_AI_ROOT=$PHYSICAL_AI_ROOT >/dev/null
conda activate $ENV
printf "torch==2.5.1\ntorchvision==0.20.1\n" > /tmp/cons_torch.txt      # v1 bug: requirements upgraded torch to 2.15
python -m pip install -q --force-reinstall --no-deps torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
mkdir -p "$UP" "$CKPT"
clone(){ [ -d "$UP/$2" ] || git clone -q "https://github.com/$1" "$UP/$2"; git -C "$UP/$2" checkout -q "$3"; }
clone lyuwenyu/RT-DETR   RT-DETR    df2a96c8c3a098567a1149bf0248da6efe6d495d
clone Peterande/D-FINE   D-FINE     956d1709314c2c6a4df6f34de232054578a7449f
clone ShihuaHuang95/DEIM DEIM       09d35d53d39ee3145a1e61e3a989b28b9468d1dd
clone RT-DETRs/RT-DETRv4 RT-DETRv4  55fefaaed7efe2a5f72d0a18fd4e05965e35c292
clone facebookresearch/dinov3 dinov3 6876159a11b4df116f30f667f8c9888617df0751
cat "$UP/RT-DETR/rtdetrv2_pytorch/requirements.txt" "$UP/D-FINE/requirements.txt" "$UP/DEIM/requirements.txt" "$UP/RT-DETRv4/requirements.txt" \
  | grep -viE '^(torch|torchvision|onnxruntime)' | sort -u > /tmp/rtfam_req.txt
python -m pip install -q -r /tmp/rtfam_req.txt gdown opencv-python-headless -c /tmp/cons_torch.txt
get(){ [ -s "$CKPT/$1" ] || wget -q -O "$CKPT/$1" "$2" || rm -f "$CKPT/$1"; }
gd(){ [ -s "$CKPT/$1" ] || gdown -q "$2" -O "$CKPT/$1" || rm -f "$CKPT/$1"; }
G=https://github.com/lyuwenyu/storage/releases/download; P=https://github.com/Peterande/storage/releases/download/dfinev1.0
get rtdetrv2_r18vd_120e_coco_rerun_48.1.pth $G/v0.2/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth
get rtdetrv2_r50vd_6x_coco_ema.pth $G/v0.1/rtdetrv2_r50vd_6x_coco_ema.pth
get rtdetrv2_r101vd_6x_coco_from_paddle.pth $G/v0.1/rtdetrv2_r101vd_6x_coco_from_paddle.pth
for s in s m x; do get dfine_${s}_obj2coco.pth $P/dfine_${s}_obj2coco.pth; done
get dfine_l_obj2coco_e25.pth $P/dfine_l_obj2coco_e25.pth
gd deim_dfine_hgnetv2_s_coco.pth 1tB8gVJNrfb6dhFvoHJECKOF5VpkthhfC
gd deim_dfine_hgnetv2_m_coco.pth 18Lj2a6UN6k_n_UzqnJyiaiLGpDzQQit8
gd deim_dfine_hgnetv2_l_coco.pth 1PIRf02XkrA2xAD3wEiKE2FaamZgSGTAr
gd deim_dfine_hgnetv2_x_coco.pth 1dPtbgtGgq1Oa7k_LgH1GXPelg1IVeu0j
gd rtv4_hgnetv2_s_coco.pth 1jDAVxblqRPEWed7Hxm6GwcEl7zn72U6z
gd rtv4_hgnetv2_m_coco.pth 1O-YpP4X-quuOXbi96y2TKkztbjroP5mX
gd rtv4_hgnetv2_l_coco.pth 1shO9EzZvXZyKedE2urLsN4dwEv8Jqa_8
gd rtv4_hgnetv2_x_coco.pth 19gnkMTgFveJsrOvSmEPQXCTG6v9oQHN3
(cd "$CKPT" && sha256sum *.pth > SHA256SUMS_rtfam)
python -c "import torch,torchvision;print('torch',torch.__version__,'tv',torchvision.__version__,'gpus',torch.cuda.device_count())"
[ -s "$COCOJ/test.json" ] || python "$KIT/fl36_to_coco.py"
echo "SETUP_RTFAM_OK"
