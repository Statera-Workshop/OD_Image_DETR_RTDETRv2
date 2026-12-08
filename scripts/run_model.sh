#!/usr/bin/env bash
# Usage: run_model.sh <NAME> <GPU>   NAME = MODEL[__ep<N>][__s<SEED>]  e.g. DFINE, DFINE_M, DEIM__ep60, DINO__s1
# fine-tune from the official COCO checkpoint on FL36 -> test detections -> FL36 mAP50 (runs/<NAME>/result.json)
set -eo pipefail
source "$(dirname "$0")/paths.sh"
NAME=$1; export CUDA_VISIBLE_DEVICES=$2
M=${NAME%%__*}; EP=30; SEED=0
[[ $NAME =~ __ep([0-9]+) ]] && EP=${BASH_REMATCH[1]}
[[ $NAME =~ __s([0-9]+) ]] && SEED=${BASH_REMATCH[1]}
eval "$(conda shell.bash hook)"
O=$RUNS/$NAME; mkdir -p "$O"
NTRAIN=$(python3 -c "import json;print(len(json.load(open('$COCOJ/trainval.json'))['images']))")
BS=16; FAM=""
case $M in
 RTDETRv2)      FAM=rtv2; CFG=configs/rtdetrv2/rtdetrv2_r18vd_120e_coco.yml; CK=rtdetrv2_r18vd_120e_coco_rerun_48.1.pth;;
 RTDETRv2_R50)  FAM=rtv2; CFG=configs/rtdetrv2/rtdetrv2_r50vd_6x_coco.yml;   CK=rtdetrv2_r50vd_6x_coco_ema.pth;;
 RTDETRv2_R101) FAM=rtv2; CFG=configs/rtdetrv2/rtdetrv2_r101vd_6x_coco.yml;  CK=rtdetrv2_r101vd_6x_coco_from_paddle.pth; BS=8;;
 DFINE)   FAM=dfine; CFG=configs/dfine/dfine_hgnetv2_s_coco.yml; CK=dfine_s_obj2coco.pth;;
 DFINE_M) FAM=dfine; CFG=configs/dfine/dfine_hgnetv2_m_coco.yml; CK=dfine_m_obj2coco.pth;;
 DFINE_L) FAM=dfine; CFG=configs/dfine/dfine_hgnetv2_l_coco.yml; CK=dfine_l_obj2coco_e25.pth; BS=8;;
 DFINE_X) FAM=dfine; CFG=configs/dfine/dfine_hgnetv2_x_coco.yml; CK=dfine_x_obj2coco.pth; BS=8;;
 DEIM)    FAM=deim; R=$UP/DEIM; CFG=configs/deim_dfine/deim_hgnetv2_s_coco.yml; CK=deim_dfine_hgnetv2_s_coco.pth;;
 DEIM_M)  FAM=deim; R=$UP/DEIM; CFG=configs/deim_dfine/deim_hgnetv2_m_coco.yml; CK=deim_dfine_hgnetv2_m_coco.pth;;
 DEIM_L)  FAM=deim; R=$UP/DEIM; CFG=configs/deim_dfine/deim_hgnetv2_l_coco.yml; CK=deim_dfine_hgnetv2_l_coco.pth; BS=8;;
 DEIM_X)  FAM=deim; R=$UP/DEIM; CFG=configs/deim_dfine/deim_hgnetv2_x_coco.yml; CK=deim_dfine_hgnetv2_x_coco.pth; BS=8;;
 RTDETRv4)   FAM=deim; R=$UP/RT-DETRv4; CFG=configs/rtv4/rtv4_hgnetv2_s_coco.yml; CK=rtv4_hgnetv2_s_coco.pth;;
 RTDETRv4_M) FAM=deim; R=$UP/RT-DETRv4; CFG=configs/rtv4/rtv4_hgnetv2_m_coco.yml; CK=rtv4_hgnetv2_m_coco.pth;;
 RTDETRv4_L) FAM=deim; R=$UP/RT-DETRv4; CFG=configs/rtv4/rtv4_hgnetv2_l_coco.yml; CK=rtv4_hgnetv2_l_coco.pth; BS=8;;
 RTDETRv4_X) FAM=deim; R=$UP/RT-DETRv4; CFG=configs/rtv4/rtv4_hgnetv2_x_coco.yml; CK=rtv4_hgnetv2_x_coco.pth; BS=8;;
 AlignDETR)         FAM=detrex; CFG="projects/align_detr/configs/aligndetr_k=2_r50_4scale_12ep.py"; CK=aligndetr_r50_12ep.pth;;
 AnchorDETR)        FAM=detrex; CFG=projects/anchor_detr/configs/anchor_detr_r50_50ep.py; CK=anchor_detr_r50_50ep.pth;;
 DABDeformableDETR) FAM=detrex; CFG=projects/dab_deformable_detr/configs/dab_deformable_detr_r50_50ep.py; CK=dab_deformable_detr_r50_50ep_49AP.pth;;
 DETA)              FAM=detrex; CFG=projects/deta/configs/deta_r50_5scale_12ep_bs8.py; CK=deta_r50_5scale_12ep_bs8.pth;;
 DNDeformableDETR)  FAM=detrex; CFG=projects/dn_deformable_detr/configs/dn_deformable_detr_r50_50ep.py; CK=converted_dn_deformable_detr_r50_50ep.pth;;
 FocusDETR)         FAM=detrex; CFG=projects/focus_detr/configs/focus_detr_resnet/focus_detr_r50_4scale_12ep.py; CK=focus_detr_r50_4scale_12ep.pth;;
 HDETR)             FAM=detrex; CFG=projects/h_deformable_detr/configs/h_deformable_detr_r50_two_stage_12ep.py; CK=h_deformable_detr_r50_two_stage_12ep_modified_train_net.pth;;
 PnPDETR)           FAM=detrex; CFG=projects/pnp_detr/configs/pnp_detr_r50_300ep.py; CK=none; [[ $NAME =~ __ep ]] || EP=100;;
 SQRDETR)           FAM=detrex; CFG=projects/sqr_detr/configs/dab_detr_r50_50ep_sqr.py; CK=sqr_dab_detr_r50_50ep.pth;;
 StableDINO)        FAM=detrex; CFG=projects/stabledino/configs/stabledino_r50_4scale_12ep.py; CK=none;;
 LWDETR)     FAM=lw;  CK=misc/LWDETR_small_60e_coco.pth;;
 MSDETR)     FAM=ms;  CK=misc/msdetr;;
 LiteDETR)   FAM=lite; CK=misc/lite_r50_s3ex1_50.2.pth;;
 SalienceDETR) FAM=sal; CK=misc/salience_detr_resnet50_800_1333_coco_1x.pth;;
 DDQDETR)    FAM=mm; CFG=configs/ddq/ddq-detr-4scale_r50_8xb2-12e_coco.py; CK=mmdet/ddq_r50_4scale_12e.pth;;
 CoDETR)     FAM=mm; CFG=projects/CO-DETR/configs/codino/co_dino_5scale_r50_8xb2_1x_coco.py; CK=mmdet/co_dino_5scale_r50_1x.pth;;
 RFDETR)     FAM=rf; CFG="RFDETRSmall (rfdetr 1.13.0)"; CK="rfdetr Small COCO (auto-download)";;
 *) echo "unknown model $M"; exit 2;;
esac
echo "[$(date +%F' '%T)] $NAME start gpu=$2 epochs=$EP seed=$SEED"
if [ $FAM = detrex ]; then
  conda activate detr_detrex; R=$UP/detrex; cd "$R"
  export CUDA_HOME=$CONDA_PREFIX OUT=$O MAX_ITER=$(( EP * ((NTRAIN + 3) / 4) ))
  INIT=""; if [ -s "$CKPT/detrex/$CK" ]; then INIT="train.init_checkpoint=$CKPT/detrex/$CK"; else CK="config default (ImageNet backbone)"; fi
  [ -s "$O/coco_instances_results.json" ] || python "$KIT/detrex_train.py" --config-file "$CFG" --num-gpus 1 \
     train.output_dir="$O" train.max_iter=$MAX_ITER train.eval_period=$MAX_ITER train.checkpointer.period=$MAX_ITER \
     train.seed=$SEED dataloader.train.total_batch_size=4 $INIT
  DETS=$O/coco_instances_results.json
elif [ $FAM = lw ] || [ $FAM = ms ] || [ $FAM = lite ] || [ $FAM = sal ] || [ $FAM = mm ] || [ $FAM = rf ]; then
  L=$FL36/coco_layout; export DUMP_DETS=$O/dets_test.json PYTHONPATH=$KIT
  [ $FAM = mm ] && conda activate detr_mmdet || { [ $FAM = rf ] && conda activate detr_rfdetr || { conda activate detr_misc; export CUDA_HOME=$CONDA_PREFIX; }; }
  if [ ! -e "$O/TRAIN_DONE" ]; then rm -f "$DUMP_DETS"
  case $FAM in
   lw) R=$UP/LW-DETR; CFG="lwdetr_small (scripts/lwdetr_small_coco_train.sh)"; cd $R; PYTHONPATH=$KIT:$R/models/ops python -u main.py --lr 1e-4 --lr_encoder 1.5e-4 --batch_size 4 --weight_decay 1e-4 \
        --epochs $EP --lr_drop $EP --lr_vit_layer_decay 0.8 --lr_component_decay 0.7 --encoder vit_tiny --vit_encoder_num_layers 10 \
        --window_block_indexes 0 1 3 6 7 9 --out_feature_indexes 2 4 5 9 --dec_layers 3 --group_detr 13 --two_stage --projector_scale P4 \
        --hidden_dim 256 --sa_nheads 8 --ca_nheads 16 --dec_n_points 2 --bbox_reparam --lite_refpoint_refine --ia_bce_loss --cls_loss_coef 1 \
        --num_select 300 --dataset_file coco --coco_path $L --square_resize_div_64 --use_ema --pretrain_weights $CKPT/$CK --output_dir $O --seed $SEED;;
   ms) R=$UP/MS-DETR; CFG="ms_detr_300 (scripts/train_ms_detr_300.sh)"; cd $R; SRC=$(find $CKPT/$CK -name "*.pth" | grep -v pp | head -1)
       python -c "import torch,sys;c=torch.load(sys.argv[1],map_location='cpu',weights_only=False);torch.save({'model':c.get('model',c)},sys.argv[2])" "$SRC" $O/init_model_only.pth
       PYTHONPATH=$KIT:$R/models/ops python -u main.py --output_dir $O --with_box_refine --two_stage --dim_feedforward 2048 --epochs $EP --lr_drop $((EP*11/12)) \
        --coco_path $L --num_queries 300 --use_ms_detr --use_aux_ffn --cls_loss_coef 1 --o2m_cls_loss_coef 2 --enc_cls_loss_coef 2 \
        --enc_bbox_loss_coef 5 --enc_giou_loss_coef 2 --resume $O/init_model_only.pth --batch_size 4 --seed $SEED; CK=$(basename $SRC);;
   lite) R=$UP/Lite-DETR; CFG="config/DINO/DINO_4scale.py num_expansion=1 enc_scale=3 (H3L1-(6+1)x1)"; cd $R; PYTHONPATH=$KIT:$R/models/dino/ops python -u main.py \
        -c config/DINO/DINO_4scale.py --dataset_file coco --coco_path $L --output_dir $O --pretrain_model_path $CKPT/$CK --seed $SEED \
        --options epochs=$EP lr_drop=$((EP*11/12)) num_expansion=1 enc_scale=3 batch_size=4;;
   sal) R=$UP/Salience-DETR; CFG=configs/salience_detr/salience_detr_resnet50_800_1333.py; cd $R
        sed -e "s#^num_epochs = .*#num_epochs = $EP#" -e "s#^batch_size = .*#batch_size = 4#" -e "s#^coco_path = .*#coco_path = \"$L\"#" \
            -e "s#^output_dir = .*#output_dir = \"$O\"#" -e "s#^resume_from_checkpoint = .*#resume_from_checkpoint = \"$CKPT/$CK\"#" \
            -e "s#milestones=\[10\]#milestones=[$((EP*10/12))]#" configs/train_config.py > $O/train_config.py
        python -u main.py --config-file $O/train_config.py --mixed-precision fp16 --seed $SEED;;
   mm) R=$UP/mmdetection; cd $R; MAX_EP=$EP SEED=$SEED python $KIT/mmdet_train.py $CFG $O $CKPT/$CK; cp $O/dets.bbox.json "$DUMP_DETS";;
   rf) R=$KIT; python $KIT/rfdetr_run.py --size Small --epochs $EP --seed $SEED --out $O;;
  esac
  [ -s "$DUMP_DETS" ] && touch "$O/TRAIN_DONE"; fi
  DETS=$DUMP_DETS
else
  conda activate detr_rtfam
  case $FAM in
   rtv2)  R=$UP/RT-DETR/rtdetrv2_pytorch; TRAIN=tools/train.py; SCHED="epoches=$EP train_dataloader.dataset.transforms.policy.epoch=$((EP-3))";;
   dfine) R=$UP/D-FINE; TRAIN=train.py; SCHED="epochs=$EP train_dataloader.dataset.transforms.policy.epoch=$((EP-4)) train_dataloader.collate_fn.stop_epoch=$((EP-4))";;
   deim)  TRAIN=train.py; F=$((EP/2+1)); SCHED="epoches=$EP flat_epoch=$F no_aug_epoch=4 train_dataloader.dataset.transforms.policy.epoch=[4,$F,$((EP-4))] train_dataloader.collate_fn.mixup_epochs=[4,$F] train_dataloader.collate_fn.stop_epoch=$((EP-4))";;
  esac
  [ "$M" != "${M#RTDETRv4}" ] && SCHED="$SCHED teacher_model.dinov3_repo_path=$UP/dinov3 teacher_model.dinov3_weights_path=$CKPT/dinov3/dinov3_vitb16_pretrain_lvd1689m.pth"
  DATA="num_classes=36 remap_mscoco_category=False \
   train_dataloader.dataset.img_folder=$FL36/JPEGImages train_dataloader.dataset.ann_file=$COCOJ/trainval.json \
   val_dataloader.dataset.img_folder=$FL36/JPEGImages val_dataloader.dataset.ann_file=$COCOJ/test.json \
   train_dataloader.total_batch_size=$BS val_dataloader.total_batch_size=16"
  cd "$R"
  [ -e "$O/TRAIN_DONE" ] || { rm -f "$O/dets_test.json"; python $TRAIN -c $CFG -t "$CKPT/$CK" --use-amp --seed $SEED --output-dir "$O" -u $DATA $SCHED; touch "$O/TRAIN_DONE"; }
  DETS=$O/dets_test.json
  [ -s "$DETS" ] || python "$KIT/rtfam_dump.py" --repo "$R" -c $CFG --ckpt "$O/last.pth" --out "$DETS" -u $DATA $SCHED
fi
python "$KIT/fl36_eval.py" "$DETS" --out "$O/result.json" --model $NAME \
  --meta "{\"config\":\"$CFG\",\"init\":\"$CK\",\"epochs\":$EP,\"seed\":$SEED,\"commit\":\"$(git -C $R rev-parse HEAD)\"}"
