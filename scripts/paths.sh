# Common paths for the DETR kit (source this file)
export PHYSICAL_AI_ROOT=${PHYSICAL_AI_ROOT:-/mnt/sdb/Richard/Physical_AI}
export WORK=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export KIT=$WORK/scripts BASE=$WORK UP=$WORK/upstream RUNS=$WORK/runs CKPT=$WORK/checkpoints
export FL36=$PHYSICAL_AI_ROOT/datasets/FashionLetters36
export COCOJ=$FL36/coco
export PYTHONNOUSERSITE=1          # ignore ~/.local packages (found torch cu130 there)
export PASS_MAP50=0.60
