#!/usr/bin/env bash
set -euo pipefail

CKPT=${CKPT:-checkpoints/litevsr_wan2_2_5b.ckpt}
CONFIG=${CONFIG:-configs/wan2_2_5b.yaml}
DATA_ROOT=${DATA_ROOT:-datasets}
OUT_ROOT=${OUT_ROOT:-results}

# REDS4
python scripts/infer.py \
    --checkpoint "$CKPT" \
    --config "$CONFIG" \
    --input_dir "$DATA_ROOT/REDS4/LQ-Video" \
    --output_dir "$OUT_ROOT/REDS4" \
    --chunk_len 0 \
    --overlap_t 8 \
    --upscale 4 \
    --upscale_mode bilinear \
    --overlap_hw 32 32 \
    --num_steps 5 \
    --crf 0

# UDM10
python scripts/infer.py \
    --checkpoint "$CKPT" \
    --config "$CONFIG" \
    --input_dir "$DATA_ROOT/UDM10/LQ-Video" \
    --output_dir "$OUT_ROOT/UDM10" \
    --chunk_len 0 \
    --overlap_t 8 \
    --upscale 4 \
    --upscale_mode bilinear \
    --overlap_hw 32 32 \
    --num_steps 5 \
    --crf 0

# SPMCS
python scripts/infer.py \
    --checkpoint "$CKPT" \
    --config "$CONFIG" \
    --input_dir "$DATA_ROOT/SPMCS/LQ-Video" \
    --output_dir "$OUT_ROOT/SPMCS" \
    --chunk_len 0 \
    --overlap_t 8 \
    --upscale 4 \
    --upscale_mode bilinear \
    --overlap_hw 32 32 \
    --num_steps 5 \
    --crf 0

# YouHQ40
python scripts/infer.py \
    --checkpoint "$CKPT" \
    --config "$CONFIG" \
    --input_dir "$DATA_ROOT/YouHQ40/LQ-Video" \
    --output_dir "$OUT_ROOT/YouHQ40" \
    --chunk_len 0 \
    --overlap_t 8 \
    --upscale 4 \
    --upscale_mode bilinear \
    --overlap_hw 32 32 \
    --num_steps 5 \
    --crf 0

# VideoLQ
python scripts/infer.py \
    --checkpoint "$CKPT" \
    --config "$CONFIG" \
    --input_dir "$DATA_ROOT/VideoLQ/LQ-Video" \
    --output_dir "$OUT_ROOT/VideoLQ" \
    --chunk_len 0 \
    --overlap_t 8 \
    --upscale 4 \
    --upscale_mode bilinear \
    --tile_size 1056 1312 \
    --overlap_hw 32 32 \
    --num_steps 5 \
    --crf 0
