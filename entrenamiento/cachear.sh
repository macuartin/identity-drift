#!/usr/bin/env bash
# Cachea latentes y salidas del text encoder para un dataset de FLUX.2 klein base 4B.
# Ajustar las rutas de modelos a tu instalación antes de usar.
set -euo pipefail
TOML="${1:?uso: ./cachear.sh ruta/al/dataset.toml}"
cd "$(dirname "$0")"
M=modelos/klein-base-4b
echo "=== latentes ==="
.venv/bin/python src/musubi_tuner/flux_2_cache_latents.py \
  --dataset_config "$TOML" --vae $M/ae.safetensors \
  --model_version klein-base-4b --vae_dtype bfloat16
echo "=== salidas del text encoder ==="
.venv/bin/python src/musubi_tuner/flux_2_cache_text_encoder_outputs.py \
  --dataset_config "$TOML" --text_encoder $M/text_encoder/model-00001-of-00002.safetensors \
  --batch_size 8 --model_version klein-base-4b
