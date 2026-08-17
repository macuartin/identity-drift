#!/usr/bin/env bash
# LoRA de identidad sobre FLUX.2 klein base 4B (gfx1151).
# Ajustar las rutas de modelos a tu instalación antes de usar.
# Hiperparámetros: doc de musubi para FLUX.2 + banda del practicante en Strix Halo
# (dim 32-64 para personajes, lr 1e-4). Guarda checkpoint por época A PROPÓSITO:
# el último suele estar sobreentrenado y hay que elegir por medición, no por fe.
#
# Velocidad medida en la ronda 1: 41,3 s/paso con gradient checkpointing.
# CHECKPOINTING=0 lo desactiva: sobran ~34 GiB de GTT y el recálculo de
# activaciones cuesta entre 30 y 40%. EPOCAS permite corridas cortas de medición.
set -euo pipefail
cd "$(dirname "$0")"
TOML="${1:?uso: ./entrenar.sh ruta/al/dataset.toml [nombre]}"
NOMBRE="${2:-n0va}"
M=modelos/klein-base-4b
SALIDA=~/www/comfyui-workflows/loras
mkdir -p "$SALIDA"

EPOCAS="${EPOCAS:-16}"
CHECKPOINTING="${CHECKPOINTING:-1}"
EXTRA=()
[ "$CHECKPOINTING" = "1" ] && EXTRA+=(--gradient_checkpointing)

# Habilita el camino experimental de atención de ROCm. De paso calla el aviso que
# se emite en CADA llamada y que hace ilegible el log al pisar la barra de tqdm.
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-1}"

.venv/bin/accelerate launch --num_cpu_threads_per_process 1 --mixed_precision bf16 \
  src/musubi_tuner/flux_2_train_network.py \
  --model_version klein-base-4b \
  --dit $M/flux-2-klein-base-4b.safetensors \
  --vae $M/ae.safetensors \
  --text_encoder $M/text_encoder/model-00001-of-00002.safetensors \
  --dataset_config "$TOML" \
  --sdpa --mixed_precision bf16 \
  --timestep_sampling flux2_shift --weighting_scheme none \
  --optimizer_type adamw8bit --learning_rate 1e-4 \
  "${EXTRA[@]}" \
  --max_data_loader_n_workers 2 --persistent_data_loader_workers \
  --network_module networks.lora_flux_2 --network_dim 32 \
  --max_train_epochs "$EPOCAS" --save_every_n_epochs 1 --seed 42 \
  --output_dir "$SALIDA" --output_name "$NOMBRE" \
  "${@:3}"
