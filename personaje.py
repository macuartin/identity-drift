#!/usr/bin/env python3
"""Genera un personaje sintético con FLUX.2 klein 4B, para el experimento de identidad.

Dos modos, que son las dos mitades del experimento:

  lote     el MISMO prompt con N semillas distintas. Es la materia prima del bucle
           de The Chosen One: de acá sale, por selección, la identidad canónica.
  escenas  el personaje en una lista fija de situaciones variadas, con semillas
           fijas. Es la prueba de consistencia: el número a batir.

  ./personaje.py lote --n 64
  ./personaje.py escenas --prefijo base
  ./personaje.py escenas --prefijo lora-e10 --lora personaje-e10.safetensors
"""

import argparse
import json
import random
import sys
from pathlib import Path

import comfyui_client as cc

WORKFLOW = Path(__file__).parent / "workflow_personaje_api.json"

# La descripción va literal en todos los prompts. Que sea difícil de describir es
# parte de la prueba: el lenguaje codifica categorías, no la geometría de una cara.
PERSONAJE = (
    "a 34-year-old Latin American man, warm olive skin, short dark brown hair "
    "swept back, thick dark eyebrows, brown deep-set eyes, a small mole under "
    "his left eye, a slightly aquiline nose, a short trimmed beard, a narrow "
    "scar through his right eyebrow"
)

FOTO = (
    "Candid photograph, 35mm, natural skin texture with visible pores, shallow "
    "depth of field, no beauty retouching."
)

# Diez situaciones deliberadamente variadas en luz, encuadre y ángulo, que es lo
# que rompe la consistencia. Semilla fija por escena para poder comparar antes y
# después del LoRA sobre lo mismo.
ESCENAS = [
    "a head-and-shoulders portrait facing the camera, soft window light, plain wall behind",
    "sitting at a café table by the window in the morning, holding a cup, three-quarter view",
    "walking along a city street at dusk, neon signs out of focus behind him",
    "cooking in a kitchen under warm overhead light, looking down at the pan",
    "standing outdoors in a park on an overcast day, wearing a wool coat",
    "in a gym in workout clothes under hard fluorescent light, slightly flushed",
    "at a formal evening event in a dark suit, dim warm light, turned to one side",
    "on a beach at sunset with wind blowing his hair, squinting into the light",
    "at an office desk with a laptop, cool daylight from the left, profile view",
    "taking a mirror selfie in a bedroom, phone partly covering his chin",
]


# Escenas de ENTRENAMIENTO. Deliberadamente distintas de las de evaluación: si se
# entrena sobre las mismas diez que se miden, se mide memorización, no identidad.
# La variedad de ángulo y luz es el punto: un dataset de 24 frontales produce un
# LoRA que solo sabe hacer frontales, y el frontal ya funcionaba sin LoRA.
ESCENAS_ENTRENAMIENTO = [
    "a frontal head-and-shoulders portrait, soft overcast daylight",
    "a three-quarter view portrait turned to his right, window light from the side",
    "a strict profile view from his left, plain background",
    "looking down at his hands, seen slightly from above",
    "looking up over his shoulder towards the camera",
    "laughing with his eyes closed, outdoors in direct sun",
    "a serious close-up lit hard from one side, deep shadow on the other cheek",
    "seen from below against a bright sky, chin slightly raised",
    "wearing sunglasses pushed up on his head, backlit at golden hour",
    "in a bright white studio with flat even light, hair combed back",
    "half his face in shadow behind a doorway, low light",
    "wet hair after a shower, bathroom light",
    "wearing a scarf covering his neck, cold blue winter light",
    "in a dim bar at night, warm tungsten light from behind",
    "mid-conversation with his mouth open speaking, indoor lamp light",
    "a candid shot walking, motion blur in the background, overcast",
]


def construir_prompt(escena: str | None) -> str:
    if escena is None:
        return f"{PERSONAJE}. {FOTO}"
    return f"{PERSONAJE}. Scene: {escena}. {FOTO}"


def construir_grafo(
    prompt: str,
    seed: int,
    prefijo: str,
    pasos: int,
    lado: int,
    lora: str | None,
    lora_fuerza: float,
) -> dict:
    grafo = json.loads(WORKFLOW.read_text())
    grafo["4"]["inputs"]["text"] = prompt
    grafo["9"]["inputs"]["noise_seed"] = seed
    grafo["7"]["inputs"].update(steps=pasos, width=lado, height=lado)
    grafo["10"]["inputs"].update(width=lado, height=lado)
    grafo["13"]["inputs"]["filename_prefix"] = prefijo

    if lora:
        grafo["14"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["1", 0], "lora_name": lora, "strength_model": lora_fuerza},
        }
        grafo["6"]["inputs"]["model"] = ["14", 0]

    return grafo


def main() -> None:
    p = argparse.ArgumentParser(
        description="Personaje sintético con klein 4B: lote de candidatas o prueba de escenas.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "ejemplos:\n"
            "  personaje.py lote --n 64\n"
            "  personaje.py escenas --prefijo base\n"
            "  personaje.py escenas --prefijo lora-e10 --lora personaje-e10.safetensors\n"
            "  personaje.py lote --n 8 --prompt-extra 'looking slightly away from camera'\n"
        ),
    )
    p.add_argument("modo", choices=["lote", "dataset", "escenas"])
    p.add_argument("--n", type=int, default=64, help="modo lote: cuántas candidatas")
    p.add_argument(
        "--por-escena",
        type=int,
        default=6,
        help="modo dataset: cuántas semillas por escena de entrenamiento",
    )
    p.add_argument(
        "--prefijo",
        help="subcarpeta de salida bajo comfyui/output (por defecto, el modo)",
    )
    p.add_argument("--seed", type=int, default=1111, help="semilla base")
    p.add_argument("--pasos", type=int, default=4, help="el destilado va a 4")
    p.add_argument("--lado", type=int, default=1024)
    p.add_argument("--lora", help="LoRA a aplicar (fase 4 del experimento)")
    p.add_argument("--lora-fuerza", type=float, default=1.0)
    p.add_argument("--prompt-extra", default="", help="se añade a la descripción")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    prefijo = args.prefijo or args.modo
    trabajos = []
    if args.modo == "lote":
        base = construir_prompt(None)
        if args.prompt_extra:
            base += f" {args.prompt_extra}"
        # Semillas consecutivas desde la base: el lote es reproducible entero.
        trabajos = [(base, args.seed + i, f"{prefijo}/cand") for i in range(args.n)]
    elif args.modo == "dataset":
        # Varias semillas por escena: la variedad la da la escena, la identidad la
        # elige después preparar_dataset.py quedándose con las más cercanas al centro.
        for i, escena in enumerate(ESCENAS_ENTRENAMIENTO):
            for r in range(args.por_escena):
                prompt = construir_prompt(escena)
                if args.prompt_extra:
                    prompt += f" {args.prompt_extra}"
                seed = args.seed + i * 1000 + r
                trabajos.append((prompt, seed, f"{prefijo}/esc{i + 1:02d}"))
    else:
        for i, escena in enumerate(ESCENAS):
            prompt = construir_prompt(escena)
            if args.prompt_extra:
                prompt += f" {args.prompt_extra}"
            trabajos.append((prompt, args.seed + i, f"{prefijo}/escena{i + 1:02d}"))

    if args.dry_run:
        for prompt, seed, pref in trabajos[:3]:
            print(f"[{seed}] {pref}\n  {prompt}\n")
        print(f"... {len(trabajos)} trabajos en total")
        return

    cc.comprobar_vivo()
    print(f"{len(trabajos)} imágenes → ~/www/comfyui/output/{prefijo}/")
    if args.lora:
        print(f"  con LoRA {args.lora} a fuerza {args.lora_fuerza}")

    for i, (prompt, seed, pref) in enumerate(trabajos, 1):
        grafo = construir_grafo(
            prompt, seed, pref, args.pasos, args.lado, args.lora, args.lora_fuerza
        )
        salidas = cc.encolar(grafo, args.timeout)
        for nombre in salidas:
            print(f"  [{i}/{len(trabajos)}] seed {seed} → {nombre}")


if __name__ == "__main__":
    main()
