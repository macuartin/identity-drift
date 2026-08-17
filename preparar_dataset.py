#!/usr/bin/env python3
"""Destila un dataset de identidad a partir de un lote de candidatas.

Es el paso 3-4 del bucle de The Chosen One: de un lote generado con el mismo
prompt, quedarse con el subconjunto que ya comparte identidad por azar, y usar
ESE como material de entrenamiento.

Diferencia honesta con el paper: ellos hacen k-means++ sobre embeddings DINOv2 y
eligen el cluster más cohesionado. Acá se usa el embedding FACIAL (que es lo que
nos importa) y se toman las K imágenes con mayor similitud media contra el resto.
Es una heurística de cohesión más simple, y con K fijo se comporta igual de bien
para este fin.

  .venv-medidor/bin/python preparar_dataset.py ~/www/comfyui/output/lote --k 24
"""

import argparse
import shutil
import sys
from itertools import combinations
from pathlib import Path

import medir_identidad as mi

AQUI = Path(__file__).parent


def main() -> None:
    p = argparse.ArgumentParser(description="Elige la identidad canónica y arma el dataset.")
    p.add_argument("candidatas", help="carpeta con el lote generado")
    p.add_argument("--k", type=int, default=24, help="cuántas imágenes al dataset")
    p.add_argument(
        "--por-escena",
        type=int,
        metavar="N",
        help="elegir N por escena en vez de top-K global; garantiza variedad de pose",
    )
    p.add_argument("--nombre", default="n0va", help="token disparador del LoRA")
    p.add_argument("--caption", default="a person, candid photograph")
    p.add_argument("--salida", help="carpeta del dataset (por defecto datasets/<nombre>)")
    p.add_argument("--repeticiones", type=int, default=1)
    p.add_argument("--resolucion", type=int, default=1024)
    args = p.parse_args()

    import numpy as np

    salida = Path(args.salida) if args.salida else AQUI / "datasets" / args.nombre
    imagenes = salida / "imagenes"
    imagenes.mkdir(parents=True, exist_ok=True)

    rutas = mi.expandir([args.candidatas])
    if not rutas:
        sys.exit(f"No hay imágenes en {args.candidatas}")
    print(f"Midiendo {len(rutas)} candidatas...")

    app = mi.cargar_modelo()
    items, fallos = mi.leer_embeddings(app, rutas, "mayor")
    for ruta, motivo in fallos:
        print(f"  ⚠ descartada, {motivo}: {ruta.name}")
    if not args.por_escena and len(items) < args.k:
        sys.exit(f"Solo {len(items)} candidatas con cara detectable, pedías {args.k}")

    embs = np.stack([i["emb"] for i in items])
    matriz = embs @ embs.T
    n = len(items)
    medias = [(matriz[i].sum() - 1.0) / (n - 1) for i in range(n)]

    orden = sorted(range(n), key=lambda i: -medias[i])

    if args.por_escena:
        # Seleccionar solo por cohesión global selecciona por POSE: los frontales
        # se parecen más entre sí, así que el top-K sale siendo 24 veces el mismo
        # plano. Verificado. Acá se toma el centro de identidad sobre el núcleo
        # robusto (la mitad más cohesionada) y luego se eligen las más cercanas a
        # ese centro DENTRO DE CADA ESCENA, así la variedad queda garantizada.
        nucleo = orden[: max(2, n // 2)]
        centro = embs[nucleo].mean(axis=0)
        centro /= np.linalg.norm(centro)
        cercania = embs @ centro

        grupos: dict[str, list[int]] = {}
        for i, it in enumerate(items):
            grupos.setdefault(it["ruta"].name.split("_")[0], []).append(i)

        elegidas = []
        for clave in sorted(grupos):
            miembros = sorted(grupos[clave], key=lambda i: -cercania[i])
            elegidas += miembros[: args.por_escena]
        elegidas = sorted(elegidas)
        print(f"  {len(grupos)} escenas, {args.por_escena} por escena")
    else:
        elegidas = sorted(orden[: args.k])
    sub = matriz[np.ix_(elegidas, elegidas)]
    pares_sub = np.array([sub[i, j] for i, j in combinations(range(len(elegidas)), 2)])
    todos = np.array([matriz[i, j] for i, j in combinations(range(n), 2)])

    print(f"\n  lote completo   media {todos.mean():.3f}  ({n} imágenes)")
    print(f"  subconjunto     media {pares_sub.mean():.3f}  ({len(elegidas)} imágenes)")
    print(f"  ganancia por selección: +{pares_sub.mean() - todos.mean():.3f}")

    # El dataset: imagen + caption con el mismo nombre. El caption NO describe la
    # cara: lo que no se nombra es lo que el LoRA absorbe en el token disparador.
    texto = f"{args.nombre}, {args.caption}"
    for orden_i, i in enumerate(elegidas, 1):
        destino = imagenes / f"{args.nombre}_{orden_i:03d}.png"
        shutil.copy2(items[i]["ruta"], destino)
        destino.with_suffix(".txt").write_text(texto + "\n")

    toml = salida / "dataset.toml"
    toml.write_text(
        f"""[general]
resolution = [{args.resolucion}, {args.resolucion}]
caption_extension = ".txt"
batch_size = 1
enable_bucket = true
bucket_no_upscale = false

[[datasets]]
image_directory = "{imagenes}"
cache_directory = "{salida / 'cache'}"
num_repeats = {args.repeticiones}
"""
    )

    print(f"\n  dataset  {imagenes}  ({len(elegidas)} imágenes + captions)")
    print(f"  caption  \"{texto}\"")
    print(f"  toml     {toml}")
    print("\nSiguiente paso, cachear latentes y salidas del text encoder:")
    print(f"  cd ~/www/musubi-tuner && ./cachear.sh {toml}")


if __name__ == "__main__":
    main()
