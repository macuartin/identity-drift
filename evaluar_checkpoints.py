#!/usr/bin/env python3
"""Fase 4: genera las escenas de evaluación con cada checkpoint y las mide.

El criterio estaba pre-registrado antes de entrenar: las MISMAS diez escenas con
las MISMAS semillas que la línea base, y gana el checkpoint con mayor cohesión
par a par. Se evalúan todos porque el último suele estar sobreentrenado.

  .venv-medidor/bin/python evaluar_checkpoints.py --base 0.542
"""

import argparse
import json
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import medir_identidad as mi

AQUI = Path(__file__).parent
SALIDAS = Path.home() / "www" / "comfyui" / "output"


def generar(lora: Path, prefijo: str, seed: int) -> None:
    subprocess.run(
        [sys.executable, str(AQUI / "personaje.py"), "escenas",
         "--prefijo", prefijo, "--seed", str(seed),
         "--lora", f"n0va/{lora.name}", "--timeout", "1800"],
        check=True, cwd=AQUI, stdout=subprocess.DEVNULL,
    )


def medir(app, carpeta: Path) -> dict:
    import numpy as np

    items, fallos = mi.leer_embeddings(app, mi.expandir([str(carpeta)]), "mayor")
    if len(items) < 2:
        return {"error": f"solo {len(items)} caras detectadas"}
    embs = np.stack([i["emb"] for i in items])
    m = embs @ embs.T
    pares = np.array([m[i, j] for i, j in combinations(range(len(items)), 2)])
    return {
        "n": len(items),
        "media": float(pares.mean()),
        "desviacion": float(pares.std()),
        "min": float(pares.min()),
        "sin_cara": len(fallos),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evalúa todos los checkpoints del LoRA.")
    p.add_argument("--loras", default=str(AQUI / "loras"))
    p.add_argument(
        "--patron",
        default="*",
        help="filtra los checkpoints por nombre; imprescindible si hay varios personajes",
    )
    p.add_argument("--base", type=float, default=0.542, help="la línea base a batir")
    p.add_argument("--seed", type=int, default=1111, help="la misma que la línea base")
    p.add_argument("--cada", type=int, default=1, help="evaluar 1 de cada N checkpoints")
    p.add_argument("--json", default=str(AQUI / "medicion-checkpoints.json"))
    args = p.parse_args()

    checkpoints = sorted(Path(args.loras).glob(f"{args.patron}.safetensors"))[:: args.cada]
    if not checkpoints:
        sys.exit(f"No hay checkpoints en {args.loras}")
    print(f"{len(checkpoints)} checkpoints a evaluar, 10 escenas cada uno\n")

    app = mi.cargar_modelo()
    resultados = []
    for ckpt in checkpoints:
        etiqueta = ckpt.stem
        carpeta = SALIDAS / f"eval-{etiqueta}"
        if not carpeta.exists() or len(list(carpeta.glob("*.png"))) < 10:
            print(f"  generando {etiqueta} ...")
            try:
                generar(ckpt, f"eval-{etiqueta}", args.seed)
            except subprocess.CalledProcessError as e:
                print(f"    falló la generación: {e}")
                continue
        r = medir(app, carpeta)
        r["checkpoint"] = etiqueta
        resultados.append(r)
        if "error" in r:
            print(f"  {etiqueta}: {r['error']}")
        else:
            delta = r["media"] - args.base
            print(f"  {etiqueta}: {r['media']:.3f}  ({delta:+.3f} vs base)")

    validos = [r for r in resultados if "media" in r]
    if validos:
        mejor = max(validos, key=lambda r: r["media"])
        print(f"\n  línea base:  {args.base:.3f}")
        print(f"  MEJOR:       {mejor['media']:.3f}  con {mejor['checkpoint']}")
        print(f"  ganancia:    {mejor['media'] - args.base:+.3f}")
        peor_final = validos[-1]
        if peor_final["media"] < mejor["media"] - 0.02:
            print(f"\n  ojo: el último ({peor_final['checkpoint']}, {peor_final['media']:.3f}) "
                  f"es peor que el mejor. Sobreentrenamiento, como avisaba la literatura.")

    Path(args.json).write_text(
        json.dumps({"base": args.base, "resultados": resultados}, indent=2, ensure_ascii=False)
    )
    print(f"\n  medición en {args.json}")


if __name__ == "__main__":
    main()
