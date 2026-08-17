#!/usr/bin/env python3
"""Mide consistencia de identidad facial entre imágenes generadas.

Calcula la matriz de similitud coseno par a par entre embeddings faciales
(ArcFace vía insightface buffalo_l) y resume media, dispersión y outliers.

Para un personaje sintético la pregunta correcta es la cohesión del CONJUNTO,
no la fidelidad a un original que no existe. Por eso el modo por defecto es
par a par y `--ref` es opcional.

Correr con el venv propio:
  .venv-medidor/bin/python medir_identidad.py ~/www/comfyui/output/bizantino_*.png
"""

import argparse
import json
import sys
import warnings
from itertools import combinations
from pathlib import Path

warnings.filterwarnings("ignore")

# Vara publicada (PuLID sobre DivID-120, CurricularFace): IPAdapter 0,619,
# InstantID 0,725, PuLID 0,733. Ver la memoria «Identidad consistente en
# personajes sintéticos» en la KB.
BANDAS = [
    (0.75, "excelente, por encima del mejor método publicado"),
    (0.60, "bueno, en la banda de los métodos publicados"),
    (0.45, "flojo, se reconoce pero deriva"),
    (0.32, "apenas por encima del umbral de verificación"),
    (0.00, "no es la misma persona"),
]

# deepface configura ArcFace con umbral 0,68 de DISTANCIA coseno, o sea 0,32 de
# similitud. Es otra implementación de ArcFace que la de insightface, así que
# esto es una referencia, no un umbral calibrado para buffalo_l.
UMBRAL_VERIFICACION = 0.32


def cargar_modelo(nombre: str = "buffalo_l"):
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name=nombre, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    return app


def detectar(app, imagen):
    """Detecta caras probando una escalera de configuraciones.

    Un recorte muy ceñido de cara NO se detecta con det_size grande: la cara
    queda más grande que los anchors del detector. Verificado con referencia.png,
    que da 0 caras a 640 y 1 a 320. El padding le devuelve el contexto que el
    detector espera.
    """
    import cv2

    intentos = [(640, 0.0), (640, 0.5), (320, 0.0), (320, 0.5)]
    for det, margen in intentos:
        entrada = imagen
        if margen:
            alto, ancho = imagen.shape[:2]
            bx, by = int(ancho * margen), int(alto * margen)
            entrada = cv2.copyMakeBorder(
                imagen, by, by, bx, bx, cv2.BORDER_REPLICATE
            )
        app.prepare(ctx_id=-1, det_size=(det, det))
        caras = app.get(entrada)
        if caras:
            return caras
    return []


def elegir_cara(caras, criterio: str):
    if criterio == "mayor":
        return max(caras, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    if criterio == "izquierda":
        return min(caras, key=lambda f: f.bbox[0])
    if criterio == "derecha":
        return max(caras, key=lambda f: f.bbox[2])
    raise ValueError(criterio)


def expandir(rutas: list[str]) -> list[Path]:
    salida = []
    for r in rutas:
        p = Path(r).expanduser()
        if p.is_dir():
            salida += sorted(
                q for q in p.iterdir() if q.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
            )
        elif p.exists():
            salida.append(p)
        else:
            print(f"  aviso: no existe, lo salteo: {r}", file=sys.stderr)
    return salida


def leer_embeddings(app, rutas: list[Path], criterio: str) -> tuple[list, list]:
    import cv2

    resultados, fallos = [], []
    for ruta in rutas:
        imagen = cv2.imread(str(ruta))
        if imagen is None:
            fallos.append((ruta, "no se pudo leer"))
            continue
        caras = detectar(app, imagen)
        if not caras:
            fallos.append((ruta, "sin cara detectada"))
            continue
        cara = elegir_cara(caras, criterio)
        resultados.append(
            {"ruta": ruta, "emb": cara.normed_embedding, "caras": len(caras)}
        )
    return resultados, fallos


def _nombre(ruta: Path) -> str:
    """Las salidas de ComfyUI se llaman todas igual; el padre es lo que distingue."""
    return f"{ruta.parent.name}/{ruta.name}" if ruta.name.startswith("cand") else ruta.name


def interpretar(valor: float) -> str:
    for corte, texto in BANDAS:
        if valor >= corte:
            return texto
    return ""


def main() -> None:
    p = argparse.ArgumentParser(
        description="Consistencia de identidad facial entre imágenes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "ejemplos:\n"
            "  medir_identidad.py ~/www/comfyui/output/bizantino_*.png\n"
            "  medir_identidad.py salidas/ --ref input/referencia.png\n"
            "  medir_identidad.py salidas/ --cohesivo 8 --json medicion.json\n"
            "  medir_identidad.py foto.png --cara izquierda   # escenas con varias caras\n"
        ),
    )
    p.add_argument("imagenes", nargs="+", help="archivos, globs ya expandidos, o carpetas")
    p.add_argument("--ref", help="foto de referencia; añade la similitud contra ella")
    p.add_argument(
        "--cara",
        choices=["mayor", "izquierda", "derecha"],
        default="mayor",
        help="cuál cara usar si hay varias en el cuadro",
    )
    p.add_argument(
        "--cohesivo",
        type=int,
        metavar="N",
        help="además, el subconjunto de N imágenes más coherente entre sí",
    )
    p.add_argument("--json", help="volcar la medición a un archivo")
    p.add_argument("--modelo", default="buffalo_l")
    p.add_argument(
        "--manos",
        action="store_true",
        help="además, revisar manos (fusiones y anatomía imposible)",
    )
    args = p.parse_args()

    rutas = expandir(args.imagenes)
    if len(rutas) < 1:
        sys.exit("No hay imágenes que medir.")

    import numpy as np

    app = cargar_modelo(args.modelo)
    items, fallos = leer_embeddings(app, rutas, args.cara)

    for ruta, motivo in fallos:
        print(f"  ⚠ {ruta.name}: {motivo}")
    if not items:
        sys.exit("Ninguna imagen tenía una cara detectable.")

    embs = np.stack([i["emb"] for i in items])
    # Los embeddings vienen L2-normalizados, así que el producto punto ES el coseno.
    matriz = embs @ embs.T
    n = len(items)

    resumen = {"n": n, "modelo": args.modelo, "sin_cara": [f.name for f, _ in fallos]}

    if n >= 2:
        pares = np.array([matriz[i, j] for i, j in combinations(range(n), 2)])
        # Similitud media de cada imagen contra el resto: delata al outlier.
        medias = [(matriz[i].sum() - 1.0) / (n - 1) for i in range(n)]
        resumen["par_a_par"] = {
            "media": float(pares.mean()),
            "desviacion": float(pares.std()),
            "min": float(pares.min()),
            "max": float(pares.max()),
        }

        print(f"\nConsistencia del conjunto ({n} imágenes, {len(pares)} pares)")
        print(f"  media       {pares.mean():.3f}   {interpretar(float(pares.mean()))}")
        print(f"  desviación  {pares.std():.3f}")
        print(f"  rango       {pares.min():.3f} a {pares.max():.3f}")

        orden = sorted(range(n), key=lambda i: medias[i])
        print("\nPor imagen, similitud media contra el resto:")
        for i in reversed(orden):
            marca = "  " if medias[i] >= UMBRAL_VERIFICACION else " ⚠"
            extra = f"  ({items[i]['caras']} caras)" if items[i]["caras"] > 1 else ""
            print(f"{marca} {medias[i]:.3f}  {_nombre(items[i]['ruta'])}{extra}")
        resumen["por_imagen"] = {
            _nombre(items[i]["ruta"]): float(medias[i]) for i in range(n)
        }

        peor = orden[0]
        if medias[peor] < pares.mean() - 2 * pares.std():
            print(f"\n  El outlier claro es {items[peor]['ruta'].name}.")

        if args.cohesivo and args.cohesivo < n:
            k = args.cohesivo
            elegidas = sorted(orden[-k:])
            sub = matriz[np.ix_(elegidas, elegidas)]
            sub_pares = np.array([sub[i, j] for i, j in combinations(range(k), 2)])
            print(f"\nSubconjunto más cohesionado ({k} imágenes): media {sub_pares.mean():.3f}")
            for i in elegidas:
                print(f"    {items[i]['ruta'].name}")
            resumen["cohesivo"] = {
                "n": k,
                "media": float(sub_pares.mean()),
                "imagenes": [items[i]["ruta"].name for i in elegidas],
            }

    if args.ref:
        ref_items, ref_fallos = leer_embeddings(app, expandir([args.ref]), args.cara)
        if ref_fallos:
            print(f"\n  ⚠ la referencia no tiene cara detectable: {args.ref}")
        else:
            ref = ref_items[0]["emb"]
            sims = embs @ ref
            print(f"\nContra la referencia ({Path(args.ref).name})")
            print(f"  media       {sims.mean():.3f}   {interpretar(float(sims.mean()))}")
            for i in sorted(range(n), key=lambda i: -sims[i]):
                marca = "  " if sims[i] >= UMBRAL_VERIFICACION else " ⚠"
                print(f"{marca} {sims[i]:.3f}  {items[i]['ruta'].name}")
            resumen["contra_referencia"] = {
                "archivo": Path(args.ref).name,
                "media": float(sims.mean()),
                "por_imagen": {items[i]["ruta"].name: float(sims[i]) for i in range(n)},
            }

    print(
        f"\n  Referencia: {UMBRAL_VERIFICACION} es el umbral de verificación "
        f"(deepface, ArcFace); 0,733 es PuLID en su paper."
    )

    if args.manos:
        # El medidor de identidad mira la cara y no ve las manos: una mano fusionada
        # puede puntuar entre las mejores. Verificado.
        import manos as mn

        det_manos, det_pose = mn.cargar()
        print("\nRevisión de manos")
        sospechosas = []
        for it in items:
            r = mn.revisar(it["ruta"], det_manos, det_pose)
            if r["sospechoso"]:
                sospechosas.append(r)
                print(f" ⚠ {r['archivo']}: {'; '.join(r['motivos'])}")
        print(f"  {len(sospechosas)} de {n} con manos sospechosas")
        resumen["manos_sospechosas"] = [r["archivo"] for r in sospechosas]

    if args.json:
        Path(args.json).write_text(json.dumps(resumen, indent=2, ensure_ascii=False))
        print(f"  medición en {args.json}")


if __name__ == "__main__":
    main()
