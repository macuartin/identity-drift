#!/usr/bin/env python3
"""Chequeo de manos: detecta el fallo más común de los generadores de imagen.

Nace de un caso concreto: una imagen con la mano fusionada con el cuello puntuaba
0,671 en el medidor de identidad, o sea entre las mejores, porque el
reconocimiento facial mira la cara y la cara estaba perfecta. El medidor no ve
las manos, y una mano rota tira abajo una foto entera.

Dos criterios, y el primero es el que de verdad funciona:

1. **Muñeca sin mano.** Si el detector de POSE ve muñecas visibles pero el
   detector de MANOS no encuentra la misma cantidad, hay carne de mano que no es
   reconocible como mano. Ese es exactamente el fallo de fusión o derretido.
   Se comparan cantidades y no posiciones: los dos detectores no coinciden en
   coordenadas cuando hay varias manos, y comparar posiciones daba falsos
   positivos.

2. **Anatomía imposible.** Dentro de un dedo, el hueso proximal es más largo que
   el medio y ese más que el distal. Es una relación estable en cualquier mano
   humana, en cualquier pose. Si se invierte con holgura, el dedo está mal.

⚠️ **Límite honesto y medido**: NO detecta el dedo fantasma, esa mano que aparece
bien formada pero con un pulgar de más flotando al lado. En ese caso el detector
ajusta sus 21 puntos a la mano buena e ignora el añadido. Verificado sobre una
imagen de gimnasio con pulgar sobrante: pasa los dos criterios.
"""

from pathlib import Path

AQUI = Path(__file__).parent
MODELO_MANOS = AQUI / "modelos" / "hand_landmarker.task"
MODELO_POSE = AQUI / "modelos" / "pose_landmarker.task"

MUNECA_IZQ, MUNECA_DER = 15, 16
# Índices de mediapipe: 0 es la muñeca, y cada dedo son cuatro puntos.
DEDOS = {
    "pulgar": (1, 2, 3, 4),
    "indice": (5, 6, 7, 8),
    "medio": (9, 10, 11, 12),
    "anular": (13, 14, 15, 16),
    "menique": (17, 18, 19, 20),
}


def cargar():
    """Devuelve (detector_de_manos, detector_de_pose). Cachear entre imágenes."""
    from mediapipe.tasks import python as mpy
    from mediapipe.tasks.python import vision

    manos = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=mpy.BaseOptions(model_asset_path=str(MODELO_MANOS)),
            num_hands=4,
            min_hand_detection_confidence=0.3,
        )
    )
    pose = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mpy.BaseOptions(model_asset_path=str(MODELO_POSE))
        )
    )
    return manos, pose


def _largo(a, b) -> float:
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2) ** 0.5


def _anatomia(puntos) -> list[str]:
    """Dedos cuyos huesos violan proximal > medio > distal con holgura."""
    malos = []
    for nombre, (a, b, c, d) in DEDOS.items():
        prox = _largo(puntos[a], puntos[b])
        medio = _largo(puntos[b], puntos[c])
        distal = _largo(puntos[c], puntos[d])
        if prox <= 0:
            continue
        # 1,25 de holgura: la perspectiva acorta huesos y no queremos falsos positivos.
        if medio > prox * 1.25 or distal > medio * 1.25:
            malos.append(nombre)
    return malos


def revisar(ruta, manos, pose, umbral_visibilidad: float = 0.5) -> dict:
    import mediapipe as mp

    img = mp.Image.create_from_file(str(ruta))
    res_manos = manos.detect(img)
    res_pose = pose.detect(img)

    munecas = 0
    if res_pose.pose_landmarks:
        for i in (MUNECA_IZQ, MUNECA_DER):
            lm = res_pose.pose_landmarks[0][i]
            if lm.visibility > umbral_visibilidad and 0 <= lm.x <= 1 and 0 <= lm.y <= 1:
                munecas += 1

    detectadas = len(res_manos.hand_landmarks)
    dedos_malos = []
    for puntos in res_manos.hand_landmarks:
        dedos_malos += _anatomia(puntos)

    motivos = []
    if munecas > detectadas:
        motivos.append(f"{munecas - detectadas} muñeca(s) sin mano reconocible")
    if dedos_malos:
        motivos.append("anatomía imposible en " + ", ".join(sorted(set(dedos_malos))))

    return {
        "archivo": f"{Path(ruta).parent.name}/{Path(ruta).name}",
        "munecas": munecas,
        "manos": detectadas,
        "sospechoso": bool(motivos),
        "motivos": motivos,
    }


def main() -> None:
    import argparse
    import sys

    p = argparse.ArgumentParser(description="Revisa manos en imágenes generadas.")
    p.add_argument("imagenes", nargs="+", help="archivos o carpetas")
    args = p.parse_args()

    import medir_identidad as mi

    rutas = mi.expandir(args.imagenes)
    if not rutas:
        sys.exit("No hay imágenes.")

    manos, pose = cargar()
    sospechosas = 0
    for r in rutas:
        d = revisar(r, manos, pose)
        marca = " ⚠" if d["sospechoso"] else "  "
        detalle = "; ".join(d["motivos"]) if d["motivos"] else "ok"
        print(f"{marca} {d['archivo']:<34} muñecas {d['munecas']}  manos {d['manos']}  {detalle}")
        sospechosas += d["sospechoso"]
    print(f"\n  {sospechosas} de {len(rutas)} sospechosas")


if __name__ == "__main__":
    main()
