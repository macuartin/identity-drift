#!/usr/bin/env python3
"""Convierte un grafo en formato API al formato de la UI de ComfyUI.

El formato API (class_type/inputs) es lo que come POST /prompt; el navegador de
workflows de la UI necesita nodos con posición, sockets y links. Los tipos y el
orden de los widgets se leen de /object_info, así que no hay que mantenerlos a mano.

  ./api_a_ui.py workflow_bizantino_api.json ~/www/comfyui/user/default/workflows/bizantino.json
"""

import json
import sys
import urllib.request
from pathlib import Path

COMFY = "http://127.0.0.1:8188"
ANCHO_COLUMNA = 420
ALTO_FILA = 260


def object_info(clase: str) -> dict:
    with urllib.request.urlopen(f"{COMFY}/object_info/{clase}", timeout=30) as r:
        return json.loads(r.read())[clase]


def profundidades(api: dict) -> dict[str, int]:
    """Profundidad topológica de cada nodo, para repartirlos en columnas."""
    memo: dict[str, int] = {}

    def calcular(nid: str) -> int:
        if nid in memo:
            return memo[nid]
        memo[nid] = 0  # corta ciclos, aunque un grafo válido no los tiene
        entradas = [
            v[0]
            for v in api[nid]["inputs"].values()
            if isinstance(v, list) and len(v) == 2 and str(v[0]) in api
        ]
        memo[nid] = 1 + max((calcular(str(e)) for e in entradas), default=-1)
        return memo[nid]

    return {nid: calcular(nid) for nid in api}


def convertir(api: dict) -> dict:
    info = {nid: object_info(n["class_type"]) for nid, n in api.items()}
    prof = profundidades(api)

    fila_por_columna: dict[int, int] = {}
    nodos: dict[str, dict] = {}
    for nid in sorted(api, key=lambda k: (prof[k], int(k))):
        nodo = api[nid]
        spec = info[nid]
        columna = prof[nid]
        fila = fila_por_columna.get(columna, 0)
        fila_por_columna[columna] = fila + 1

        entradas, widgets = [], []
        orden = spec.get("input_order") or {}
        nombres = [n for grupo in ("required", "optional") for n in orden.get(grupo, [])]
        if not nombres:  # object_info viejo, sin input_order
            nombres = list(spec["input"].get("required", {})) + list(
                spec["input"].get("optional", {})
            )

        for nombre in nombres:
            declarado = spec["input"].get("required", {}).get(nombre) or spec["input"].get(
                "optional", {}
            ).get(nombre)
            tipo = declarado[0] if declarado else "*"
            opciones = declarado[1] if declarado and len(declarado) > 1 else {}
            valor = nodo["inputs"].get(nombre)

            if isinstance(valor, list) and len(valor) == 2 and str(valor[0]) in api:
                entradas.append({"name": nombre, "type": tipo, "link": None})
            elif nombre in nodo["inputs"]:
                widgets.append(valor)
                if isinstance(opciones, dict) and opciones.get("control_after_generate"):
                    widgets.append("fixed")

        salidas = [
            {
                "name": spec.get("output_name", spec["output"])[i] or spec["output"][i],
                "type": spec["output"][i],
                "links": [],
                "slot_index": i,
            }
            for i in range(len(spec["output"]))
        ]

        nodos[nid] = {
            "id": int(nid),
            "type": nodo["class_type"],
            "title": nodo.get("_meta", {}).get("title", spec.get("display_name")),
            "pos": [100 + columna * ANCHO_COLUMNA, 100 + fila * ALTO_FILA],
            "size": [380, 120 + 26 * (len(widgets) + len(entradas))],
            "flags": {},
            "order": 0,
            "mode": 0,
            "inputs": entradas,
            "outputs": salidas,
            "properties": {"Node name for S&R": nodo["class_type"]},
            "widgets_values": widgets,
        }

    for orden, nid in enumerate(sorted(nodos, key=lambda k: (prof[k], int(k)))):
        nodos[nid]["order"] = orden

    links, siguiente = [], 1
    for nid, nodo in api.items():
        for nombre, valor in nodo["inputs"].items():
            if not (isinstance(valor, list) and len(valor) == 2 and str(valor[0]) in api):
                continue
            origen, slot = str(valor[0]), valor[1]
            destino_slot = next(
                i for i, e in enumerate(nodos[nid]["inputs"]) if e["name"] == nombre
            )
            tipo = nodos[nid]["inputs"][destino_slot]["type"]
            nodos[nid]["inputs"][destino_slot]["link"] = siguiente
            nodos[origen]["outputs"][slot]["links"].append(siguiente)
            links.append([siguiente, int(origen), slot, int(nid), destino_slot, tipo])
            siguiente += 1

    return {
        "last_node_id": max(int(n) for n in api),
        "last_link_id": siguiente - 1,
        "nodes": [nodos[n] for n in sorted(nodos, key=lambda k: int(k))],
        "links": links,
        "groups": [],
        "config": {},
        "extra": {},
        "version": 0.4,
    }


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(f"uso: {Path(sys.argv[0]).name} <api.json> <salida-ui.json>")
    entrada, salida = Path(sys.argv[1]), Path(sys.argv[2])
    ui = convertir(json.loads(entrada.read_text()))
    salida.write_text(json.dumps(ui, indent=2, ensure_ascii=False))
    print(f"{salida}  ({len(ui['nodes'])} nodos, {len(ui['links'])} links)")


if __name__ == "__main__":
    main()
