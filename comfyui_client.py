#!/usr/bin/env python3
"""Cliente común de los workflows: transporte, preparación de fotos y espera.

Lo comparten bizantino.py e historico.py. Requiere el stack de imagen arriba:
  ia-stack imagen   (o  ia-stack ambos)
"""

import json
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

COMFY = "http://127.0.0.1:8188"
COMFY_DIR = Path.home() / "www" / "comfyui"
INPUT_DIR = COMFY_DIR / "input"
OUTPUT_DIR = COMFY_DIR / "output"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
UA = "comfyui-workflows/1.0 (uso personal local)"


def comfy_json(ruta: str, payload: dict | None = None) -> dict:
    datos = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        f"{COMFY}{ruta}", data=datos, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def comprobar_vivo() -> None:
    try:
        comfy_json("/queue")
    except urllib.error.URLError:
        sys.exit("ComfyUI no responde en :8188. Levantalo con:  ia-stack imagen")


def _bajar(url: str, destino: Path) -> Path:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as resp:
        destino.write_bytes(resp.read())
    return destino


def descargar_commons(titulo: str) -> Path:
    """Baja un archivo de Wikimedia Commons por título (`File:Algo.jpg`)."""
    consulta = urllib.parse.urlencode(
        {
            "action": "query",
            "titles": titulo,
            "prop": "imageinfo",
            "iiprop": "url|size|extmetadata",
            "format": "json",
        }
    )
    with urllib.request.urlopen(
        urllib.request.Request(f"{COMMONS_API}?{consulta}", headers={"User-Agent": UA}),
        timeout=60,
    ) as resp:
        paginas = json.loads(resp.read())["query"]["pages"]

    info = next(iter(paginas.values())).get("imageinfo")
    if not info:
        sys.exit(f"Commons no tiene ese archivo: {titulo}")

    url = info[0]["url"].split("?")[0]
    licencia = info[0]["extmetadata"].get("LicenseShortName", {}).get("value", "?")
    nombre = "ref-" + urllib.parse.unquote(url.rsplit("/", 1)[-1])
    destino = INPUT_DIR / nombre
    if not destino.exists():
        _bajar(url, destino)
    print(
        f"  referencia: {nombre} ({info[0]['width']}x{info[0]['height']}, {licencia})"
    )
    return destino


def preparar_foto(ruta: str, recorte: str | None = None) -> str:
    """Deja la imagen en el input/ de ComfyUI y devuelve su nombre.

    Acepta una ruta local, un nombre ya presente en input/, una URL o un título
    de Wikimedia Commons (`File:...`). Convierte HEIC y aplica recorte previo.
    """
    if ruta.startswith("File:"):
        origen = descargar_commons(ruta)
    elif ruta.startswith(("http://", "https://")):
        origen = _bajar(ruta, INPUT_DIR / ("ref-" + ruta.rsplit("/", 1)[-1].split("?")[0]))
    else:
        origen = Path(ruta).expanduser()
        if not origen.exists():
            candidata = INPUT_DIR / ruta
            if not candidata.exists():
                sys.exit(f"No encuentro la imagen: {ruta}")
            origen = candidata

    es_heic = origen.suffix.lower() in {".heic", ".heif"}
    # ComfyUI abre jpg/png sin problema, pero un grayscale de archivo histórico o
    # un HEIC de iPhone conviene normalizarlos a PNG RGB antes de entrar al grafo.
    if not (es_heic or recorte or origen.suffix.lower() in {".jpg", ".jpeg"}):
        if origen.parent != INPUT_DIR:
            shutil.copy2(origen, INPUT_DIR / origen.name)
        return origen.name

    from PIL import Image, ImageOps

    if es_heic:
        from pillow_heif import register_heif_opener

        register_heif_opener()

    imagen = ImageOps.exif_transpose(Image.open(origen)).convert("RGB")
    sufijo = "-prep"
    if recorte:
        try:
            x, y, w, h = (int(v) for v in recorte.split(","))
        except ValueError:
            sys.exit("--recorte espera X,Y,ANCHO,ALTO en píxeles")
        imagen = imagen.crop((x, y, x + w, y + h))
        sufijo = "-crop"

    destino = INPUT_DIR / f"{origen.stem}{sufijo}.png"
    imagen.save(destino)
    print(f"  preparada: {destino.name} ({imagen.width}x{imagen.height})")
    return destino.name


def esperar(prompt_id: str, timeout: int) -> list[str]:
    inicio = time.time()
    ultimo_aviso = 0.0
    while time.time() - inicio < timeout:
        historial = comfy_json(f"/history/{prompt_id}")
        if prompt_id in historial:
            entrada = historial[prompt_id]
            estado = entrada.get("status", {})
            if estado.get("status_str") == "error":
                for nombre, mensaje in estado.get("messages", []):
                    if nombre == "execution_error":
                        sys.exit(f"ComfyUI falló: {mensaje.get('exception_message')}")
                sys.exit("ComfyUI falló, mirá ~/www/comfyui/comfyui.log")
            return [
                img["filename"]
                for salida in entrada.get("outputs", {}).values()
                for img in salida.get("images", [])
            ]
        transcurrido = time.time() - inicio
        if transcurrido - ultimo_aviso >= 30:
            ultimo_aviso = transcurrido
            print(f"  ... {int(transcurrido)}s")
        time.sleep(2)
    sys.exit(
        f"Se agotó el timeout de {timeout}s. El trabajo puede seguir en la cola de "
        f"ComfyUI: mirá {OUTPUT_DIR}"
    )


def encolar(grafo: dict, timeout: int) -> list[str]:
    respuesta = comfy_json("/prompt", {"prompt": grafo})
    return esperar(respuesta["prompt_id"], timeout)


def args_comunes(p) -> None:
    """Opciones que comparten todos los workflows."""
    p.add_argument("--seed", type=int, help="por defecto, aleatorio")
    p.add_argument("-n", type=int, default=1, help="cuántas variantes (seeds distintos)")
    p.add_argument("--recorte", help="recorte previo de la foto: X,Y,ANCHO,ALTO")
    p.add_argument("--pasos", type=int, help="pisa los pasos de la calidad elegida")
    p.add_argument("--cfg", type=float, help="pisa el cfg de la calidad elegida")
    p.add_argument("--prompt", help="prompt completo a mano, ignora el resto")
    p.add_argument("--timeout", type=int, help="segundos de espera por imagen")
    p.add_argument("--dry-run", action="store_true", help="imprime el prompt y sale")
