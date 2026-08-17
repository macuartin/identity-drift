#!/usr/bin/env python3
"""Convierte el VAE de FLUX.2 de formato diffusers al formato original de BFL.

Hace falta porque los repos abiertos de klein solo publican el VAE en formato
diffusers (`down_blocks.0.resnets.0...`) y musubi carga el formato original
(`encoder.down.0.block.0...`). El `ae.safetensors` bueno vive únicamente en
FLUX.2-dev, que es un repo gated.

El mapeo es determinista, pero tiene dos trampas que hacen que un error salga
como imagen basura en silencio en vez de como excepción:

  1. Los bloques del decoder van EN ORDEN INVERSO entre los dos formatos.
  2. La atención del mid block es Linear en diffusers y Conv2d 1x1 en el
     original, así que hay que reencuadrar los pesos a 4 dimensiones.

Por eso el script termina con un round-trip: codifica y decodifica una imagen
real y reporta el PSNR. Si el mapeo estuviera mal, el PSNR se desploma.

  .venv/bin/python convertir_vae.py entrada.safetensors salida.safetensors [--verificar foto.png]
"""

import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def convertir(sd: dict) -> dict:
    nuevo = {}
    n_bloques_dec = 4  # FLUX.2 usa 4 niveles, igual que SD

    def resnet(prefijo_d: str, prefijo_o: str) -> None:
        for a, b in [
            ("norm1", "norm1"), ("conv1", "conv1"),
            ("norm2", "norm2"), ("conv2", "conv2"),
            ("conv_shortcut", "nin_shortcut"),
        ]:
            for sufijo in ("weight", "bias"):
                k = f"{prefijo_d}.{a}.{sufijo}"
                if k in sd:
                    nuevo[f"{prefijo_o}.{b}.{sufijo}"] = sd[k]

    def atencion(prefijo_d: str, prefijo_o: str) -> None:
        for a, b in [
            ("group_norm", "norm"), ("to_q", "q"), ("to_k", "k"),
            ("to_v", "v"), ("to_out.0", "proj_out"),
        ]:
            for sufijo in ("weight", "bias"):
                k = f"{prefijo_d}.{a}.{sufijo}"
                if k not in sd:
                    continue
                t = sd[k]
                # q/k/v/proj_out son Linear (out,in) en diffusers y Conv2d 1x1 en
                # el original. La norm NO se toca.
                if b != "norm" and sufijo == "weight" and t.ndim == 2:
                    t = t.unsqueeze(-1).unsqueeze(-1)
                nuevo[f"{prefijo_o}.{b}.{sufijo}"] = t

    for lado in ("encoder", "decoder"):
        for a, b in [("conv_in", "conv_in"), ("conv_out", "conv_out"),
                     ("conv_norm_out", "norm_out")]:
            for sufijo in ("weight", "bias"):
                k = f"{lado}.{a}.{sufijo}"
                if k in sd:
                    nuevo[f"{lado}.{b}.{sufijo}"] = sd[k]
        resnet(f"{lado}.mid_block.resnets.0", f"{lado}.mid.block_1")
        resnet(f"{lado}.mid_block.resnets.1", f"{lado}.mid.block_2")
        atencion(f"{lado}.mid_block.attentions.0", f"{lado}.mid.attn_1")

    # Encoder: los niveles van en el mismo orden en los dos formatos.
    i = 0
    while any(k.startswith(f"encoder.down_blocks.{i}.") for k in sd):
        j = 0
        while any(k.startswith(f"encoder.down_blocks.{i}.resnets.{j}.") for k in sd):
            resnet(f"encoder.down_blocks.{i}.resnets.{j}", f"encoder.down.{i}.block.{j}")
            j += 1
        for sufijo in ("weight", "bias"):
            k = f"encoder.down_blocks.{i}.downsamplers.0.conv.{sufijo}"
            if k in sd:
                nuevo[f"encoder.down.{i}.downsample.conv.{sufijo}"] = sd[k]
        i += 1

    # Decoder: ¡ORDEN INVERSO! up_blocks.0 del formato diffusers es up.3 del original.
    i = 0
    while any(k.startswith(f"decoder.up_blocks.{i}.") for k in sd):
        destino = n_bloques_dec - 1 - i
        j = 0
        while any(k.startswith(f"decoder.up_blocks.{i}.resnets.{j}.") for k in sd):
            resnet(f"decoder.up_blocks.{i}.resnets.{j}", f"decoder.up.{destino}.block.{j}")
            j += 1
        for sufijo in ("weight", "bias"):
            k = f"decoder.up_blocks.{i}.upsamplers.0.conv.{sufijo}"
            if k in sd:
                nuevo[f"decoder.up.{destino}.upsample.conv.{sufijo}"] = sd[k]
        i += 1

    # FLUX.2 lleva un BatchNorm en la raíz que no existe en el VAE clásico de SD:
    # se copia tal cual, sin renombrar.
    for k in sd:
        if k.startswith("bn."):
            nuevo[k] = sd[k]

    # En FLUX.2 estos dos van anidados, no en la raíz como en diffusers.
    for origen, destino in [("quant_conv", "encoder.quant_conv"),
                            ("post_quant_conv", "decoder.post_quant_conv")]:
        for sufijo in ("weight", "bias"):
            if f"{origen}.{sufijo}" in sd:
                nuevo[f"{destino}.{sufijo}"] = sd[f"{origen}.{sufijo}"]

    return nuevo


def verificar(ruta_ae: Path, ruta_img: Path) -> float:
    """Round-trip: codifica y decodifica una imagen y devuelve el PSNR."""
    import numpy as np
    from PIL import Image
    from musubi_tuner.flux_2 import flux2_utils

    ae = flux2_utils.load_ae(str(ruta_ae), dtype=torch.bfloat16, device="cpu", disable_mmap=True)
    ae.eval()

    img = Image.open(ruta_img).convert("RGB").resize((512, 512), Image.LANCZOS)
    x = torch.from_numpy(np.array(img)).float().permute(2, 0, 1)[None] / 127.5 - 1.0

    with torch.no_grad():
        z = ae.encode(x.to(torch.bfloat16))
        y = ae.decode(z).float()

    x01 = (x.clamp(-1, 1) + 1) / 2
    y01 = (y.clamp(-1, 1) + 1) / 2
    mse = torch.mean((x01 - y01) ** 2).item()
    return float("inf") if mse == 0 else 10 * torch.log10(torch.tensor(1.0 / mse)).item()


def main() -> None:
    p = argparse.ArgumentParser(description="VAE de FLUX.2: diffusers → formato BFL.")
    p.add_argument("entrada")
    p.add_argument("salida")
    p.add_argument("--verificar", help="imagen para el round-trip de comprobación")
    args = p.parse_args()

    sd = load_file(args.entrada)
    print(f"entrada: {len(sd)} tensores")
    nuevo = convertir(sd)
    print(f"salida:  {len(nuevo)} tensores")

    faltan = len(sd) - len(nuevo)
    if faltan:
        print(f"  aviso: {faltan} tensores de diferencia (num_batches_tracked y similares no se mapean)")

    save_file(nuevo, args.salida)
    print(f"escrito: {args.salida}")

    if args.verificar:
        psnr = verificar(Path(args.salida), Path(args.verificar))
        print(f"\nround-trip PSNR: {psnr:.1f} dB")
        if psnr < 20:
            sys.exit("PSNR demasiado bajo: el mapeo está mal, NO usar este archivo")
        print("  el VAE reconstruye correctamente")


if __name__ == "__main__":
    main()
