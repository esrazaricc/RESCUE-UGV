import math
import random
import struct
import zlib
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path.home() / "rescue_ugv"
SOURCE = ROOT / "worlds/rescue_disaster_world_v3.sdf"
OUTPUT = ROOT / "worlds/rescue_disaster_world_v4.sdf"
TEXTURES = ROOT / "assets/textures"
SIZE = 256

if not SOURCE.is_file():
    raise SystemExit("HATA: V3 dunyasi bulunamadi.")

if OUTPUT.exists():
    raise SystemExit("HATA: V4 zaten var. Eski dosya korunuyor.")

TEXTURES.mkdir(parents=True, exist_ok=True)


def png_chunk(kind, data):
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    )


def make_texture(name, base, seed, cracks):
    rng = random.Random(seed)
    pixels = bytearray(SIZE * SIZE * 3)

    # Betonun grenli ve lekeli yuzeyi.
    coarse = [
        [rng.randrange(-19, 20) for _ in range(16)]
        for _ in range(16)
    ]

    for y in range(SIZE):
        for x in range(SIZE):
            grain = rng.randrange(-17, 18)
            stain = coarse[y // 16][x // 16]
            value = grain + stain

            pos = (y * SIZE + x) * 3

            for channel in range(3):
                pixels[pos + channel] = max(
                    20, min(235, base[channel] + value)
                )

    def dot(x, y, shade, radius=1):
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                xx = x + dx
                yy = y + dy

                if 0 <= xx < SIZE and 0 <= yy < SIZE:
                    pos = (yy * SIZE + xx) * 3

                    for channel in range(3):
                        pixels[pos + channel] = shade

    # Kirik ve catlak izleri.
    for _ in range(cracks):
        x = rng.randrange(20, 230)
        y = rng.randrange(10, 220)
        direction = rng.uniform(-math.pi, math.pi)

        for _ in range(rng.randrange(25, 70)):
            x += int(round(math.cos(direction) * 2))
            y += int(round(math.sin(direction) * 2))
            direction += rng.uniform(-0.22, 0.22)

            if not (2 <= x < 254 and 2 <= y < 254):
                break

            dot(x, y, rng.randrange(35, 75))

    raw = bytearray()

    for y in range(SIZE):
        raw.append(0)
        begin = y * SIZE * 3
        raw.extend(pixels[begin:begin + SIZE * 3])

    header = struct.pack(
        ">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0
    )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", header)
        + png_chunk(b"IDAT", zlib.compress(bytes(raw)))
        + png_chunk(b"IEND", b"")
    )

    path = TEXTURES / name
    path.write_bytes(png)
    print("DOKU HAZIR:", path.name)
    return path


concrete = make_texture(
    "v4_cracked_concrete.png",
    (139, 134, 126), 2026, 12
)

rubble = make_texture(
    "v4_rubble_concrete.png",
    (112, 107, 99), 2027, 7
)


tree = ET.parse(SOURCE)
world = tree.getroot().find("world")

if world is None:
    raise SystemExit("HATA: World bulunamadi.")

world.set("name", "rescue_disaster_world_v4")

updated = 0

for model in world.findall("model"):
    name = model.get("name", "").lower()

    # Zemin ve kazazede maketini degistirmiyoruz.
    if name != "collapsed_building_A".lower() and not any(
        word in name for word in (
            "wall", "rubble", "debris", "concrete",
            "beam", "navigation_blocker"
        )
    ):
        continue

    for link in model.findall("link"):
        part_name = link.get("name", "").lower()

        for visual in link.findall("visual"):
            # Yalnizca kutu yuzeylere doku uygula.
            # UV bilgisi olmayan DAE/OBJ modellere dokunma.
            if visual.find("./geometry/box") is None:
                continue

            use_rubble = any(
                word in name + " " + part_name
                for word in ("rubble", "debris", "fallen_column")
            )

            texture = rubble if use_rubble else concrete

            material = visual.find("material")

            if material is None:
                material = ET.SubElement(visual, "material")

            # Varsa eski PBR tanimini kaldir.
            old_pbr = material.find("pbr")

            if old_pbr is not None:
                material.remove(old_pbr)

            # Doku renginin kararmamasi icin.
            for tag in ("ambient", "diffuse"):
                element = material.find(tag)

                if element is None:
                    element = ET.SubElement(material, tag)

                element.text = "1 1 1 1"

            pbr = ET.SubElement(material, "pbr")
            metal = ET.SubElement(pbr, "metal")

            ET.SubElement(
                metal, "albedo_map"
            ).text = str(texture.resolve())

            ET.SubElement(
                metal, "roughness"
            ).text = "0.92"

            ET.SubElement(
                metal, "metalness"
            ).text = "0.0"

            updated += 1


if updated == 0:
    raise SystemExit("HATA: Dokulanacak kutu yuzey bulunamadi.")

ET.indent(tree, space="  ")
tree.write(OUTPUT, encoding="utf-8", xml_declaration=True)

# Dosyanin temel XML yapisini kontrol et.
ET.parse(OUTPUT)

print("\nRESCUE-UGV V4 HAZIR")
print("Yeni doku sayisi: 2")
print("Dokulanan yuzey sayisi:", updated)
print("Dunya:", world.get("name"))
print("Dosya:", OUTPUT)
print("V3 dunyasi korundu.")
