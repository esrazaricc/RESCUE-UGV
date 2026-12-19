"""Prepare a local Gazebo scene without modifying archived evidence."""

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("scene", nargs="?", default="v2.sdf")
args = parser.parse_args()

source = Path(args.scene).resolve()
text = source.read_text()

missing = []
count = 0

def remap(match):
    global count
    relative = match.group(1)
    asset = (ROOT / "assets" / relative).resolve()

    if not asset.is_relative_to(ROOT / "assets"):
        raise ValueError("Invalid asset path")

    if not asset.is_file():
        missing.append(str(asset))
        return match.group(0)

    count += 1
    return asset.as_uri()

text = re.sub(
    r'file:///home/esra/[^<"\n]*?/assets/([^<"\n]+)',
    remap,
    text
)

if missing:
    raise SystemExit("MISSING ASSETS:\n" + "\n".join(missing))

output = source.with_name(source.stem + "_local.sdf")
output.write_text(text)

print("REMAPPED", count)
print("OUTPUT", output)
print("LOCAL_SCENE_READY")
