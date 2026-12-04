import argparse
import json
import math
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq

MODEL = "HuggingFaceTB/SmolVLM-500M-Instruct"

class VictimVerifier:
    def __init__(self):
        torch.set_num_threads(2)

        print("VLM_YUKLENIYOR:", MODEL, flush=True)

        self.processor = AutoProcessor.from_pretrained(MODEL)

        self.model = AutoModelForVision2Seq.from_pretrained(
            MODEL,
            torch_dtype=torch.float32,
            attn_implementation="eager"
        ).to("cpu").eval()

        print("VLM_HAZIR:", MODEL, flush=True)

    def verify(self, image, bbox=None):
        if bbox is not None:
            x1, y1, x2, y2 = map(float, bbox)

            if not all(math.isfinite(v) for v in bbox):
                raise ValueError("Gecersiz bounding box")

            if not (
                0 <= x1 < x2 <= image.width
                and 0 <= y1 < y2 <= image.height
            ):
                raise ValueError("Bounding box goruntu disinda")

            pad = max(4, int(max(x2-x1, y2-y1)*0.20))

            image = image.crop((
                max(0, int(x1)-pad),
                max(0, int(y1)-pad),
                min(image.width, math.ceil(x2)+pad),
                min(image.height, math.ceil(y2)+pad)
            ))

        prompt = (
            "Inspect the central object in this disaster rubble image. "
            "Is it a visible human body, a piece of debris, "
            "or impossible to determine? "
            "A human may be lying down, sitting, injured or partially hidden. "
            "Do not guess from a human-like silhouette alone. "
            "If visual evidence is insufficient, answer UNCERTAIN. "
            "Return only one word: PERSON, DEBRIS or UNCERTAIN."
        )

        messages = [{
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt}
            ]
        }]

        text = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True
        )

        inputs = self.processor(
            text=text,
            images=[image],
            return_tensors="pt"
        ).to("cpu")

        started = time.monotonic()

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=16,
                do_sample=False
            )

        generated = output[:, inputs["input_ids"].shape[1]:]

        answer = self.processor.batch_decode(
            generated,
            skip_special_tokens=True
        )[0].strip()

        normalized = answer.upper().strip(" .!\n")

        verdict = (
            normalized
            if normalized in ("PERSON", "DEBRIS", "UNCERTAIN")
            else "UNCERTAIN"
        )

        return {
            "verdict": verdict,
            "raw_response": answer,
            "inference_seconds": round(
                time.monotonic()-started, 3
            ),
            "model": MODEL,
            "advisory_only": True
        }

def main():
    parser = argparse.ArgumentParser()

    source = parser.add_mutually_exclusive_group(
        required=True
    )

    source.add_argument("--image")
    source.add_argument("--report")

    args = parser.parse_args()

    bbox = None

    if args.report:
        report = json.loads(Path(args.report).read_text())
        candidate = report.get("victim_candidate") or {}
        image_path = candidate.get("evidence_image")

        if not image_path:
            raise RuntimeError("Adayin orijinal goruntusu yok")

        bbox = candidate["bbox"]
    else:
        image_path = args.image

    image = Image.open(image_path).convert("RGB")

    verifier = VictimVerifier()
    result = verifier.verify(image, bbox)

    result["image"] = str(image_path)
    result["bbox"] = bbox

    outdir = Path("runs/vlm_verification")
    outdir.mkdir(parents=True, exist_ok=True)

    output = outdir / f"verification_{time.time_ns()}.json"

    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2)
    )

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("RAPOR:", output)
    print("MOTOR_KOMUTU_GONDERILMEDI")

if __name__ == "__main__":
    main()
