import json
import html
from pathlib import Path

ROOT = Path.home() / "rescue_ugv/data/vla_dataset/demo_001"
SOURCE = ROOT / "samples.jsonl"
OUTPUT = ROOT / "review.html"

samples = [
    json.loads(line)
    for line in SOURCE.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

def fmt(value):
    if value is None:
        return "YOK"
    if isinstance(value, (int, float)):
        return f"{value:.3f}"
    return str(value)

cards = []

for s in samples:
    request = s["requested_action"]
    action = s["applied_action"]
    lidar = s["lidar"]
    odom = s["odometry"]

    suspicious = (
        request["linear_x"] is None
        and abs(action["linear_x"]) > 0.0001
    )

    warning = (
        "<p><strong>DIKKAT: Hareket var, guncel istek yok!</strong></p>"
        if suspicious else ""
    )

    cards.append(f"""
    <article>
      <img src="{html.escape(s['image'])}">
      <h3>Ornek {s['sample_id']}</h3>
      <p>Zaman: {fmt(s['time_from_record_start_s'])} sn</p>
      <p>Etiket: {html.escape(s['label_type'])}</p>
      <p>Istenen ileri hiz: {fmt(request['linear_x'])}</p>
      <p>Uygulanan ileri hiz: {fmt(action['linear_x'])}</p>
      <p>Istek yasi: {fmt(request['age_s'])} sn</p>
      <p>On LiDAR: {fmt(lidar['front_min_m'])} m</p>
      <p>Odometri X: {fmt(odom['x'])} m</p>
      {warning}
    </article>
    """)

page = """
<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>Rescue-UGV VLA Demo 001</title>
<style>
body {
  font-family: Arial, sans-serif;
  background: #eee;
  padding: 20px;
}
main {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 18px;
}
article {
  background: white;
  padding: 15px;
  border-radius: 10px;
}
img { width: 100%; }
p { margin: 7px 0; }
@media(max-width: 700px) {
  main { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<h1>Rescue-UGV - VLA Demo 001</h1>
<p>Robot kamerası ve kaydedilen hareket bilgileri</p>
<main>
""" + "\n".join(cards) + """
</main>
</body>
</html>
"""

OUTPUT.write_text(page, encoding="utf-8")

print("=== VLA GORSEL INCELEME ===")
print("Ornek sayisi:", len(samples))
print("HTML:", OUTPUT)

suspicious_count = sum(
    s["requested_action"]["linear_x"] is None
    and abs(s["applied_action"]["linear_x"]) > 0.0001
    for s in samples
)

print("Hareket var ama guncel istek yok:", suspicious_count)
print("Veriler degistirilmedi.")
