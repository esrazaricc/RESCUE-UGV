#!/usr/bin/env python3
"""V6.1: kara YOLO (v4_kara_320) guven esigi egrisi, DOGRULAMA kumesinde (dataset_v4_egitim/val; V4 esigi de burada
secildi). Test kumelerinde esik secimi YAPILMAZ.

Hat: V4 kart hatti (evaluate.Runner + edge_pipeline.boxes, letterbox, NMS IoU = calisma zamani config 0.30),
eslesme IoU >= 0.5. Her esikte TP/FP/FN, precision, recall, F1, F2 (kacirma riskini daha agir tartar) ve
goruntu bazli bootstrap (B=2000) %95 araliklari. Kutu sayisi bootstrap'ta goruntuyle birlikte cekilir.

  python yolo_threshold_curve_v61.py --out-json ../../perception_runtime_v6_1/reports/V61_YOLO_THRESHOLD.json \
      --out-csv ../../perception_runtime_v6_1/reports/V61_YOLO_THRESHOLD.csv
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import Runner, match  # noqa: E402
from edge_pipeline import boxes  # noqa: E402
from paths import ROOT  # noqa: E402
from v4_data import load_ground  # noqa: E402

NMS = 0.30
GRID = [round(c, 2) for c in np.arange(0.05, 0.951, 0.025)]
B = 2000


def prf(tp, fp, fn, beta=1.0):
    p = tp / (tp + fp) if tp + fp else float("nan")       # pozitif tahmin yoksa tanimsiz
    r = tp / (tp + fn) if tp + fn else float("nan")
    b2 = beta * beta
    f = (1 + b2) * p * r / (b2 * p + r) if np.isfinite(p) and np.isfinite(r) and (b2 * p + r) > 0 else float("nan")
    return p, r, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-csv", required=True)
    a = ap.parse_args()
    items = load_ground(ROOT / "dataset_v4_egitim", "val")
    run = Runner(ROOT / "models/v4_kara_320.onnx", 320)
    raws = [run.raw(it["path"]) for it in items]
    n_img, n_pos = len(items), sum(bool(it["gt"]) for it in items)
    per = np.zeros((len(GRID), n_img, 3), int)            # esik x goruntu x (tp, fp, fn)
    neg_fp_img = np.zeros((len(GRID), n_img), bool)
    for gi, c in enumerate(GRID):
        for ii, ((r, mt, *_), it) in enumerate(zip(raws, items)):
            dets = boxes(r, mt, c, NMS)
            flags, fn, _ = match(dets, it["gt"])
            tp = sum(x[1] for x in flags)
            per[gi, ii] = (tp, len(flags) - tp, fn)
            neg_fp_img[gi, ii] = (not it["gt"]) and bool(dets)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n_img, size=(B, n_img))
    rows = []
    for gi, c in enumerate(GRID):
        tp, fp, fn = per[gi].sum(0)
        p, r, f1 = prf(tp, fp, fn)
        _, _, f2 = prf(tp, fp, fn, 2.0)
        s = per[gi][idx].sum(1)                            # B x 3
        bp = s[:, 0] / np.maximum(s[:, 0] + s[:, 1], 1)
        br = s[:, 0] / np.maximum(s[:, 0] + s[:, 2], 1)
        bf = np.where(bp + br > 0, 2 * bp * br / np.maximum(bp + br, 1e-12), 0)
        q = lambda x: (round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4))
        rows.append({"conf": c, "nms_iou": NMS, "tp": int(tp), "fp": int(fp), "fn": int(fn),
                     "precision": round(p, 4), "precision_ci95": q(bp), "recall": round(r, 4), "recall_ci95": q(br),
                     "f1": round(f1, 4), "f1_ci95": q(bf), "f2": round(f2, 4),
                     "negative_images_with_fp": int(neg_fp_img[gi].sum()), "_bf": bf, "_br": br})
    best_f1 = max(rows, key=lambda x: (x["f1"], x["conf"]))
    best_f2 = max(rows, key=lambda x: (x["f2"], x["conf"]))
    cur = next(x for x in rows if abs(x["conf"] - 0.50) < 1e-9)
    # istatistiksel karsilastirma: eslestirilmis bootstrap (ayni goruntu ornekleri) farki
    def paired(x, y, k):
        d = x[k] - y[k]
        return {"mean": round(float(d.mean()), 4), "ci95": (round(float(np.percentile(d, 2.5)), 4),
                                                          round(float(np.percentile(d, 97.5)), 4))}
    # en iyi F1 ile farki GOSTERILEMEYEN (fark CI'si 0'i iceren) esikler. Esdegerlik marji tanimlanmadigi icin
    # bu esdegerlik iddiasi DEGILDIR.
    equiv = [x["conf"] for x in rows if np.percentile(best_f1["_bf"] - x["_bf"], 2.5) <= 0]
    res = {"model": "v4_kara_320.onnx (yeniden egitilmedi)", "dataset": "arzu_v4/dataset_v4_egitim/val",
           "images": n_img, "positive_images": n_pos, "gt_boxes": int(per[0, :, 0].sum() + per[0, :, 2].sum()),
           "match_iou": 0.5, "nms_iou": NMS, "bootstrap": B,
           "best_f1": {k: v for k, v in best_f1.items() if not k.startswith("_")},
           "best_f2_recall_weighted": {k: v for k, v in best_f2.items() if not k.startswith("_")},
           "current_runtime_0.50": {k: v for k, v in cur.items() if not k.startswith("_")},
           "f1_difference_vs_best_not_shown_conf": equiv,
           "current_vs_best_f1": {"f1": paired(cur, best_f1, "_bf"), "recall": paired(cur, best_f1, "_br")},
           "selection_rule": ("En yuksek F1 esigi raporlanir. Eslestirilmis goruntu bootstrap farkinin %95 CI'si 0'i "
                              "iceren esikler icin 'fark gosterilemedi' denir; esdegerlik marji tanimlanmadigindan "
                              "esdegerlik iddia edilmez. Ekip karari: 0.50 korunur (Esra, 14.12: 0.38 272 karede 4 ek "
                              "aday, dogrulama degismedi). Konum belirsizligi bu esikten ayri metriktir."),
           "curve": [{k: v for k, v in x.items() if not k.startswith("_")} for x in rows]}
    eq_rows = [x for x in rows if x["conf"] in equiv]
    res["highest_f2_among_not_shown_conf"] = max(eq_rows, key=lambda x: (x["f2"], x["recall"], x["conf"]))["conf"]
    res["selected_conf"] = 0.50
    Path(a.out_json).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    keys = ["conf", "nms_iou", "tp", "fp", "fn", "precision", "precision_ci95", "recall", "recall_ci95", "f1",
            "f1_ci95", "f2", "negative_images_with_fp"]
    with open(a.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys[:6] + ["precision_ci95_lo", "precision_ci95_hi", "recall", "recall_ci95_lo", "recall_ci95_hi",
                               "f1", "f1_ci95_lo", "f1_ci95_hi", "f2", "negative_images_with_fp"])
        for x in rows:
            w.writerow([x["conf"], x["nms_iou"], x["tp"], x["fp"], x["fn"], x["precision"], *x["precision_ci95"],
                        x["recall"], *x["recall_ci95"], x["f1"], *x["f1_ci95"], x["f2"], x["negative_images_with_fp"]])
    print(json.dumps({k: v for k, v in res.items() if k != "curve"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
