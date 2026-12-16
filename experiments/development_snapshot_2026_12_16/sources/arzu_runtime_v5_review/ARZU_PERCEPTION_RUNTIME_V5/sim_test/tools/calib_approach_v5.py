#!/usr/bin/env python3
"""V5 yaklasma mesafesi kalibrasyonu (sapma + belirsizlik modeli).

Kalibrasyon kumesi: W1_P, W2_P, D2_P duruslari (18; V4 yaklasma degerlendirmesi reports/V4_APPROACH_SIM.json, V4 kodu;
merkez tahmini V5 ile ayni yontem). Dogrulama kumesi: yeni S71 dunyasi P ve Q duruslari (kalibrasyonda KULLANILMADI;
V5 ile kalibrasyonsuz calistirilan --val-report ciktisindan 'median_uncorrected').
  bias    = ortalama(tahmini merkez yatay mesafe - gercek)
  sigma_a = artiklarin (bias cikarildiktan sonra) standart sapmasi (ddof=1)
  sigma_b = artik^2 = a^2 + (b*d)^2 en kucuk kareler (negatifse 0)
Sonuc tracking_config.json -> approach.calibration alanina yazilir (--write).

  python calib_approach_v5.py --v4-report <V4_APPROACH_SIM.json> --val-report ../../reports/V5_APPROACH_S71_UNCAL.json --write
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CAL = ("W1_P_victims", "W2_P_victims", "D2_P_victims")


def stops(rep, runs=None, key="est_median_m"):
    out = []
    for r in rep["runs"]:
        if runs is None or r["run"] in runs:
            for s in r["stops"]:
                if s.get(key) is not None:
                    out.append((r["run"], s["stop"], s["victim"], s[key], s["gt_center_distance_h_m"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-report", required=True)
    ap.add_argument("--val-report", required=True)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "reports/V5_APPROACH_CALIBRATION.json"))
    a = ap.parse_args()
    cal = stops(json.load(open(a.v4_report)), CAL)
    val = stops(json.load(open(a.val_report)), None, "est_median_uncorrected_m")
    rc = np.array([s[3] - s[4] for s in cal])
    dc = np.array([s[4] for s in cal])
    bias = float(rc.mean())
    res_c = rc - bias
    sig = float(res_c.std(ddof=1))
    A = np.column_stack([np.ones_like(dc), dc ** 2])
    coef, *_ = np.linalg.lstsq(A, res_c ** 2, rcond=None)
    a2, b2 = float(coef[0]), float(coef[1])
    if b2 <= 0 or a2 <= 0:
        sa, sb = sig, 0.0
    else:
        sa, sb = float(np.sqrt(a2)), float(np.sqrt(b2))
    rv = np.array([s[3] - s[4] for s in val])
    dv = np.array([s[4] for s in val])
    rv_c = rv - bias
    sv = np.sqrt(sa ** 2 + (sb * dv) ** 2)
    res = {"calibration_runs": CAL, "validation_runs": sorted({s[0] for s in val}), "n_calibration": len(cal),
           "n_validation": len(val), "center_distance_bias_m": round(bias, 3), "sigma_a_m": round(sa, 3),
           "sigma_b_per_m": round(sb, 4), "residual_std_m": round(sig, 3),
           "calibration_residuals_m": [round(float(x), 3) for x in rc],
           "validation": {
               "error_before_m": {"mean": round(float(rv.mean()), 3), "abs_median": round(float(np.median(abs(rv))), 3),
                                  "abs_max": round(float(abs(rv).max()), 3)},
               "error_after_m": {"mean": round(float(rv_c.mean()), 3),
                                 "abs_median": round(float(np.median(abs(rv_c))), 3),
                                 "abs_max": round(float(abs(rv_c).max()), 3),
                                 "within_1.96_sigma_model_fraction": round(float(np.mean(abs(rv_c) <= 1.96 * sv)), 3)},
               "stops": [{"run": s[0], "stop": s[1], "victim": s[2], "est_uncorrected_m": s[3], "gt_m": s[4],
                          "est_corrected_m": round(s[3] - bias, 3)} for s in val]},
           "history": "Ilk V5 kalibrasyonu yalniz W1_P (6 durus) ile yapilmisti (bias 0.196, sigma 0.088); dogrulama "
                      "W2_P + D2_P'de kapsama 15/18 kaldi. Bu surum 18 durusla kalibre edip yeni S71 dunyasinda dogrular.",
           "note": "V4 'sigma_fused' (merkez modeli tabani 0.25 m dahil) yerine yaklasma kararinda kalibre sigma modeli "
                   "kullanilir; ham degerler ciktida ayrica raporlanir."}
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k not in ("validation",)}, indent=1))
    print(json.dumps(res["validation"]["error_before_m"]), json.dumps(res["validation"]["error_after_m"]))
    if a.write:
        p = ROOT / "tracking_config.json"
        c = json.loads(p.read_text(encoding="utf-8"))
        c["approach"]["calibration"] = {
            "center_distance_bias_m": res["center_distance_bias_m"], "sigma_a_m": res["sigma_a_m"],
            "sigma_b_per_m": res["sigma_b_per_m"],
            "_source": "V5: sim_test/tools/calib_approach_v5.py; kalibrasyon W1_P + W2_P + D2_P duruslari (18), "
                       "dogrulama yeni S71 dunyasi P + Q duruslari (kalibrasyonda kullanilmadi): "
                       "reports/V5_APPROACH_CALIBRATION.json. Medyan merkez mesafesinden bias cikarilir; belirsizlik "
                       "sqrt(sigma_a^2 + (sigma_b*d)^2) ile pencere dagilimi birlesimi. Gercek robotta yeniden "
                       "kalibre edilmelidir."}
        p.write_text(json.dumps(c, indent=2, ensure_ascii=False))
        print("tracking_config.json guncellendi")


if __name__ == "__main__":
    main()
