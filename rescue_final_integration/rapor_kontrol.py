#!/usr/bin/env python3
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
folder = root / 'runs/rescue_vla_nav2/final_integration'
files = sorted(folder.glob('*/final_report.json'), key=lambda p: p.stat().st_mtime)
if not files:
    raise SystemExit('FINAL_RAPOR_BULUNAMADI')
p = files[-1]
d = json.loads(p.read_text(encoding='utf-8'))
cancel = d.get('cancel_responses', {})
nav_cancel = cancel.get('navigate_to_pose', {})
accepted = nav_cancel.get('return_code') == 0 and nav_cancel.get('goals_canceling', 0) > 0
statuses = d.get('nav2_status_snapshot', {})
canceled_status = 5 in statuses.values()
detected = d.get('victim_candidate') is not None
stop = d.get('odometry_stopped_verified') is True
no_jumps = d.get('odom_large_jumps') == 0
active = d.get('mission_started') is True
travel = float(d.get('odom_distance_approx_m') or 0.0)
print('RAPOR:', p)
print('SONUC:', d.get('result'))
print('KAZAZEDE_ADAYI_GELDI:', detected)
print('KESIF_BASLADI:', active)
print('ODOMETRI_GIDILEN_YOL_METRE:', round(travel, 3))
print('NAV2_IPTAL_ISTEGI_KABUL:', accepted)
print('NAV2_CANCELED_DURUMU_GORULDU:', canceled_status)
print('ODOMETRI_DURUSU_DOGRULANDI:', stop)
print('KONUM_SICRAMASI_YOK:', no_jumps)
print('IPTAL_YANITLARI:', cancel)
if detected and active and travel > 0.20 and stop and no_jumps and (accepted or canceled_status):
    print('SAHRA_TEST_SONUC: ENTEGRASYON_KRITERLERI_GECTI')
else:
    print('SAHRA_TEST_SONUC: EK_INCELEME_GEREKLI')
    if detected and not active:
        print('NOT: Kazazede hareket baslamadan goruldu; bu durumda aktif Nav2 iptali test edilmis sayilmaz')
    if active and travel <= 0.20:
        print('NOT: Otonom hareket olusmadigi icin hareketli arama testi gecmedi')
