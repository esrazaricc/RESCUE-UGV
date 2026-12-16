# Mock JSON entegrasyonu
Girdi: schema_version, mission_id, stamp_ns ve vla, safety, navigation, perception, mission, history bölümleri. Zamanlar nanosaniyedir. Zorunlu alanlar policy/validation.py ve policy/evidence.py içindedir. Sekiz örnek examples/ altında bulunur.

Çıktı: MissionDecision veya MissionHold sözlüğü. HOLD için decision ve decision_id null. motion_authorized daima false, requires_supervisor_approval true. next_state önerilen geçiştir, gerçekleşmiş olay değildir.

REPLAN onayı navigation.plan_ack: confirmed, target_id, failed_route_id, new_route_id, request_stamp_ns, ack_stamp_ns. CHANGE_VIEWPOINT onayı history.viewpoint_ack: confirmed, target_id, request_stamp_ns, stamp_ns. NEXT_VICTIM onayı history.next_target_ack: confirmed, old_target_id, new_target_id, request_stamp_ns, stamp_ns. Onaylar ilgili istekten sonra gelmeli; tüketilmiş onay sonraki girdiden kaldırılmalıdır. Yeni rota veya hedef tek başına onay değildir. Gerçek API eşlemesi henüz yapılmamıştır.
