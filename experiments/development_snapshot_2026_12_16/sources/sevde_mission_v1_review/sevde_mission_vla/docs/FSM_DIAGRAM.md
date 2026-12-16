# Kavramsal karar akışı

```mermaid
flowchart TD
 A[Girdi] --> B{Girdi ve güvenlik uygun mu?}
 B -->|Hayır| S[STOP kilidi]
 B -->|Evet| C{Görev ve geçiş kontrolleri}
 C -->|Onay bekleniyor| H[HOLD]
 C -->|Rota hatası ve güvenli duruş| R[REPLAN]
 C -->|Rapor tamamlandı| N[NEXT_VICTIM]
 C -->|Görüş yetersiz| V[CHANGE_VIEWPOINT]
 C -->|Geçerli VLA| P[EXPLORE VERIFY APPROACH REPORT]
 R --> O[Supervisor değerlendirmesi]
 N --> O
 V --> O
 P --> O
```
Diyagram özet niteliğindedir; gerçek kurallar policy/fsm.py içindedir.
