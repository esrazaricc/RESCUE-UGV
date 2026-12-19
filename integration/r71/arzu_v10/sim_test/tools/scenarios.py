"""V3 + V4 simulasyon test senaryolari (iki enkaz dunyasi x uc baslangic konumu; her rota kazazedeli ve kazazedesiz).

Her baslangic icin ayni rota iki kez kaydedilir:
  <W>_<S>_victims   : kazazedeler + sicak cansiz nesneler + insana benzeyen nesneler + ortucu enkaz
  <W>_<S>_novictim  : AYNI rota ve ayni nesneler, kazazedeler (dunyadaki kazazede dahil) park noktasinda
Test edilen durumlar (Esra V3): uzak (yalnizca termal), kismen gorunur / enkaz ortulmesi, goruntu kenari,
gorus alanindan cikip tekrar girme, farkli gorus acilari, sicak ama kazazede olmayan nesneler.
Nesneler ve rotalar onceden secildi; sonuca gore degistirilmedi.
Kazazede: kind (scene.HUMANS), x, y, yaw (model orijini; govde geometrisi scene.body_frame), pose.
Ortucu: ("block", idx, t) -> govde ekseninde t konumunu (0 ayak..1 bas) ortulen gomme blogu; ("plate", idx, t, h, tilt).
"""
import math

D2R = math.pi / 180

SCENARIOS = {
    "W1": {
        "world_file": "worlds/W1_rescue_disaster_world_v6_derived.sdf",
        "world": "rescue_disaster_world_v5",
        "world_victims": [{"id": "W1_world_victim_dummy_01", "model": "victim_dummy_01", "center": [6.0, 3.8, 0.185],
                           "axis": [1.0, 0.0], "length_m": 1.77, "pose": [6.0, 3.8, 0.0, 0.0, 0.0, 0.0]}],
        "starts": {
            "A": {
                "start": (-13.0, -12.0, 0.0),
                "purpose": "uzaktan yaklasma (once yalnizca termal), gomme blogu ile kismi ortulme, tozlu kiyafet, "
                           "yay uzerinde gorus acisi degisimi, donup geri bakma (cikip tekrar girme)",
                "victims": [
                    {"id": "W1A_v1", "kind": "marcus", "x": 0.5, "y": -9.9, "yaw": 0.0, "pose": "sirtustu",
                     "occluders": [("block", 0, 0.30)]},
                    {"id": "W1A_v2", "kind": "carlos_toz", "x": -4.5, "y": -9.0, "yaw": 20 * D2R, "pose": "sirtustu"},
                ],
                "decoys": [(0, -3.0, -14.2, 0.0), (1, 4.0, -12.5, 30 * D2R)],
                "likes": [("kukla_ten_sicak", 3.5, -9.5, 100 * D2R), ("rulo_hali", -9.0, -9.8, 80 * D2R)],
                "cmds": [("wait", 2.0), ("goto", -4.0, -12.0), ("face", 1.4, -9.4), ("goto", -1.6, -10.4),
                         ("arc", 2.6, 70), ("wait", 1.0), ("turn", -160), ("wait", 2.0), ("turn", 160),
                         ("wait", 2.0)],
            },
            "B": {
                "start": (-13.5, 11.0, 0.0),
                "purpose": "uzak kazazede (~21 m, yalnizca termal beklenir), gecerken goruntu kenarinda kalan "
                           "oturan kazazede, yerinde donus ile gorus alanindan cikip tekrar girme",
                "victims": [
                    {"id": "W1B_far", "kind": "marcus_kirmizi", "x": 8.0, "y": 12.0, "yaw": 0.0, "pose": "sirtustu"},
                    {"id": "W1B_v1", "kind": "sitting", "x": -10.2, "y": 0.2, "yaw": 180 * D2R, "pose": "oturan"},
                ],
                "decoys": [(2, -11.0, -5.5, 0.0)],
                "likes": [("kukla_gri", -10.0, 7.6, 90 * D2R), ("enkaz_insan_A", -9.5, -2.5, 60 * D2R)],
                "cmds": [("wait", 3.0), ("goto", -9.5, 11.0), ("wait", 1.0), ("goto", -13.6, 7.0),
                         ("goto", -13.6, -3.5), ("turn", 200), ("wait", 1.0), ("goto", -12.4, -1.2),
                         ("wait", 2.0)],
            },
            "C": {
                "start": (13.0, -13.0, 90 * D2R),
                "purpose": "egik levha arkasinda kismen gorunen kazazede, sicak cansiz nesneler (318-326 K), "
                           "ikinci kazazedeye yaklasma, uzun aradan sonra ilk kazazedeye geri bakma (yeniden ID)",
                "victims": [
                    {"id": "W1C_v1", "kind": "marcus_toz", "x": 10.9, "y": -1.5, "yaw": 0.0, "pose": "yan_sol",
                     "occluders": [("plate", 0, 0.55, 0.35, 25 * D2R)]},
                    {"id": "W1C_v2", "kind": "carlos", "x": 7.5, "y": 10.0, "yaw": 90 * D2R, "pose": "yuzustu"},
                ],
                "decoys": [(1, 11.5, -7.0, 0.0), (2, 14.3, 0.5, 0.0)],
                "likes": [("enkaz_insan_A_sicak", 11.6, 3.0, 110 * D2R), ("rulo_hali_sicak", 14.2, 12.0, 90 * D2R)],
                "cmds": [("wait", 2.0), ("goto", 13.3, -5.0), ("goto", 13.3, 7.0), ("face", 8.4, 10.0),
                         ("goto", 10.8, 9.2), ("wait", 1.0), ("arc", -2.5, -60), ("face", 11.0, -1.0),
                         ("wait", 3.0)],
            },
        },
    },
    "W2": {
        "world_file": "worlds/W2_B2_city_ruins.sdf",
        "world": "rescue_disaster_30x30_v4",
        "world_victims": [],
        "starts": {
            "A": {
                "start": (-13.5, -14.0, 0.0),
                "purpose": "uzaktaki oturan kazazede (~23 m, once yalnizca termal), merkez enkaz kenarinda kismen "
                           "gizli kazazedeye dar koridordan yaklasma, donup geri bakma",
                "victims": [
                    {"id": "W2A_v1", "kind": "marcus_kirmizi", "x": -3.0, "y": -7.4, "yaw": 90 * D2R, "pose": "yan_sag"},
                    {"id": "W2A_far", "kind": "sitting_toz", "x": 10.0, "y": -13.3, "yaw": 180 * D2R, "pose": "oturan"},
                ],
                "decoys": [(0, -8.0, -12.6, 0.0)],
                "likes": [("kukla_koyu", 1.0, -12.4, 90 * D2R), ("rulo_hali_mavi", -5.8, -12.6, 90 * D2R)],
                "cmds": [("wait", 2.0), ("goto", -3.2, -14.0), ("face", -3.2, -7.0), ("goto", -3.2, -10.0),
                         ("wait", 1.0), ("turn", 90), ("wait", 1.0), ("turn", -90), ("wait", 1.0),
                         ("goto", -3.2, -13.4), ("face", 10.0, -13.3), ("goto", 3.0, -13.6), ("wait", 2.0)],
            },
            "B": {
                "start": (14.0, -13.5, 90 * D2R),
                "purpose": "capraz kiris arkasinda kismen gorunen oturan kazazede, gecerken goruntu kenarinda kalan "
                           "kazazede, donup geri bakma (cikip tekrar girme), iki farkli gorus noktasi",
                "victims": [
                    {"id": "W2B_v1", "kind": "carlos", "x": 12.4, "y": -3.0, "yaw": 0.0, "pose": "sirtustu"},
                    {"id": "W2B_v2", "kind": "sitting_kirmizi", "x": 7.2, "y": -0.6, "yaw": 0.0, "pose": "oturan"},
                ],
                "decoys": [(1, 12.6, -10.5, 0.0)],
                "likes": [("kukla_ten_sicak", 7.0, -3.6, 0.0)],
                "cmds": [("wait", 2.0), ("goto", 14.0, -1.0), ("face", 7.2, -0.6), ("wait", 2.0),
                         ("goto", 14.0, 2.4), ("face", 7.2, -0.6), ("wait", 2.0), ("turn", 180), ("wait", 1.0),
                         ("turn", -180), ("wait", 1.0), ("goto", 14.0, -6.0), ("face", 12.4, -2.0), ("wait", 2.0)],
            },
            "C": {
                "start": (7.5, -4.2, 90 * D2R),
                "purpose": "buyuk enkaz kumesinin kenarinda tozlu kazazede, sicak cansiz nesneler (318-326 K) ve "
                           "insan bicimli enkaz, ikinci kazazedeye donus, ilk kazazedeye geri bakma (yeniden ID)",
                "victims": [
                    {"id": "W2C_v1", "kind": "marcus_toz", "x": 4.8, "y": 2.4, "yaw": 90 * D2R, "pose": "yuzustu"},
                    {"id": "W2C_v2", "kind": "carlos_toz", "x": 11.2, "y": 2.4, "yaw": -90 * D2R, "pose": "sirtustu"},
                ],
                "decoys": [(2, 9.0, -3.2, 0.0)],
                "likes": [("enkaz_insan_B", 6.0, -2.4, 90 * D2R), ("kukla_ten_sicak", 10.5, 5.0, 0.0)],
                "cmds": [("wait", 2.0), ("goto", 7.5, -0.4), ("face", 4.0, 2.6), ("wait", 2.0), ("turn", -100),
                         ("wait", 1.0), ("goto", 9.0, 0.6), ("wait", 1.0), ("face", 4.0, 2.6), ("wait", 2.0),
                         ("goto", 7.4, -2.5), ("face", 4.0, 2.6), ("wait", 2.0)],
            },
        },
    },
}

# ---------------------------------------------------------------------------------------------------------------- V4
# Esra 13.12.2026: insan sicakligina yakin sicak nesneler (scene.HUMAN_TEMP_OBJECTS, hepsi 300-318 K bandinda), kismen
# ortulmus / yatay kazazede, birbirine yakin iki kazazede, dusuk aydinlatma (ayni rota, *_lowlight dunya dosyasi),
# 1,8-2 m yaklasma (P rotalari: her kazazede icin merkeze 2.3 / 1.9 / 1.6 m duruslar, her durusta 3 s, kare 0.2 s).
# Nesne ve rota yerlesimi onceden secildi; algoritma esikleri bu dunyalara gore AYARLANMADI.
HOT8 = ["boru_sicak", "motor_sicak", "radyator_sicak", "su_kabi_sicak", "kukla_ten_308", "hayvan_kopek", "beton_gunes",
        "tas_gunes"]
M90 = -90 * D2R


def _stops(c, u, dists=(2.3, 1.9, 1.6)):
    """Kazazede merkezi c, robottan kazazedeye birim yon u: merkeze d uzaklikta dur, kazazedeye don, 3 s bekle."""
    out = []
    for d in dists:
        out += [("goto", round(c[0] - d * u[0], 3), round(c[1] - d * u[1], 3)), ("face", c[0], c[1]), ("wait", 3.0)]
    return out


# gercek merkezler (scene_geom.victim_gt / Sevde dunya2_uret.py V_OFF), yaklasma noktalarinin hesabi icin
_C = {"W1P_v1": (-8.887, -5.997), "W1P_v2": (-4.0, -2.26), "W2P_v1": (0.146, -11.396), "W2P_v2": (9.497, -12.713),
      "D2_victim_01": (-13.325, 8.094), "D2P_v2": None}

SCENARIOS["W1"]["starts"]["H"] = {
    "start": (-13.0, 10.5, 0.0),
    "purpose": "V4: 8 insan sicakliginda cansiz sicak nesne, yan yana iki yatan kazazede (1.2 m), blokla kismen ortulu "
               "yatan kazazede; rota sonunda 180 derece donus ve geri donus (yeniden gozlem, ayni ID)",
    "victims": [
        {"id": "W1H_pair_a", "kind": "marcus", "x": -4.5, "y": 12.0, "yaw": 0.0, "pose": "sirtustu"},
        {"id": "W1H_pair_b", "kind": "carlos", "x": -3.3, "y": 12.0, "yaw": 0.0, "pose": "yuzustu"},
        {"id": "W1H_occ", "kind": "marcus_toz", "x": 5.0, "y": 12.0, "yaw": M90, "pose": "sirtustu",
         "occluders": [("block", 0, 0.30)]},
    ],
    "decoys": [],
    "likes": [("boru_sicak", -9.5, 12.0, M90), ("motor_sicak", -7.0, 8.4, M90), ("radyator_sicak", -1.5, 8.7, M90),
              ("su_kabi_sicak", 0.5, 12.2, 0.0), ("kukla_ten_308", 2.5, 8.3, M90), ("hayvan_kopek", 7.0, 8.6, M90),
              ("beton_gunes", 9.0, 11.9, M90), ("tas_gunes", 10.5, 8.0, 0.0)],
    "cmds": [("wait", 2.0), ("goto", 11.5, 10.5), ("wait", 1.0), ("turn", 180), ("wait", 1.0), ("goto", -6.0, 10.5),
             ("wait", 2.0)],
}
SCENARIOS["W1"]["starts"]["P"] = {
    "start": (-8.887, -11.0, 90 * D2R),
    "purpose": "V4 yaklasma: yatan kazazedeye yandan, oturan kazazedeye onden; merkeze 2.3 / 1.9 / 1.6 m duruslar",
    "victims": [
        {"id": "W1P_v1", "kind": "marcus", "x": -8.0, "y": -6.0, "yaw": 90 * D2R, "pose": "sirtustu"},
        {"id": "W1P_v2", "kind": "sitting", "x": -4.0, "y": -2.0, "yaw": 0.0, "pose": "oturan"},
    ],
    "decoys": [], "likes": [],
    "cmds": [("wait", 2.0)] + _stops(_C["W1P_v1"], (0.0, 1.0))
            + [("goto", -6.5, -7.6), ("goto", -6.3, -3.5)] + _stops(_C["W1P_v2"], (1.0, 0.0)),
}
SCENARIOS["W2"]["starts"]["H"] = {
    "start": (-4.5, -13.15, 0.0),
    "purpose": "V4: 8 insan sicakliginda cansiz sicak nesne, yan yana iki yatan kazazede (1.2 m), levhayla kismen "
               "ortulu yatan kazazede; donus ve geri donus",
    "victims": [
        {"id": "W2H_pair_a", "kind": "marcus", "x": -3.5, "y": -12.1, "yaw": M90, "pose": "sirtustu"},
        {"id": "W2H_pair_b", "kind": "carlos", "x": -3.5, "y": -10.9, "yaw": M90, "pose": "yuzustu"},
        {"id": "W2H_occ", "kind": "marcus_toz", "x": 6.0, "y": -14.4, "yaw": M90, "pose": "sirtustu",
         "occluders": [("plate", 0, 0.55, 0.35, 25 * D2R)]},
    ],
    "decoys": [],
    "likes": [("boru_sicak", 0.5, -12.0, M90), ("motor_sicak", -1.0, -14.6, M90), ("radyator_sicak", 2.5, -14.5, M90),
              ("su_kabi_sicak", 2.5, -12.0, 0.0), ("kukla_ten_308", 4.0, -14.5, M90), ("hayvan_kopek", 5.0, -12.1, M90),
              ("beton_gunes", 8.5, -14.55, M90), ("tas_gunes", 11.5, -12.3, 0.0)],
    "cmds": [("wait", 2.0), ("goto", 13.3, -13.15), ("wait", 1.0), ("turn", 180), ("wait", 1.0), ("goto", 0.0, -13.15),
             ("wait", 2.0)],
}
SCENARIOS["W2"]["starts"]["P"] = {
    "start": (-3.0, -13.696, 0.0),
    "purpose": "V4 yaklasma: iki yatan kazazedeye yandan; merkeze 2.3 / 1.9 / 1.6 m duruslar",
    "victims": [
        {"id": "W2P_v1", "kind": "carlos", "x": 1.0, "y": -11.4, "yaw": 90 * D2R, "pose": "sirtustu"},
        {"id": "W2P_v2", "kind": "marcus_toz", "x": 9.5, "y": -13.6, "yaw": 0.0, "pose": "yuzustu"},
    ],
    "decoys": [], "likes": [],
    "cmds": [("wait", 2.0)] + _stops(_C["W2P_v1"], (0.0, 1.0)) + [("goto", 4.0, -12.713)]
            + _stops(_C["W2P_v2"], (1.0, 0.0)),
}
# D2: Sevde dunya2_v5 (bagimsiz test dunyasi). Dunyadaki kazazedeler (308 K) korunur; GT merkezleri dunya2_uret.py'deki
# kazazede ayak izi ofsetinden (V_OFF = 0.0030, 0.8936; 0.80 x 1.82 m) hesaplandi.
_D2W = [("victim_01", -12.833922, 8.840686, 2.563127, (-13.325, 8.094), (-0.547, -0.837)),
        ("victim_02", 5.880715, -8.848790, 2.321072, (5.225, -9.456), (-0.732, -0.682)),
        ("victim_03", 12.040273, 3.318289, -2.265248, (12.725, 2.744), (0.768, -0.640))]
SCENARIOS["D2"] = {
    "world_file": "worlds/D2_sevde_dunya2_v5_derived.sdf",
    "world": "rescue_disaster_30x30_v4_dunya2",
    "world_victims": [{"id": f"D2_{n}", "model": n, "center": [c[0], c[1], 0.2], "axis": list(ax), "length_m": 1.82,
                       "pose": [x, y, 0.1, 1.5708, 0.0, yaw]} for n, x, y, yaw, c, ax in _D2W],
    "starts": {
        "H": {
            "start": (6.0, 13.0, 180 * D2R),
            "purpose": "V4 bagimsiz dunya: 8 insan sicakliginda sicak nesne, yan yana iki kazazede, blokla ortulu "
                       "kazazede, sonda Sevde'nin victim_01 kazazedesine donus; donup geri gelme",
            "victims": [
                {"id": "D2H_pair_a", "kind": "marcus", "x": -3.0, "y": 11.5, "yaw": M90, "pose": "sirtustu"},
                {"id": "D2H_pair_b", "kind": "carlos", "x": -3.0, "y": 10.3, "yaw": M90, "pose": "yuzustu"},
                {"id": "D2H_occ", "kind": "marcus_toz", "x": 0.5, "y": 14.2, "yaw": M90, "pose": "sirtustu",
                 "occluders": [("block", 0, 0.30)]},
            ],
            "decoys": [],
            "likes": [("boru_sicak", 3.5, 14.3, M90), ("su_kabi_sicak", -1.5, 14.3, 0.0), ("beton_gunes", -6.5, 14.4, M90),
                      ("hayvan_kopek", -9.0, 14.3, M90), ("tas_gunes", 7.0, 11.8, 0.0), ("motor_sicak", -0.5, 11.6, M90),
                      ("radyator_sicak", -5.5, 11.7, M90), ("kukla_ten_308", -8.0, 11.4, M90)],
            "cmds": [("wait", 2.0), ("goto", -11.5, 13.0), ("goto", -11.5, 10.0), ("face", -13.325, 8.094), ("wait", 2.0),
                     ("turn", 180), ("wait", 1.0), ("goto", -11.5, 12.5), ("face", 6.0, 12.5), ("wait", 2.0)],
        },
        "P": {
            "start": (-11.5, 3.8, 90 * D2R),
            "purpose": "V4 bagimsiz dunya yaklasma: Sevde'nin victim_01 kazazedesine yandan ve eklenen oturan kazazedeye "
                       "onden; merkeze 2.3 / 1.9 / 1.6 m duruslar",
            "victims": [
                {"id": "D2P_v2", "kind": "sitting_kirmizi", "x": -12.5, "y": 12.8, "yaw": 0.0, "pose": "oturan"},
            ],
            "decoys": [], "likes": [],
            "cmds": [("wait", 2.0)] + _stops((-13.325, 8.094), (-0.837, 0.547))
                    + _stops((-12.5, 12.54), (-1.0, 0.0)),
        },
    },
}

# ---------------------------------------------------------------- V5: S71 (Sahra'nin aktif ortak dunyasi, V71)
# Kaynak: SAHRA_RESCUE_WORLD_V71_171013.zip worlds/rescue_thermal_world_optimized_v1.sdf. Dunyadaki kazazedeler (308 K)
# korunur; GT merkezleri D2 ile ayni mesh ofsetinden (V_OFF = 0.0030, 0.8936; yaw 0 -> govde ekseni +y) hesaplandi.
_S71W = [("victim_01", 9.5267, -11.573903), ("victim_02", -11.782912, -10.2277), ("victim_03", -8.57393, 9.787799)]
SCENARIOS["S71"] = {
    "world_file": "worlds/S71_sahra_v71_derived.sdf",
    "world": "rescue_disaster_30x30_v4",
    "world_victims": [{"id": f"S71_{n}", "model": n, "center": [x + 0.003, y + 0.8936, 0.2], "axis": [0.0, 1.0],
                       "length_m": 1.82, "pose": [x, y, 0.1, 1.5708, 0.0, 0.0]} for n, x, y in _S71W],
    "starts": {
        "H": {
            "start": (3.2, 11.8, 0.0),
            "purpose": "V5 yeni sahne: 8 insan sicakliginda sicak nesne, yan yana iki kazazede (1.2 m), blokla ortulu "
                       "kazazede; kuzey seridi dogu, dogu seridi guney, 180 derece donus ve geri donus",
            "victims": [
                {"id": "S71H_pair_a", "kind": "marcus", "x": 8.4, "y": 12.9, "yaw": 0.0, "pose": "sirtustu"},
                {"id": "S71H_pair_b", "kind": "carlos", "x": 9.6, "y": 12.9, "yaw": 0.0, "pose": "yuzustu"},
                {"id": "S71H_occ", "kind": "marcus_toz", "x": 5.0, "y": 9.9, "yaw": M90, "pose": "sirtustu",
                 "occluders": [("block", 0, 0.30)]},
            ],
            "decoys": [],
            "likes": [("boru_sicak", 4.2, 13.9, M90), ("su_kabi_sicak", 6.4, 13.9, 0.0), ("radyator_sicak", 12.0, 13.9, M90),
                      ("motor_sicak", 8.4, 10.0, M90), ("hayvan_kopek", 10.8, 10.0, M90),
                      ("kukla_ten_308", 11.5, 2.5, 0.0), ("beton_gunes", 11.3, -2.5, 0.0), ("tas_gunes", 11.6, 6.0, 0.0)],
            "cmds": [("wait", 2.0), ("goto", 13.2, 11.8), ("goto", 13.2, -6.5), ("wait", 1.0), ("turn", 180),
                     ("wait", 1.0), ("goto", 13.2, 9.0), ("wait", 2.0)],
        },
        "P": {
            "start": (-12.5, 13.2, 0.0),
            "purpose": "V5 yeni sahne yaklasma: dunyadaki victim_03'e bas tarafindan (eksen boyunca); merkeze "
                       "2.3 / 1.9 / 1.6 m duruslar",
            "victims": [], "decoys": [], "likes": [],
            "cmds": [("wait", 2.0)] + _stops((-8.571, 10.681), (0.0, -1.0)),
        },
        "Q": {
            "start": (3.5, 11.6, 0.0),
            "purpose": "V5 yeni sahne yaklasma: eklenen oturan kazazedeye onden ve yatan kazazedeye yandan",
            "victims": [
                {"id": "S71Q_sit", "kind": "sitting_kirmizi", "x": 7.0, "y": 14.0, "yaw": -90 * D2R, "pose": "oturan"},
                {"id": "S71Q_lie", "kind": "carlos_toz", "x": 13.5, "y": 0.0, "yaw": 0.0, "pose": "sirtustu"},
            ],
            "decoys": [], "likes": [],
            "cmds": [("wait", 2.0)] + _stops((6.74, 14.0), (0.0, 1.0)) + [("goto", 13.2, 11.8), ("goto", 13.2, 4.0),
                     ("goto", 12.0, 3.2), ("goto", 11.0, 1.6)] + _stops((13.504, 0.854), (1.0, 0.0)),
        },
        "E": {
            "start": (-12.77, -1.19, 90 * D2R),
            "purpose": "V5 episode_069 tekrari: Sevde/Sahra kaydindaki gibi robot dogma noktasinda (dunya yaw 90 derece) "
                       "yerinde saat yonunde ~85 derece doner (Nav2 sinirlari); goruntu kenarina kayan uzak sicak serit",
            "victims": [], "decoys": [], "likes": [],
            "cmds": [("wait", 2.0), ("turn", -85), ("wait", 2.0)],
        },
    },
}

# ---------------------------------------------------------------- V6: bagimsiz test sahneleri (S71 dunyasi, lidar ile)
# Kalibrasyonda KULLANILMAZ. Kazazede turleri/pozlari ve yaklasma yonleri V5 sahnelerinden farkli.
def _stops4(c, u, dists=(2.3, 1.95, 1.85, 1.6), wait=4.0):
    """V6 varis testi: merkeze d uzaklikta dur, kazazedeye don, wait s bekle (pencere 12 kare + 2 s icin)."""
    out = []
    for d in dists:
        out += [("goto", round(c[0] - d * u[0], 3), round(c[1] - d * u[1], 3)), ("face", c[0], c[1]), ("wait", wait)]
    return out


SCENARIOS["S71"]["starts"]["A"] = {
    "start": (-9.0, -12.397, 0.0),
    "purpose": "V6 varis testi (bagimsiz): yuzustu yatan kazazedeye bas tarafindan (govde ekseni boyunca); merkeze "
               "2.3 / 1.95 / 1.85 / 1.72 m duruslar (4 s); sonra geri cekilip durmadan banda girip 1.76 m'de durma",
    "victims": [
        {"id": "S71A_end", "kind": "marcus_kirmizi", "x": -3.0, "y": -12.4, "yaw": M90, "pose": "yuzustu"},
    ],
    "decoys": [], "likes": [],
    "cmds": [("wait", 2.0)] + _stops4((-2.113, -12.397), (1.0, 0.0), (2.3, 1.95, 1.85, 1.72))
            + [("goto", -6.8, -12.397), ("face", -2.113, -12.397), ("wait", 1.0), ("goto", -3.873, -12.397),
               ("wait", 4.0)],
}
SCENARIOS["S71"]["starts"]["B"] = {
    "start": (13.56, 1.0, -90 * D2R),
    "purpose": "V6 varis testi (bagimsiz): oturan kazazedeye onden, yan yatan kazazedeye yandan; merkeze "
               "2.3 / 1.95 / 1.85 / 1.6 m duruslar (4 s); sonra geri cekilip durmadan banda girip 1.74 m'de durma",
    "victims": [
        {"id": "S71A_side", "kind": "carlos", "x": 6.5, "y": -6.9, "yaw": 0.0, "pose": "yan_sol"},
        {"id": "S71A_sit", "kind": "sitting_toz", "x": 13.3, "y": -7.9, "yaw": 90 * D2R, "pose": "oturan"},
    ],
    "decoys": [], "likes": [],
    "cmds": [("wait", 2.0)] + _stops4((13.56, -7.9), (0.0, -1.0))
            + [("goto", 12.0, -6.4), ("goto", 9.6, -6.1)] + _stops4((6.678, -6.046), (-1.0, 0.0))
            + [("goto", 10.6, -6.046), ("face", 6.678, -6.046), ("wait", 1.0), ("goto", 8.418, -6.046),
               ("wait", 4.0)],
}
SCENARIOS["S71"]["starts"]["O"] = {
    "start": (3.4, 11.8, 0.0),
    "purpose": "V6 ID kararliligi: yan yana iki kazazede (1.0 m), levhayla ortulu kazazede; gecip 180 derece donup "
               "gorus disina cikma ve geri gelip yeniden gorme (ayni ID beklenir)",
    "victims": [
        {"id": "S71O_pair_a", "kind": "carlos_toz", "x": 7.6, "y": 12.9, "yaw": 0.0, "pose": "sirtustu"},
        {"id": "S71O_pair_b", "kind": "marcus", "x": 8.6, "y": 12.9, "yaw": 0.0, "pose": "sirtustu"},
        {"id": "S71O_occ", "kind": "marcus_kirmizi", "x": 11.0, "y": 9.9, "yaw": M90, "pose": "sirtustu",
         "occluders": [("plate", 0, 0.55, 0.35, 25 * D2R)]},
    ],
    "decoys": [], "likes": [],
    "cmds": [("wait", 2.0), ("goto", 12.6, 11.8), ("wait", 1.0), ("turn", 180), ("goto", 5.0, 11.8), ("turn", 180),
             ("wait", 1.0), ("goto", 9.5, 11.8), ("face", 8.1, 13.8), ("wait", 3.0)],
}
SCENARIOS["S71"]["starts"]["F"] = {
    "start": (13.2, 9.5, -90 * D2R),
    "purpose": "V6 yanlis pozitif ve kucuk kazazede: iki kopek, iki sicak su kabi, kivrilmis (yan yatan) ve oturan "
               "gercek kazazede, kismen ortulu kucuk kazazede; dogu seridi boyunca guneye ve geri",
    "victims": [
        {"id": "S71F_curled", "kind": "marcus_toz", "x": 11.4, "y": 3.0, "yaw": 0.0, "pose": "yan_sag"},
        {"id": "S71F_sit", "kind": "sitting_kirmizi", "x": 11.5, "y": -2.6, "yaw": 0.0, "pose": "oturan"},
    ],
    "decoys": [],
    "likes": [("hayvan_kopek", 11.6, 6.4, 0.0), ("su_kabi_sicak", 11.9, 0.6, 0.0),
              ("hayvan_kopek", 11.3, -5.2, 0.0), ("su_kabi_sicak", 14.4, 1.8, 0.0)],
    "cmds": [("wait", 2.0), ("goto", 13.2, -6.5), ("wait", 1.0), ("turn", 180), ("goto", 13.2, 9.5), ("wait", 2.0)],
}
SCENARIOS["S71"]["starts"]["C"] = {
    "start": (13.56, 1.0, -90 * D2R),
    "purpose": "V6 varis testi (bagimsiz, B ile ayni kazazedeler): bant ortasi 1.90 m ve bant disi 2.3 / 1.72 m duruslar",
    "victims": SCENARIOS["S71"]["starts"]["B"]["victims"],
    "decoys": [], "likes": [],
    "cmds": [("wait", 2.0)] + _stops4((13.56, -7.9), (0.0, -1.0), (2.3, 1.9, 1.72))
            + [("goto", 12.0, -6.4), ("goto", 9.6, -6.1)] + _stops4((6.678, -6.046), (-1.0, 0.0), (2.3, 1.9, 1.72)),
}
SCENARIOS["S71"]["starts"]["A2"] = {
    "start": (-9.0, -12.397, 0.0),
    "purpose": "V6 varis testi (bagimsiz, A ile ayni kazazede): bas tarafindan bant ortasi 1.90 m ve 2.3 m duruslar",
    "victims": SCENARIOS["S71"]["starts"]["A"]["victims"],
    "decoys": [], "likes": [],
    "cmds": [("wait", 2.0)] + _stops4((-2.113, -12.397), (1.0, 0.0), (2.3, 1.9)),
}

# ---------------------------------------------------------------- V6.1: poz bazli mesafe kalibrasyonu (S71, lidar ile)
# Esra 14.12.2026: kalibrasyon kayitlari Arzu (S71), bagimsiz test Esra kayitlari. Her kazazede ayri kayit (K1..K9);
# pozlar: oturan (onden), yan yatan (yandan), yatan kazazedeye bas tarafindan (govde ekseni boyunca). Yerler V5/V6
# test ve gelistirme kazazedelerinden >= 4 m uzakta, sonuca bakilmadan secildi. Duruslar merkeze
# 2.10 / 2.02 / 1.98 / 1.90 / 1.82 / 1.78 / 1.70 m (1.8 ve 2.0 m sinirlarinin iki yani ve 1.9 m), her biri 4 s.
CAL_DISTS = (2.10, 2.02, 1.98, 1.90, 1.82, 1.78, 1.70)
_K = [  # id, tur, poz, model x, y, yaw (derece), yaklasma yonu (derece; robot -> kazazede)
    ("K1", "sitting", "oturan", -11.5, -3.74, 0, 180),
    ("K2", "sitting_yesil", "oturan", -1.5, 7.24, 180, 0),
    ("K3", "sitting_kirmizi", "oturan", 7.5, 0.76, 0, 180),
    ("K4", "marcus_yesil", "yan_sag", -6.807, -13.887, 0, 180),
    ("K5", "carlos_toz", "yan_sol", -2.178, 11.146, 0, 0),
    ("K6", "marcus", "yan_sol", -5.113, 1.807, 90, 90),
    ("K7", "marcus", "sirtustu", -7.497, -9.113, 180, 90),
    ("K8", "carlos", "yuzustu", 1.854, 7.004, 90, 0),
    ("K9", "marcus_toz", "sirtustu", -13.387, 12.003, -90, 180),
]
_KPOZ = {"oturan": "oturan (onden)", "yan_sag": "yan yatan (yandan)", "yan_sol": "yan yatan (yandan)",
         "sirtustu": "bas tarafindan", "yuzustu": "bas tarafindan"}


def _cal_scene(sid, kind, pose, x, y, yawd, angd):
    from scene_geom import victim_gt
    v = {"id": f"S71{sid}_cal", "kind": kind, "x": x, "y": y, "yaw": yawd * D2R, "pose": pose}
    c = victim_gt(v)["center"]
    u = (round(math.cos(angd * D2R), 6), round(math.sin(angd * D2R), 6))
    # bas tarafindan yaklasmada 1.70 m'de robot (0.45 m yaricap) govde ayak izine giriyor -> en yakin durus 1.74 m
    dists = CAL_DISTS if pose in ("oturan", "yan_sag", "yan_sol") else CAL_DISTS[:-1] + (1.74,)
    return {
        "start": (round(c[0] - 3.0 * u[0], 3), round(c[1] - 3.0 * u[1], 3), angd * D2R),
        "purpose": f"V6.1 kalibrasyon: {_KPOZ[pose]}, {kind}; merkeze " + " / ".join(f"{d:.2f}" for d in dists)
                   + " m duruslar (4 s)",
        "calibration": {"pose_class": _KPOZ[pose].split(" (")[0], "dists_m": list(dists)},
        "victims": [v], "decoys": [], "likes": [],
        "cmds": [("wait", 2.0)] + _stops4((c[0], c[1]), u, dists),
    }


for _k in _K:
    SCENARIOS["S71"]["starts"][_k[0]] = _cal_scene(*_k)
