"""RGB-D ve termal dogrulama (tek kare gozlem + cok gozlemli dogrulama kriterleri).

Tek kare (MultimodalVerifier.observations):
  * V2 RGB adaylari ve V2 THERMAL_DEPTH_HYPOTHESIS bolgeleri birlestirilir; termal bolge merkezi bir RGB kutusunun
    icindeyse o gozleme baglanir (RGB+termal), kalan termal bolgeler yalniz-termal gozlem olur.
  * Sicak piksel bandi: tracking_config.json observation.warm_ck (300-318 K). Bu bandin disindaki sicak cevre
    nesneleri (ornek: 318 K ustu) gozlem uretmez.
  * Derinlik: sicak piksellerin medyan derinligi + inlier bandi -> yuzey noktasi (VictimLocalizer.measure).
  * Gorunurluk: goruntu kenari, onde ortucu ve bitisik ortucu -> kismi gorunum bayraklari.
  * Ayni karede merkezleri yakin gozlemler tek gozlem olur (enkaz kazazedeyi ikiye boldugunde).
Yanlis pozitif kurallari (takipte, victim_tracker.py):
  * termal destegi olmayan RGB gozlemi hedef OLUSTURMAZ ("rgb_only_no_thermal_support");
  * V4: geometrik olarak insana uymayan gozlem (metrik boyut veya zeminden ust yukseklik > 2.2 m) hedef OLUSTURMAZ
    ve hedefi guncellemez ("geometry_implausible_for_human");
  * termal esik tek basina insan dogrulamasi degildir: yalniz termal+derinlik hedefi THERMAL_ONLY kalir; dogrulama
    RGB+termal gozlem ister.
Cok gozlemli dogrulama (confirmation): >= min gozlem, >= min RGB+termal gozlem, >= min zaman araligi ve
gorus acisi / kamera yer degistirmesi. Yalniz-termal gozlem sayisinin artmasi tek basina dogrulama saglamaz.
Yaklasma dogrulamasi (ApproachVerifier, V4): son 12 islenmis karelik pencerede robot merkezi (rescue_ugv/chassis)
ile kazazede tahmini merkezi arasindaki yatay mesafe; kriterler tracking_config.json "approach" bolumundedir.
Tek kare ve cok gozlemli dogrulama hesabi V3 target_tracker.py ile aynidir.
"""
import math
from collections import OrderedDict

import numpy as np

import perception_runtime as prt


class Obs:
    __slots__ = ("rgb", "rgb_conf", "rgb_status", "thermal", "warm_px", "warm_frac", "bbox", "pix", "kind",
                 "surface_c", "center_c", "cov_surface_c", "cov_center_c", "range_m", "edge", "occl", "occl_frac",
                 "extent_m", "sources", "cand_ids", "hyp_ids", "depth_ok", "adj_frac", "geom", "nearest_h_m",
                 "nearest_sigma_m", "edge_guard", "size_check", "split_from", "center_model",
                 "center_model_cov_c", "bm_args")

    def __init__(self):
        for k in Obs.__slots__:
            setattr(self, k, None)


def vis_label(edge, occl):
    if edge and occl:
        return "EDGE_TRUNCATED_AND_OCCLUSION_SUSPECTED"
    if edge:
        return "EDGE_TRUNCATED"
    if occl:
        return "OCCLUSION_SUSPECTED"
    return "FULL"


def size_status(tr, v5, hb=None):
    """V5 boyut durumu: HUMAN_SIZE_VERIFIED / TOO_SMALL_FOR_HUMAN / UNKNOWN_NO_FULL_VIEW.
    V6'da (human_body_consistency) ayni adlar korunur: HUMAN_SIZE_VERIFIED = en az bir tam gorunumde bir insan
    durus modeline uydu; TOO_SMALL_FOR_HUMAN = >= min_full_view_observations tam gorunumun hicbiri uymadi."""
    if hb and hb.get("enabled"):
        # V6: tam gorunumlerin cogunlugu (consistent_fraction) bir insan durusuna uymali; tek tutarli kare yetmez
        n, c = tr.get("full_view_n", 0), tr.get("consistent_n", 0)
        if c >= hb.get("min_consistent_views", 2) and c >= hb.get("consistent_fraction", 0.5) * n:
            return "HUMAN_SIZE_VERIFIED"
        if n >= v5.get("min_full_view_observations", 3):
            return "TOO_SMALL_FOR_HUMAN"
        return "UNKNOWN_NO_FULL_VIEW"
    if tr.get("size_verified"):
        return "HUMAN_SIZE_VERIFIED"
    if tr.get("full_view_n", 0) >= v5.get("min_full_view_observations", 3):
        return "TOO_SMALL_FOR_HUMAN"
    return "UNKNOWN_NO_FULL_VIEW"


class MultimodalVerifier:
    def __init__(self, cfg, localizer):
        self.cfg = cfg
        self.loc = localizer
        self.H, self.W = localizer.H, localizer.W

    # ----- tek kare
    def warm_components(self, Tck):
        lo, hi = self.cfg["observation"]["warm_ck"]
        warm = (Tck >= lo) & (Tck <= hi)
        if not warm.any():
            return warm, {}
        lab, n = prt._label8(warm)
        comps = {}
        for i, sl in enumerate(prt._find_objects(lab, n), 1):
            ys, xs = np.nonzero(lab[sl] == i)
            ys, xs = ys + sl[0].start, xs + sl[1].start
            comps[(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))] = (ys, xs)
        return warm, comps

    def edge_only(self, ob):
        m = self.cfg["observation"]["edge_margin_px"]
        x0, y0, x1, y1 = ob.bbox
        return bool(x0 <= m or y0 <= m or x1 >= self.W - 1 - m or y1 >= self.H - 1 - m)

    def visibility(self, ob, D):
        oc = self.cfg["observation"]
        x0, y0, x1, y1 = ob.bbox
        ob.edge = self.edge_only(ob)
        ob.occl, ob.occl_frac = False, None
        if ob.surface_c is None:
            return
        ex = oc["occluder_window_expand"]
        w, h = x1 - x0 + 1, y1 - y0 + 1
        X0, X1 = max(0, int(x0 - ex * w)), min(self.W, int(math.ceil(x1 + 1 + ex * w)))
        Y0, Y1 = max(0, int(y0 - ex * h)), min(self.H, int(math.ceil(y1 + 1 + ex * h)))
        dd = D[Y0:Y1, X0:X1]
        vv, uu = np.mgrid[Y0:Y1, X0:X1]
        fin = np.isfinite(dd)
        if not fin.any():
            return
        P = self.loc.backproject(uu[fin].astype(float), vv[fin].astype(float), dd[fin].astype(float))
        hg = self.loc.height_above_ground(P)
        dm = ob.surface_c[2]
        near = dd[fin] < dm - oc["occluder_margin_m"]
        above = hg > oc["occluder_min_height_m"]
        frac = float((near & above).sum()) / float(dd.size)
        ob.occl_frac = frac
        ob.occl = bool(frac >= oc["occluder_min_fraction"])
        # bitisik ortucu: sicak bolgenin hemen yaninda (halka), ayni mesafede veya onde, zeminden yuksek, sicak olmayan
        # nesne (ornek: kazazedenin bacaklarinin uzerindeki enkaz blogu). Yalnizca sicak maskesi olan gozlemlerde.
        ob.adj_frac = None
        if ob.pix is not None:
            k = max(2, int(round(oc["adjacent_ring_m"] * self.loc.fx / max(dm, 0.5))))
            ys, xs = ob.pix
            Y0, Y1 = max(0, int(ys.min()) - k), min(self.H, int(ys.max()) + k + 1)
            X0, X1 = max(0, int(xs.min()) - k), min(self.W, int(xs.max()) + k + 1)
            m = np.zeros((Y1 - Y0, X1 - X0), bool)
            m[ys - Y0, xs - X0] = True
            dil = m.copy()
            for s in range(1, k + 1):
                dil[:, s:] |= m[:, :-s]
                dil[:, :-s] |= m[:, s:]
            dil2 = dil.copy()
            for s in range(1, k + 1):
                dil2[s:, :] |= dil[:-s, :]
                dil2[:-s, :] |= dil[s:, :]
            ring = dil2 & ~m
            if ring.any():
                ry, rx = np.nonzero(ring)
                rd = D[ry + Y0, rx + X0]
                ok = np.isfinite(rd)
                cond = np.zeros(len(rd), bool)
                if ok.any():
                    Pr = self.loc.backproject((rx[ok] + X0).astype(float), (ry[ok] + Y0).astype(float),
                                              rd[ok].astype(float))
                    hr = self.loc.height_above_ground(Pr)
                    cond[ok] = ((rd[ok] <= dm + oc["adjacent_depth_band_m"]) & (hr > oc["occluder_min_height_m"]))
                    Tc = getattr(self, "_cur_T", None)
                    if Tc is not None and (self.cfg.get("human_body_consistency") or {}).get("enabled"):
                        # V6: halkadaki sicak (insan bandi) pikseller ortucu degildir (bolunmus parcalar birbirini
                        # ortucu saymasin); ortucu = sicak olmayan, onde/ayni mesafede, zeminden yuksek nesne
                        lo, hi = oc["warm_ck"]
                        tw = Tc[ry + Y0, rx + X0]
                        cond &= ~((tw >= lo) & (tw <= hi))
                ob.adj_frac = float(cond.mean())
                ob.occl = bool(ob.occl or ob.adj_frac >= oc["occluder_min_fraction"])

    def observations(self, out, Tck, D):
        """V2 adaylari + termal hipotezlerden tek kare gozlemleri (ayni kazazede tek gozlem olacak sekilde)."""
        oc = self.cfg["observation"]
        self._cur_T = Tck
        comps = {}
        if Tck is not None:
            _, comps = self.warm_components(Tck)
        hyps = [h for h in (out.get("thermal_hypotheses") or []) if h["status"] == "THERMAL_DEPTH_HYPOTHESIS"]
        obs, rgb_obs = [], []
        for c in out["candidates"]:
            ob = Obs()
            b = c["bbox_xyxy"]
            ob.rgb, ob.rgb_conf, ob.rgb_status = True, float(c["confidence"]), c["status"]
            ob.thermal = bool(c.get("thermal_support"))
            ob.bbox = [max(0, int(math.floor(b[0]))), max(0, int(math.floor(b[1]))),
                       min(self.W - 1, int(math.ceil(b[2])) - 1), min(self.H - 1, int(math.ceil(b[3])) - 1)]
            ob.cand_ids, ob.hyp_ids, ob.pix = [c["candidate_id"]], [], None
            ob.warm_px, ob.warm_frac, ob.depth_ok = 0, c.get("thermal_band_fraction"), False
            rgb_obs.append(ob)
        # termal hipotezi, merkezi (pay dahil) kutu icindeyse o RGB gozlemine baglanir; en yakin kutu merkezi
        free = []
        for h in hyps:
            cu, cv = h["centroid_uv"]
            best, bd = None, None
            for ob in rgb_obs:
                x0, y0, x1, y1 = ob.bbox
                mg = oc["attach_margin_px"]
                if x0 - mg <= cu <= x1 + mg and y0 - mg <= cv <= y1 + mg:
                    dist = math.hypot((x0 + x1) / 2 - cu, (y0 + y1) / 2 - cv)
                    if bd is None or dist < bd:
                        best, bd = ob, dist
            key = tuple(h["bbox_uv"])
            if best is None:
                free.append((h, comps.get(key)))
            else:
                best.thermal = True
                best.hyp_ids.append(h["hypothesis_id"])
                if comps.get(key) is not None:
                    ys, xs = comps[key]
                    best.pix = (ys, xs) if best.pix is None else (np.concatenate([best.pix[0], ys]),
                                                                  np.concatenate([best.pix[1], xs]))
                    best.split_from = (best.split_from or []) + [(h, (ys, xs))]
        # V5: birbirine yakin kazazedeler -> tek RGB kutusunda birden fazla, metrik olarak ayrik termal bolge varsa
        # her bolge ayri RGB+termal gozlem olur (kutu birlesmesinin ID karismasina yol acmasini onler).
        v5 = self.cfg.get("v5", {})
        if v5.get("split_rgb_box_by_thermal_components") and D is not None:
            rgb_obs = sum((self._split(ob, D) for ob in rgb_obs), [])
        for ob in rgb_obs:
            if D is not None:
                x0, y0, x1, y1 = ob.bbox
                if ob.pix is None and Tck is not None:          # kutudaki sicak pikseller (hipotez yoksa)
                    lo, hi = oc["warm_ck"]
                    sub = Tck[y0:y1 + 1, x0:x1 + 1]
                    ys, xs = np.nonzero((sub >= lo) & (sub <= hi))
                    if len(ys) >= oc["min_depth_pixels"]:
                        ob.pix = (ys + y0, xs + x0)
                if ob.pix is not None:
                    ob.warm_px = int(len(ob.pix[0]))
                    ok = self.loc.measure(ob.pix[0], ob.pix[1], D, ob)
                    ob.kind = "rgb_box+thermal_mask+depth" if ok else None
                if not ob.depth_ok:                              # sicak destek yoksa: kutu cekirdegi derinligi
                    f = oc["rgb_core_fraction"]
                    cw, ch = (x1 - x0 + 1) * f / 2, (y1 - y0 + 1) * f / 2
                    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
                    vv, uu = np.mgrid[int(my - ch):int(my + ch) + 1, int(mx - cw):int(mx + cw) + 1]
                    ok = self.loc.measure(vv.ravel(), uu.ravel(), D, ob)
                    ob.kind = "rgb_box_core+depth" if ok else "rgb_box_only"
            else:
                ob.kind = "rgb_box_only"
            ob.sources = ["rgb"] + (["thermal"] if ob.thermal else []) + (["depth"] if ob.depth_ok else [])
            obs.append(ob)
        for h, comp in free:
            ob = Obs()
            ob.rgb, ob.rgb_conf, ob.rgb_status, ob.thermal = False, None, None, True
            ob.bbox = list(h["bbox_uv"])
            ob.cand_ids, ob.hyp_ids, ob.warm_px, ob.warm_frac = [], [h["hypothesis_id"]], h["warm_pixels"], None
            ob.depth_ok, ob.pix = False, comp
            if comp is not None and D is not None:
                self.loc.measure(comp[0], comp[1], D, ob)
            ob.kind = "thermal_mask+depth" if ob.depth_ok else "thermal_mask_only"
            ob.sources = ["thermal"] + (["depth"] if ob.depth_ok else [])
            obs.append(ob)
        for ob in obs:
            if D is not None:
                self.visibility(ob, D)
            else:
                ob.edge = self.edge_only(ob)
                ob.occl, ob.occl_frac = False, None
            if ob.depth_ok:
                self.loc.finish(ob)
        out = self.merge_in_frame(obs, D)
        for ob in out:
            self.v5_flags(ob)
        return out

    # ----- V5 yardimcilari
    def v5_flags(self, ob):
        """edge_guard: kutu goruntu kenarina edge_guard_px kadar yakin (kismen goruntu disi olabilir).
        size_check: tam gorunen gozlemde metrik boyut insan alt sinirina ulasiyor mu (None: degerlendirilemedi)."""
        v5 = self.cfg.get("v5", {})
        g = v5.get("edge_guard_px", self.cfg["observation"]["edge_margin_px"])
        x0, y0, x1, y1 = ob.bbox
        ob.edge_guard = bool(ob.edge or x0 <= g or x1 >= self.W - 1 - g)
        full = bool(ob.depth_ok and ob.geom is not None and not ob.edge_guard and not ob.occl)
        if not full:
            ob.size_check = None
            return
        hb = self.cfg.get("human_body_consistency")
        if hb and hb.get("enabled"):
            # V6: tam gorunen gozlem bir insan durus modeline (yatan / yan yatan / oturan) geometrik olarak uyuyor mu
            top, eh = ob.geom["top_height_above_ground_m"], ob.geom["extent_horizontal_m"]
            ok = any(r["top_m"][0] <= top <= r["top_m"][1] and eh >= r["min_horizontal_extent_m"]
                     for r in hb["postures"].values())
            ob.size_check = bool(ok)
        else:
            ob.size_check = bool(ob.geom["extent_max_m"] >= v5.get("min_full_view_extent_m", 0.0))

    def _cluster3d(self, ys, xs, D):
        """Sicak piksellerin 3B yatay (optik x, derinlik z) kumeleri: cell_m izgarada 8-bagli bilesenler; iki kume
        arasinda en az ~2 hucre (2 * cell_m) bosluk olmalidir. Tek govde surekli yuzey oldugundan bolunmez."""
        v5 = self.cfg.get("v5", {})
        cell = v5.get("split_cell_m", 0.15)
        oc = self.cfg["observation"]
        d = D[ys, xs]
        ok = np.isfinite(d) & (d > oc["depth_range_m"][0]) & (d < oc["depth_range_m"][1])
        if int(ok.sum()) < 2 * oc["min_depth_pixels"]:
            return [(ys, xs)]
        ys2, xs2, d2 = ys[ok], xs[ok], d[ok]
        P = self.loc.backproject(xs2.astype(float), ys2.astype(float), d2.astype(float))
        gx = np.floor(P[:, 0] / cell).astype(int)
        gz = np.floor(P[:, 2] / cell).astype(int)
        gx -= gx.min()
        gz -= gz.min()
        if gx.max() > 400 or gz.max() > 400:
            return [(ys, xs)]
        grid = np.zeros((gz.max() + 1, gx.max() + 1), bool)
        grid[gz, gx] = True
        lab, n = prt._label8(grid)
        if n < 2:
            return [(ys, xs)]
        lp = lab[gz, gx]
        # yalniz insan parcasi boyutundaki kumeler (>= split_min_part_extent_m) ayri parca olur; kucuk kumeler en
        # yakin buyuk kumeye baglanir (tek sicak nesnenin kirintilari ayri hedef acmasin)
        min_ext = v5.get("split_min_part_extent_m", 0.0)
        big, small = [], []
        for k in range(1, n + 1):
            m = lp == k
            if int(m.sum()) < oc["min_depth_pixels"]:
                small.append(m)
                continue
            Q = P[m]
            ext = float(max(np.ptp(Q[:, 0]), np.ptp(Q[:, 1]), np.ptp(Q[:, 2])))
            (big if ext >= min_ext else small).append(m)
        if len(big) < 2:
            return [(ys, xs)]
        cen = [P[m].mean(axis=0) for m in big]
        for m in small:
            c = P[m].mean(axis=0)
            j = int(np.argmin([np.linalg.norm(c - q) for q in cen]))
            big[j] = big[j] | m
        return [(ys2[m], xs2[m]) for m in big]

    def _two_body(self, ys, xs, D, tb):
        """V6 iki govde testi: tek sicak bolgenin zemindeki izdusumu (robot -> bolge isini boyunca derinlik kaplami
        e_r, isina dik kaplam e_c) tek bir yatan govdeyle (L x W dikdortgen, her yonelim) uyumlu mu? Uyumsuzsa
        (e_r > tek govdenin e_c ile birlikte verebilecegi en buyuk isin kaplami + pay) bolge isin boyunca en buyuk
        bosluktan iki parcaya ayrilir. Yan yana yatan ve bakis dogrultusunda ust uste gorunen iki kazazede icin."""
        oc = self.cfg["observation"]
        d = D[ys, xs]
        ok = np.isfinite(d) & (d > oc["depth_range_m"][0]) & (d < oc["depth_range_m"][1])
        if int(ok.sum()) < 2 * oc["min_depth_pixels"]:
            return [(ys, xs)]
        ys2, xs2 = ys[ok], xs[ok]
        P = self.loc.backproject(xs2.astype(float), ys2.astype(float), d[ok].astype(float))
        Pb = P @ self.loc.T_base_cam[:3, :3].T + self.loc.T_base_cam[:3, 3]
        xy = Pb[:, :2]
        c0 = xy.mean(axis=0)
        rh = c0 / max(np.linalg.norm(c0), 1e-9)
        rp = np.array([-rh[1], rh[0]])
        a = xy @ rh
        e_r = float(np.percentile(a, 98) - np.percentile(a, 2))
        e_c = float(np.percentile(xy @ rp, 98) - np.percentile(xy @ rp, 2))
        L, W = tb["length_m"], tb["width_m"]
        th = np.linspace(0.0, np.pi / 2, 91)
        feas = L * np.cos(th) + W * np.sin(th) >= e_c - tb["margin_m"]
        # isina dik kaplam tek govdenin kosegeninden bile genisse tek govde olamaz -> e_r ne olursa olsun bolmeyi dene
        er_max = (float(np.max((L * np.sin(th) + W * np.cos(th))[feas])) + tb["margin_m"]) if feas.any() else -1.0
        if e_r <= er_max:
            return [(ys, xs)]
        # isin boyunca iki sinif (Otsu: siniflar arasi varyansi en buyuk esik)
        srt = np.sort(a)
        n = len(srt)
        cs = np.cumsum(srt)
        best, cut = -1.0, None
        for i in range(oc["min_depth_pixels"], n - oc["min_depth_pixels"]):
            w1, w2 = i / n, 1 - i / n
            m1_, m2_ = cs[i - 1] / i, (cs[-1] - cs[i - 1]) / (n - i)
            v = w1 * w2 * (m1_ - m2_) ** 2
            if v > best:
                best, cut, sep = v, (srt[i - 1] + srt[i]) / 2.0, m2_ - m1_
        if cut is None or sep < tb["min_center_separation_m"]:
            return [(ys, xs)]
        m1, m2 = a <= cut, a > cut
        if min(int(m1.sum()), int(m2.sum())) < oc["min_depth_pixels"]:
            return [(ys, xs)]
        hb = self.cfg.get("human_body_consistency")
        if tb.get("require_both_parts_human_consistent") and hb and hb.get("enabled"):
            # her iki parca da bir insan durus modeline (ust yukseklik + zemin izdusumu) uymali; aksi halde (ornek:
            # kazazede + yanindaki radyator) bolme yapilmaz, sicak nesne parcasi 'kisi' kutusunu miras almaz
            hg = Pb[:, 2] + oc["base_height_above_ground_m"]
            for mm in (m1, m2):
                top = float(hg[mm].max())
                eh = float(np.hypot(np.ptp(Pb[mm, 0]), np.ptp(Pb[mm, 1])))
                if not any(r["top_m"][0] <= top <= r["top_m"][1] and eh >= r["min_horizontal_extent_m"]
                           for r in hb["postures"].values()):
                    return [(ys, xs)]
        return [(ys2[m1], xs2[m1]), (ys2[m2], xs2[m2])]

    def _split(self, ob, D):
        """V5: tek RGB kutusundaki sicak bolgeleri (ayri termal bolgeler ve tek bolge icindeki 3B bosluklu kumeler)
        metrik merkezlerine gore gruplar; merkezleri in_frame_merge_radius_m'den uzak >= 2 grup varsa her grup ayri
        RGB+termal gozlem olur."""
        parts = ob.split_from or []
        if not parts:
            return [ob]
        r = self.cfg["observation"]["in_frame_merge_radius_m"]
        sub = []
        use3d = self.cfg.get("v5", {}).get("split_3d_enabled", False)
        tb = self.cfg.get("two_body_split", {})
        for h, (ys, xs) in parts:
            pieces = self._cluster3d(ys, xs, D) if use3d else [(ys, xs)]
            if tb.get("enabled"):
                pieces = sum((self._two_body(cys, cxs, D, tb) for cys, cxs in pieces), [])
            for cys, cxs in pieces:
                sub.append((h, cys, cxs))
        meas = []
        for h, ys, xs in sub:
            t = Obs()
            if self.loc.measure(ys, xs, D, t):
                meas.append((h, ys, xs, t))
        if len(meas) < 2:
            return [ob]
        # merkezleri r icinde olan parcalar ayni kazazede (birlesim-bul)
        par = list(range(len(meas)))

        def find(i):
            while par[i] != i:
                par[i] = par[par[i]]
                i = par[i]
            return i
        for i in range(len(meas)):
            for j in range(i + 1, len(meas)):
                if np.linalg.norm(meas[i][3].center_c - meas[j][3].center_c) <= r:
                    par[find(i)] = find(j)
        groups = OrderedDict()
        for i in range(len(meas)):
            groups.setdefault(find(i), []).append(i)
        if len(groups) < 2:
            return [ob]
        out = []
        for g in groups.values():
            ys = np.concatenate([meas[i][1] for i in g])
            xs = np.concatenate([meas[i][2] for i in g])
            hids = sorted({meas[i][0]["hypothesis_id"] for i in g})
            n = Obs()
            n.rgb, n.rgb_conf, n.rgb_status, n.thermal = True, ob.rgb_conf, ob.rgb_status, True
            n.bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            n.cand_ids, n.hyp_ids, n.pix = list(ob.cand_ids), hids, (ys, xs)
            n.warm_px, n.warm_frac, n.depth_ok = 0, ob.warm_frac, False
            n.split_from = ("rgb_box_split_by_thermal_components" if len({meas[i][0]["hypothesis_id"]
                                                                           for i in range(len(meas))}) >= 2
                            else ("rgb_box_split_by_3d_gap" if use3d else "rgb_box_split_two_body"))
            out.append(n)
        return out

    def merge_in_frame(self, obs, D):
        """Ayni karede merkezleri birbirine merge_radius_m'den yakin gozlemler tek gozlem olur (ornek: enkaz
        kazazedeyi ikiye boldugunde iki termal bolge)."""
        r = self.cfg["observation"]["in_frame_merge_radius_m"]
        idx = [i for i, o in enumerate(obs) if o.depth_ok]
        parent = list(range(len(obs)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                if np.linalg.norm(obs[i].center_c - obs[j].center_c) <= r:
                    parent[find(i)] = find(j)
        groups = OrderedDict()
        for i in range(len(obs)):
            groups.setdefault(find(i), []).append(i)
        out = []
        for g in groups.values():
            if len(g) == 1:
                out.append(obs[g[0]])
                continue
            m = Obs()
            parts = [obs[i] for i in g]
            m.rgb = any(p.rgb for p in parts)
            confs = [p.rgb_conf for p in parts if p.rgb_conf is not None]
            m.rgb_conf = max(confs) if confs else None
            m.rgb_status = next((p.rgb_status for p in parts if p.rgb), None)
            m.thermal = any(p.thermal for p in parts)
            m.cand_ids = sum((p.cand_ids for p in parts), [])
            m.hyp_ids = sum((p.hyp_ids for p in parts), [])
            m.bbox = [min(p.bbox[0] for p in parts), min(p.bbox[1] for p in parts),
                      max(p.bbox[2] for p in parts), max(p.bbox[3] for p in parts)]
            m.warm_px = sum(p.warm_px or 0 for p in parts)
            m.warm_frac = None
            pix = [p.pix for p in parts if p.pix is not None]
            ok = False
            if pix and D is not None:
                ok = self.loc.measure(np.concatenate([p[0] for p in pix]), np.concatenate([p[1] for p in pix]), D, m)
            if not ok:            # en buyuk parcanin olcumu
                best = max(parts, key=lambda p: (p.warm_px or 0))
                for k in ("surface_c", "center_c", "cov_surface_c", "range_m", "extent_m", "geom", "nearest_h_m",
                          "nearest_sigma_m"):
                    setattr(m, k, getattr(best, k))
                m.depth_ok = True
            m.kind = "merged:" + "+".join(sorted({p.kind for p in parts}))
            m.sources = (["rgb"] if m.rgb else []) + (["thermal"] if m.thermal else []) + ["depth"]
            m.edge = any(p.edge for p in parts)
            m.occl = any(p.occl for p in parts) or True          # bolunmus gorunum: ortulme supheli
            fr = [p.occl_frac for p in parts if p.occl_frac is not None]
            m.occl_frac = max(fr) if fr else None
            self.loc.finish(m)
            out.append(m)
        return out

    # ----- cok gozlemli dogrulama
    def valid_history(self, tr, now):
        lim = now - int(self.cfg["lifecycle"]["observation_validity_s"] * 1e9)
        return [h for h in tr["hist"] if h["ns"] >= lim]

    def confirmation(self, tr, now, pose_mode):
        cc = self.cfg["confirmation"]
        vh = self.valid_history(tr, now)
        n = len(vh)
        nrt = sum(1 for h in vh if h["rgb"] and h["thermal"])
        span = (vh[-1]["ns"] - vh[0]["ns"]) / 1e9 if n >= 2 else 0.0
        cams = [h["cam"] for h in vh if h["cam"] is not None]
        base, ang = None, None
        if len(cams) >= 2 and pose_mode != "static_assumption":
            C = np.array(cams)
            base = float(max(np.linalg.norm(C[i] - C[j]) for i in range(len(C)) for j in range(i + 1, len(C))))
            az = np.arctan2(C[:, 1] - tr["x"][1], C[:, 0] - tr["x"][0])
            az = np.sort(np.mod(az, 2 * math.pi))
            gaps = np.diff(np.concatenate([az, [az[0] + 2 * math.pi]]))
            ang = math.degrees(2 * math.pi - float(gaps.max()))
        crit = {"min_observations": n >= cc["min_observations"],
                "min_rgb_thermal_observations": nrt >= cc["min_rgb_thermal_observations"],
                "min_time_span_s": span >= cc["min_time_span_s"],
                "viewpoint_change": bool(base is not None and (ang >= cc["min_viewpoint_change_deg"]
                                                              or base >= cc["min_baseline_m"]))}
        if not cc["require_viewpoint_change"]:
            crit["viewpoint_change"] = True
        v5 = self.cfg.get("v5", {})
        if v5.get("require_size_verified_for_confirmation"):
            # V5: hedef en az min_full_view_observations kez tam gorundu ve hicbirinde metrik boyut insan alt sinirina
            # ulasmadiysa (kopek, su kabi, radyator) dogrulanmaz. Hic tam gorunmeyen (ortulu/kenar) hedefte boyut
            # bilinmez -> kriter engellemez (enkaz altindaki kazazede V4 gibi dogrulanabilir).
            st_ = size_status(tr, v5, self.cfg.get("human_body_consistency"))
            if (self.cfg.get("human_body_consistency") or {}).get("enabled"):
                # V6: tam gorundugu halde henuz hicbir tam gorunumde insan durus modeline uymayan hedef dogrulanmaz
                # (erken dogrulamayi onler, ornek: su kabi); hic tam gorunmeyen (ortulu/kenar) hedef engellenmez.
                crit["full_view_human_size"] = bool(st_ == "HUMAN_SIZE_VERIFIED" or tr.get("full_view_n", 0) == 0)
            else:
                crit["full_view_human_size"] = st_ != "TOO_SMALL_FOR_HUMAN"
        return all(crit.values()), crit, {"valid_observations": n, "rgb_thermal_observations": nrt,
                                          "time_span_s": span, "baseline_m": base, "viewpoint_spread_deg": ang}

    def evidence_level(self, tr, now, pose_mode):
        ok, crit, stats = self.confirmation(tr, now, pose_mode)
        vh = self.valid_history(tr, now)
        if ok:
            ev = "MULTI_OBSERVATION_CONFIRMED"
        elif any(h["rgb"] and h["thermal"] for h in vh):
            ev = "RGB_THERMAL"
        else:
            ev = "THERMAL_ONLY"
        return ev, ok, crit, stats

    def score(self, vh):
        """Kanit puani (kalibre olasilik DEGILDIR)."""
        sc = self.cfg["score"]
        if not vh:
            return 0.0
        s = [sc["w_rgb"] * (h["conf"] or 0.0) + sc["w_thermal"] * (1.0 if h["thermal"] else 0.0)
             + sc["w_depth"] * (1.0 if h["depth"] else 0.0) for h in vh]
        n_req = self.cfg["confirmation"]["min_observations"]
        return float(np.mean(s)) * min(1.0, len(vh) / n_req)


class ApproachVerifier:
    """1,8-2 m yaklasma dogrulamasi (Esra 13.12.2026 kriterleri). Pencere: son window_frames islenmis kare.
    Kesin ulasim (arrival_verified) yalnizca tum kriterler saglanir VE medyan mesafenin guven araligi
    (medyan +/- z * sigma_toplam) tamamen bant icindeyse isaretlenir."""

    def __init__(self, cfg):
        self.ac = cfg["approach"]

    def evaluate(self, window, tid):
        ac = self.ac
        lo, hi = ac["distance_band_m"]
        need = set(ac["multimodal_sensors"])
        frames = list(window)
        stamps = [f["ns"] for f in frames]
        rows = [f["targets"].get(tid) for f in frames]
        obs_rows = [r for r in rows if r is not None and r["observed"]]
        mm = [r for r in obs_rows if need.issubset(r["sensors"])]
        dur = (stamps[-1] - stamps[0]) / 1e9 if len(stamps) >= 2 else 0.0
        # duraganlik: penceredeki odometri pozlari (sensor damgasinda)
        T = [f["T_odom_base"] for f in frames]
        if T and all(t is not None for t in T):
            P = np.array([t[:2, 3] for t in T])
            yaw = np.array([math.atan2(t[1, 0], t[0, 0]) for t in T])
            trans = float(np.max(np.linalg.norm(P - P[0], axis=1)))
            rot = float(np.degrees(np.max(np.abs(np.angle(np.exp(1j * (yaw - yaw[0])))))))
        else:
            trans = rot = None
        stationary = bool(trans is not None and trans <= ac["stationary_max_translation_m"]
                          and rot <= ac["stationary_max_rotation_deg"])
        first = rows[0] is not None and rows[0]["exists"]
        id_kept = bool(first and rows[-1] is not None and rows[-1]["observed"]
                       and all(r is not None and r["exists"] and not r["lost"] for r in rows))
        d = np.array([r["center_h"] for r in obs_rows if r["center_h"] is not None], float)
        med = float(np.median(d)) if d.size else None
        sig_fused = obs_rows[-1]["center_sigma"] if obs_rows else None
        sig_spread = float(1.2533 * np.std(d, ddof=1) / math.sqrt(d.size)) if d.size >= 2 else None
        med_raw, sig_fused_raw = med, sig_fused
        sig_view = None
        cal = ac.get("calibration")
        if cal and med is not None:
            # V5: kalibre sapma ve belirsizlik modeli (kalibrasyon kayitlarindaki merkez mesafesi artiklarindan)
            med = med - cal["center_distance_bias_m"]
            d = d - cal["center_distance_bias_m"]
            # gorunmeyen govde uzunlugu: gorunen boyut insan boyu onbilgisinden kisaysa (bas/ayak tarafindan bakis,
            # oturan), merkez bakis isini boyunca (L - gorunen)/2 kadar kayabilir -> duzgun dagilim sigmasi
            ex = [r["extent"] for r in obs_rows if r.get("extent") is not None]
            L = cal.get("body_length_prior_m", 1.8)
            sig_view = max(0.0, L - float(np.median(ex))) / (2 * math.sqrt(3)) if ex else L / (2 * math.sqrt(3))
            sig_fused = math.sqrt(cal["sigma_a_m"] ** 2 + (cal["sigma_b_per_m"] * med) ** 2 + sig_view ** 2)
        v6 = ac.get("v6")
        n_unique = n_repeat = n_frozen = 0
        if v6 and v6.get("enabled"):
            # V6: mesafe = her karede olculen govde-modeli merkezinin robot merkezine yatay uzakligi (karenin kendi
            # olcumu; iz fuzyonu degil). Sigma = govde modeli isinsal sigmasi (medyan) + yalniz BENZERSIZ karelerden
            # dagilim/sqrt(n_benzersiz). Icerik tekrari kareler durganlik ve sure kanitidir, n'yi buyutmez.
            allm = [r for r in obs_rows if r.get("center_h_meas") is not None]
            # benzersiz olcum = farkli kaynak kare (tekrar satirlari kaynak karenin damgasini tasir)
            seen, uniq = set(), []
            for r in allm:
                if r.get("src_ns") not in seen:
                    seen.add(r.get("src_ns"))
                    uniq.append(r)
            n_unique, n_repeat = len(uniq), sum(1 for r in obs_rows if r.get("repeat"))
            n_frozen = sum(1 for f in frames if f.get("frozen"))
            dm = np.array([r["center_h_meas"] for r in allm], float)
            du = np.array([r["center_h_meas"] for r in uniq], float)
            med = float(np.median(dm)) - v6.get("center_distance_bias_m", 0.0) if dm.size else None
            sg = [r["center_sigma_radial"] for r in allm if r.get("center_sigma_radial") is not None]
            sig_fused = float(np.median(sg)) if sg else None
            sig_spread = float(1.2533 * np.std(du, ddof=1) / math.sqrt(du.size)) if du.size >= 2 else 0.0
            d = dm
            med_raw = float(np.median(dm)) if dm.size else None
        sig_tot = (math.sqrt(sig_fused ** 2 + (sig_spread or 0.0) ** 2) if sig_fused is not None else None)
        z = ac["confidence_z"]
        interval = [med - z * sig_tot, med + z * sig_tot] if (med is not None and sig_tot is not None) else None
        ns = np.array([r["nearest_h"] for r in obs_rows if r["nearest_h"] is not None], float)
        nsig = [r["nearest_sigma"] for r in obs_rows if r["nearest_sigma"] is not None]
        crit = {"distinct_stamps": len(set(stamps)) >= ac["min_distinct_stamps"],
                "min_multimodal_observations": len(mm) >= ac["min_multimodal_observations"],
                "same_id_kept": id_kept,
                "min_duration_s": dur >= ac["min_duration_s"],
                "robot_stationary": stationary,
                "median_distance_in_band": bool(med is not None and lo <= med <= hi)}
        if v6 and v6.get("enabled"):
            # anlik durganlik: son iki kare arasinda robot fiilen duruyor (kalkis/yavaslama aninda iddia yok)
            now_ok = False
            if len(T) >= 2 and T[-1] is not None and T[-2] is not None:
                dtr = float(np.linalg.norm(T[-1][:2, 3] - T[-2][:2, 3]))
                dyw = abs(math.degrees(math.atan2(T[-1][1, 0], T[-1][0, 0]) - math.atan2(T[-2][1, 0], T[-2][0, 0])))
                dyw = min(dyw, 360.0 - dyw)
                dt = max((stamps[-1] - stamps[-2]) / 1e9, 1e-3)
                now_ok = (dtr / dt <= v6["stationary_now_max_speed_mps"]
                          and dyw / dt <= v6["stationary_now_max_yaw_rate_dps"])
            crit["robot_stationary_now"] = bool(now_ok)
            crit["sensor_not_frozen"] = n_frozen == 0
            crit["min_unique_observations"] = n_unique >= v6.get("min_unique_observations", 1)
            crit["body_center_model"] = sig_fused is not None
        conf_in_band = bool(interval is not None and interval[0] >= lo and interval[1] <= hi)
        verified = all(crit.values()) and conf_in_band
        if verified:
            status = "ARRIVAL_VERIFIED"
        elif all(crit.values()):
            status = "IN_BAND_UNCERTAIN"
        elif crit["median_distance_in_band"]:
            status = "IN_BAND_CRITERIA_NOT_MET"
        else:
            status = "NOT_IN_BAND_OR_INSUFFICIENT"
        r3 = (lambda v: None if v is None else round(float(v), 3))
        return {"status": status, "arrival_verified": verified,
                "criteria": crit, "median_in_band_with_confidence": conf_in_band,
                "window": {"frames": len(frames), "distinct_stamps": len(set(stamps)), "duration_s": r3(dur),
                           "first_stamp_ns": int(stamps[0]) if stamps else None,
                           "last_stamp_ns": int(stamps[-1]) if stamps else None,
                           "observed_frames": len(obs_rows), "multimodal_observations": len(mm),
                           "robot_max_translation_m": r3(trans), "robot_max_rotation_deg": r3(rot),
                           "unique_content_observations": n_unique, "content_repeat_observations": n_repeat,
                           "frozen_sensor_frames": n_frozen},
                "method": "v6_body_center_per_frame" if (v6 and v6.get("enabled")) else "v5_track_fusion",
                "center_distance_horizontal_m": {"metric": "rescue_ugv/chassis merkezi -> kazazede tahmini merkezi, yatay XY",
                                                 "median": r3(med), "min": r3(d.min()) if d.size else None,
                                                 "max": r3(d.max()) if d.size else None, "n": int(d.size),
                                                 "sigma_fused_m": r3(sig_fused), "sigma_spread_m": r3(sig_spread),
                                                 "sigma_total_m": r3(sig_tot), "confidence_z": z,
                                                 "interval_m": [r3(v) for v in interval] if interval else None,
                                                 "calibration_applied": bool(cal),
                                                 "median_uncorrected": r3(med_raw),
                                                 "sigma_fused_uncorrected_m": r3(sig_fused_raw),
                                                 "bias_corrected_m": cal["center_distance_bias_m"] if cal else None,
                                                 "sigma_unobserved_body_m": r3(sig_view)},
                "nearest_surface_distance_horizontal_m": {
                    "metric": "rescue_ugv/chassis merkezi -> olculen yuzeyin en yakin noktasi, yatay XY (guvenlik)",
                    "median": r3(np.median(ns)) if ns.size else None, "min": r3(ns.min()) if ns.size else None,
                    "n": int(ns.size), "sigma_depth_model_m": r3(float(np.median(nsig))) if nsig else None},
                "band_m": [lo, hi], "motion_authorized": False}
