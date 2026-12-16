#!/usr/bin/env python3
"""Offline, read-only SE(2) registration prototype, no ROS or ground truth input."""
import argparse
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter, map_coordinates
from scipy.optimize import minimize
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def rotate(p, theta):
    c, s = np.cos(theta), np.sin(theta)
    return p @ np.array([[c, s], [-s, c]])


def load_capture(path):
    def read(name):
        if path.is_dir():
            return (path / name).read_bytes()
        with zipfile.ZipFile(path) as z:
            return z.read('capture/' + name)
    report = json.loads(read('AERIAL_CANDIDATES_V1.json'))
    row = report['samples'][0]
    if row['target_frame'] != 'world' or row['skew_ms'] != 0:
        raise ValueError('Expected synchronized aerial world-frame capture')
    with np.load(io.BytesIO(read(row['file'])), allow_pickle=False) as a:
        depth = a['depth'].copy()
    with np.load(io.BytesIO(read('SLAM_MAP.npz')), allow_pickle=False) as a:
        grid = a['grid'].copy()
        res = float(a['resolution'])
        org = a['origin_xyz'][:2].copy()
        rot = Rotation.from_quat(a['origin_quaternion']).as_matrix()[:2, :2]
    return row, depth, grid, res, org, rot


def run(path):
    row, depth, grid, res, org, rot = load_capture(path)
    cam = row['cameras']['depth']
    fx, fy, cx, cy = cam['intrinsics']
    if not (np.isfinite([fx, fy, cx, cy]).all() and fx > 0 and fy > 0 and res > 0):
        raise ValueError('Invalid calibration')
    v, u = np.where(np.isfinite(depth) & (depth > .1) & (depth < 60))
    d = depth[v, u].astype(float)
    p = Rotation.from_quat(cam['target_from_optical_quaternion_xyzw']).apply(
        np.c_[(u-cx)*d/fx, (v-cy)*d/fy, d]) + cam['target_from_optical_translation_m']
    # Prototype assumption: approximately flat floor at world z=0.
    obs = p[p[:, 2] > .35, :2]
    def xy(mask):
        y, x = np.where(mask)
        return (np.c_[x+.5, y+.5]*res) @ rot.T + org
    occupied = xy(grid == 100)
    free = xy(grid == 0)[::5]
    if len(obs) < 100 or len(occupied) < 100 or len(free) < 100:
        raise ValueError('Insufficient geometric evidence')
    tree = cKDTree(obs)
    step = .2
    lo = np.floor(p[:, :2].min(0)/step)*step
    hi = np.ceil(p[:, :2].max(0)/step)*step
    shape = tuple(np.rint((hi-lo)/step).astype(int)+1)
    if max(shape) > 1200:
        raise ValueError('Aerial scene exceeds prototype search bounds')
    occ = np.zeros(shape)
    ix = np.rint((obs-lo)/step).astype(int)
    occ[ix[:,0], ix[:,1]] = 1
    dist = distance_transform_edt(occ == 0)*step
    lik = np.exp(-.5*(dist/.26)**2)
    coverage = np.zeros(shape)
    ix = np.rint((p[:,:2]-lo)/step).astype(int)
    coverage[ix[:,0], ix[:,1]] = 1
    coverage = maximum_filter(coverage, size=3)
    def kernel(points, mins, shp):
        k = np.zeros(shp)
        ij = np.rint(points/step).astype(int)-mins
        np.add.at(k, (ij[:,0], ij[:,1]), 1/len(points))
        return k
    def corr(im, k):
        return fftconvolve(im, k[::-1,::-1], mode='full')
    cands = []
    for deg in range(-180, 180, 5):
        theta = np.deg2rad(deg)
        q, f = rotate(occupied, theta), rotate(free, theta)
        allp = np.rint(np.vstack([q,f])/step).astype(int)
        mn = allp.min(0)
        shp = tuple(allp.max(0)-mn+1)
        k, kf = kernel(q,mn,shp), kernel(f,mn,shp)
        cov = corr(coverage,k)
        score = corr(lik,k)-.25*corr(occ,kf)-.7*np.maximum(0,.98-cov)
        score[cov < .95] = -np.inf
        for _ in range(3):
            i,j = np.unravel_index(np.argmax(score), score.shape)
            sc = score[i,j]
            if not np.isfinite(sc):
                break
            pos = lo+(np.array([i,j])-np.array(shp)+1-mn)*step
            cands.append((float(sc), *pos, theta))
            score[max(0,i-5):i+6,max(0,j-5):j+6] = -np.inf
    if not cands:
        raise ValueError('No candidate with sufficient overlap')
    cands.sort(reverse=True)
    # Spatial subset used for refinement; coarse search uses all cells,
    # so the other subset is a diagnostic, not independent validation.
    train = (np.floor(occupied[:,0])+np.floor(occupied[:,1])).astype(int)%2 == 0
    if min(train.sum(), (~train).sum()) < 20:
        raise ValueError('Insufficient spatially distributed occupied cells')
    def distances(v, pts):
        return tree.query(rotate(pts,v[2])+v[:2])[0]
    def objective(v):
        ds = distances(v, occupied[train])
        f = map_coordinates(occ, ((rotate(free,v[2])+v[:2]-lo)/step).T,
                            order=1, mode='constant', cval=0)
        return float(np.mean(1-np.exp(-.5*(ds/.26)**2))+.25*np.mean(f))
    refined = []
    for _,x,y,t in cands[:30]:
        v = np.array([x,y,t])
        dt = np.deg2rad(6)
        opt = minimize(objective, v, method='Powell',
                       bounds=[(x-.5,x+.5),(y-.5,y+.5),(t-dt,t+dt)],
                       options={'maxiter':35,'xtol':.002,'ftol':.0002})
        if np.isfinite(opt.fun):
            refined.append((float(opt.fun),opt.x))
    if not refined:
        raise ValueError('No finite refined candidate')
    refined.sort(key=lambda r:r[0])
    cost, best = refined[0]
    def yawdiff(a,b):
        return abs((a-b+np.pi)%(2*np.pi)-np.pi)
    alt = next(((c,v) for c,v in refined[1:] if np.linalg.norm(v[:2]-best[:2])>1 or yawdiff(v[2],best[2])>np.deg2rad(10)),None)
    ds = distances(best,occupied)
    q = rotate(occupied,best[2])+best[:2]
    cov = float(np.mean(map_coordinates(coverage,((q-lo)/step).T,order=0,mode='constant',cval=0)))
    match = float(np.mean(ds <= .25))
    margin = None if alt is None else float(alt[0]-cost)
    # These are development gates, not a calibrated confidence or authorization.
    gate = bool(match >= .90 and np.percentile(ds,90) <= .25 and cov >= .95 and margin is not None and margin >= .08)
    return {
        'status': 'GEOMETRY_CANDIDATE' if gate else 'GEOMETRY_UNCERTAIN',
        'source': str(path), 'aerial_stamp_ns': row['stamps_ns']['depth'],
        'aerial_obstacle_points': len(obs), 'slam_occupied_cells': len(occupied),
        'world_from_map': {'xy_m': best[:2].tolist(), 'yaw_deg': float(np.rad2deg(best[2]))},
        'median_nn_error_m': float(np.median(ds)), 'p90_nn_error_m': float(np.percentile(ds,90)),
        'within_025_fraction': match, 'occupied_coverage_fraction': cov,
        'spatial_subset_median_m': float(np.median(distances(best,occupied[~train]))),
        'objective': cost, 'alternative_cost_gap': margin,
        'distinct_alternative': None if alt is None else {'xy_m':alt[1][:2].tolist(),'yaw_deg':float(np.rad2deg(alt[1][2]))},
        'ground_truth_used': False, 'registration_validated':False,
        'localization_validated':False, 'motion_authorized':False,
        'limitations': ['offline prototype; uses simulated camera calibration and world-frame extrinsics',
            'flat floor z=0 and obstacle height >0.35 m assumptions',
            'nearest obstacle distance is not victim position accuracy',
            'spatial subset is not independent of coarse search',
            'search and ambiguity gate are heuristic; repeated geometry can cause false matches',
            'no live TF, no navigation or movement, no independent world validation']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture', required=True, type=Path, help='Evidence ZIP or capture directory')
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    report = run(args.capture)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report,indent=2,allow_nan=False))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
