"""核对已保存的姿态、指尖投影、棒面距离与仿真记录。默认只需 NumPy。"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
FILES = {'pose.npz', 'shaft.npz', 'replay.npz', 'marks.csv', 'depth.csv', 'pads.csv'}


def check(condition, context):
    if not condition:
        raise ValueError('核对失败，检查' + context)


def equal(x, y, context, tol=1e-7):
    np.testing.assert_allclose(x, y, rtol=0, atol=tol, err_msg=context, equal_nan=False)


def digest(path):
    with path.open('rb') as fp:
        h = hashlib.sha256()
        for part in iter(lambda: fp.read(1024 * 1024), b''):
            h.update(part)
        return h.hexdigest()


def integrity(report):
    manifest = ROOT / 'SHA256SUMS.txt'
    if manifest.is_file():
        listed = set()
        for line in manifest.read_text(encoding='utf-8-sig').splitlines():
            code, rel = line.split('  ', 1)
            path = (ROOT / rel).resolve()
            check(ROOT in path.parents and path not in listed and path.is_file(), '文件路径 ' + rel)
            check(re.fullmatch('[a-f0-9]{64}', code) and digest(path) == code, '文件内容 ' + rel)
            listed.add(path)
        required = {RESULTS / k for k in FILES} | {RESULTS / 'validation.json', ROOT / 'verify.py'}
        check(required <= listed, '校验清单是否完整')
        print('清单中的文件全部匹配。')
    else:
        print('未找到 SHA256SUMS.txt，仅核对结果目录和数据内容。')
    check(set(report['inputs']) == FILES, '结果文件列表')
    for name in FILES:
        check(digest(RESULTS / name) == report['inputs'][name], name)


def table(name):
    with (RESULTS / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def arrays(name):
    with np.load(RESULTS / name, allow_pickle=False) as npz:
        a = dict(npz)
    for k, x in a.items():
        if x.dtype.kind == 'U':
            check(k in {'names', 'hand_names'}, k)
        else:
            check(x.dtype.kind in 'biuf' and np.isfinite(x).all(), k)
    return a


def tracks(p, shaft, spec):
    n = len(p['index'])
    check(n == 4509 and p['J'].shape == (n, 22, 3) and p['hands'].shape == (n, 2, 21, 3), '关节维度')
    equal(p['index'], np.arange(n), '帧号')
    equal(p['ts_sec'], np.arange(n) / spec['fps'], '采样时间')
    equal(p['hands'][:, :, 0], p['J'][:, [8, 12]], '手腕与身体的连接')
    fingers = p['hands'][:, :, 1:].reshape(n, 2, 5, 4, 3)
    lengths = 1000 * np.linalg.norm(np.diff(fingers, axis=3), axis=-1)
    equal(lengths, np.broadcast_to(p['lengths_mm'], lengths.shape), '指节长度', tol=1e-6)
    frames = np.arange(spec['first_frame'], spec['last_frame'] + 1)
    equal(shaft['frames'], frames, '木棒对应帧')
    equal(np.flatnonzero(p['pinch']), frames, '捏棒时段')
    check(not (p['pinch'] & p['transition']).any(), '过渡时段')
    check(np.all(shaft['radius'] > 0), '木棒半径')
    print(f'姿态共 {n} 帧。已核对采样时间、双腕连接、指节长度与捏棒时段。')


def image_check(p, frames, references, recording):
    if recording:
        os.environ['DATASET'] = str(recording.resolve())
        sys.path.insert(0, str(ROOT / 'source'))
        import stereo as st

    def camera(k, m):
        return (p['hands'][k, 1, m] - p['cam'][k]) @ p['R'][k]

    marks, depth = {}, {}
    for row in table('marks.csv'):
        k, eye, m = (int(row[t]) for t in ('frame', 'eye', 'landmark'))
        check(k in frames and eye in (0, 1) and m in (4, 8) and (k, eye, m) not in marks, '图像标记')
        xy = np.array([float(row['x']), float(row['y'])])
        pred = np.array([float(row['fit_x']), float(row['fit_y'])])
        discrepancy = np.linalg.norm(pred - xy)
        equal(discrepancy, float(row['error_px']), '像素距离')
        marks[k, eye, m] = (xy, discrepancy)
        if recording:
            projected = (st.project(camera(k, m), eye) + .5) * 2.5 - .5
            equal(projected, pred, '按原标定回投的指尖坐标')
    for row in table('depth.csv'):
        k, m = (int(row[t]) for t in ('frame', 'landmark'))
        check((k, m) not in depth and all((k, e, m) in marks for e in (0, 1)), '双眼配对')
        ref_z = float(row['reference_z_mm'])
        fit_z = 1000 * camera(k, m)[2]
        equal(fit_z, float(row['fit_z_mm']), '相机坐标深度')
        depth[k, m] = abs(fit_z - ref_z)
        equal(depth[k, m], float(row['error_mm']), '深度差')
        if recording:
            left, right = [(marks[k, e, m][0] + .5) / 2.5 - .5 for e in (0, 1)]
            equal(1000 * st.triangulate(left, right)[0][2], ref_z, '三角化参考深度')
    check(len(marks) == len(depth) * 2, '配对点数')
    for name, label in [('thumb', '拇指'), ('index', '食指')]:
        spec = references['digits'][name]
        m = spec['landmark']
        err = [v[1] for (_, _, digit), v in marks.items() if digit == m]
        dz = [v for (_, digit), v in depth.items() if digit == m]
        check(len(err) == spec['images'] and len(dz) == spec['paired_frames'], label + '样本量')
        equal([np.median(err), np.median(dz)], [spec['median_px'], spec['depth_median_mm']], label + '偏差')
        print(f'{label}与图像标记的偏差中位数为 {np.median(err):.2f} px，深度差中位数为 {np.median(dz):.2f} mm。')
    if recording:
        print('两眼回投和三角化结果均与标定重算值一致。')


def pad_check(frames, spec):
    rows = table('pads.csv')
    equal([int(row['frame']) for row in rows], frames, '指腹时段')
    check(sum(int(row['flips']) for row in rows) == spec['flips'], '翻转面数')
    for j, digit in enumerate(['thumb', 'index']):
        gap = np.array([float(row[digit + '_gap_mm']) for row in rows])
        area = np.array([float(row[digit + '_area20']) for row in rows])
        check(np.all((gap >= 0) & (gap <= spec['shell_mm'])) and np.all(area > 0), '指腹和棒面的间隔')
        equal(np.median(area), spec['area_median_mm2'][j], '贴近棒面的面积')
    print('指腹间隔和近棒面几何面积记录通过核对。')


def replay_check(shaft, replay, spec, fps):
    ref = spec['nominal']
    t = replay['time_s']
    equal(t, np.arange(ref['samples']) * spec['dt_s'], '仿真时间')
    equal(replay['source_frame'], shaft['frames'][0] + t * fps, '仿真对应帧')
    target = (replay['target_a'] + replay['target_b']) * .5
    centers = (shaft['a'] + shaft['b']) * .5
    for i in range(3):
        equal(target[:, i], np.interp(replay['source_frame'], shaft['frames'], centers[:, i]), '目标棒心轨迹')
    center = (replay['a'] + replay['b']) * .5
    delta = 1000 * np.linalg.norm(center - target, axis=1)
    equal(delta, replay['center_error_mm'], '木棒中心偏移')
    equal([np.median(delta), np.max(delta)], [ref['center_median_mm'], ref['center_max_mm']], '木棒偏移汇总')
    force = replay['normal_loads_n'][:, [2, 5]]
    equal(force, replay['force_n'], '指端法向力')
    oppose = -np.sum(replay['normal'][:, 0] * replay['normal'][:, 1], axis=1)
    equal(oppose, replay['opposition'], '两侧接触法向')
    valid = (force > 1e-6).all(axis=1) & (oppose >= .5)
    check(np.array_equal(valid, replay['opposed']) and valid.sum() == ref['opposed'], '相向接触采样')
    print(f'仿真棒心最大偏移 {np.max(delta):.2f} mm，相向接触采样 {valid.sum()} / {len(t)}。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', type=Path, help='可选。指定原始标定所在目录，按标定重算双眼投影，需 OpenCV 和 SciPy。')
    args = parser.parse_args()
    report = json.loads((RESULTS / 'validation.json').read_text(encoding='utf8'))
    integrity(report)
    pose, shaft = arrays('pose.npz'), arrays('shaft.npz')
    tracks(pose, shaft, report['pinch'])
    image_check(pose, shaft['frames'], report['reference'], args.recording)
    pad_check(shaft['frames'], report['skin'])
    replay_check(shaft, arrays('replay.npz'), report['simulation'], report['pinch']['fps'])
    print('核对完成。使用已保存的几何量和仿真轨迹，未重新拟合或运行物理引擎。')


if __name__ == '__main__':
    main()
