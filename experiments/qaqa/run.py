import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from experiments import config
from experiments.qaqa.scoring import Pose, anomaly_threshold, compare, features, outliers


def load_pose(path: Path) -> Pose:
    with np.load(path, allow_pickle=False) as data:
        points = data['keypoints']
        frames = data['frames']
        fps = float(data['fps'])
    if points.ndim != 3 or points.shape[1:] != (17, 3) or not np.isfinite(points).all():
        raise ValueError(f'需要真实H36M三维骨骼：{path}')
    if frames.shape != (len(points),) or fps <= 0:
        raise ValueError(f'帧号或帧率无效：{path}')
    return Pose(points, frames, fps)


def main() -> None:
    parser = argparse.ArgumentParser(description='QAQA作者代码及原文异常模块复现')
    parser.add_argument('--poses', type=Path, required=True)
    parser.add_argument('--coverage', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--minimum-samples', type=int, required=True)
    parser.add_argument('--radius', type=int, default=2)
    parser.add_argument('--sample-id')
    parser.add_argument('--wait-for-poses', action='store_true')
    args = parser.parse_args()
    if args.minimum_samples < 2 or args.radius < 1:
        raise ValueError('DBSCAN最小样本数至少为2；搜索半径至少为1')
    coverage = pd.read_csv(args.coverage)
    if 'rated' in coverage:
        coverage = coverage[coverage.rated | coverage.split.eq('test')]
    templates = {}
    for action in range(8):
        path = args.poses / f'standard_{action}.npz'
        while args.wait_for_poses and not path.with_suffix('.json').exists():
            time.sleep(1)
        if path.exists():
            pose = load_pose(path)
            templates[action] = (features(pose), outliers(pose, args.minimum_samples))
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    details = []
    for entry in coverage.itertuples():
        if args.sample_id and entry.sample_id != args.sample_id:
            continue
        path = args.poses / f'{entry.sample_id}.npz'
        while args.wait_for_poses and not path.with_suffix('.json').exists():
            time.sleep(1)
        if not path.exists():
            raise FileNotFoundError(f'缺少本次协议要求的三维骨骼：{path}')
        if entry.action_idx not in templates:
            raise ValueError(f'缺少同类参考：{entry.action_idx}')
        started = time.perf_counter()
        pose = load_pose(path)
        query = features(pose)
        query_count, query_epsilons = outliers(pose, args.minimum_samples)
        template, (template_count, template_epsilons) = templates[entry.action_idx]
        threshold = anomaly_threshold(template_count, query_count)
        for method, value in [('DTW', None), ('QAQA-author-code', None), ('QAQA', threshold)]:
            result = compare(query, template, args.radius, value, full_matrix=method == 'DTW')
            rows.append({
                'sample_id': entry.sample_id, 'person_id': entry.person_id,
                'action_idx': entry.action_idx, 'split': entry.split,
                'method': method, **result,
                'threshold': value if value is not None else (0.1 if len(query) < 150 else 0.2),
                'query_outliers': query_count, 'template_outliers': template_count,
                'frames': len(query), 'minimum_samples': args.minimum_samples,
            })
        details.append({
            'sample_id': entry.sample_id, 'template_epsilons': template_epsilons,
            'query_epsilons': query_epsilons,
            'pose_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        })
        per_sample = args.output / 'per-sample'
        per_sample.mkdir(exist_ok=True)
        (per_sample / f'{entry.sample_id}.json').write_text(
            json.dumps({'scores': rows[-3:], 'anomaly': details[-1]}, ensure_ascii=False, indent=2) + '\n'
        )
        print(f'{entry.sample_id}: t={threshold}, 分数={rows[-1]["score"]:.3f}, {time.perf_counter() - started:.2f}秒', flush=True)
    if not rows:
        raise ValueError('没有可评分的真实三维骨骼样本')
    pd.DataFrame(rows).to_csv(args.output / 'scores.csv', index=False, lineterminator='\r\n')
    (args.output / 'anomaly-details.json').write_text(json.dumps(details, ensure_ascii=False, indent=2) + '\n')
    protocol = {
        'author_commit': '013a25a1d3b899e53c7de1965f2fa6575b624737',
        'minimum_samples': args.minimum_samples,
        'minimum_samples_source': f'论文未给出数值；本次显式采用{args.minimum_samples}，库默认值为5，不按测试结果选择',
        'radius': args.radius,
        'radius_source': '作者fastdtw默认值2',
        'algorithm_policy': '有对应实现时优先作者代码；异常模块按论文式(1)-(5)补充；与原文的差异见README',
        'score_policy': '按论文式(14)对最终路径的作者帧评分取平均；阈值1按式(13)输出0',
        'zero_template_outliers': '两边数量相等取t=1；仅参考为0时按比值正无穷取t=0.1',
        'score_inputs': str(args.poses),
        'coverage_sha256': hashlib.sha256(args.coverage.read_bytes()).hexdigest(),
        'source_sha256': {
            str(path.relative_to(config.PROJECT_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((config.PROJECT_ROOT / 'experiments/qaqa').rglob('*.py'))
        },
    }
    (args.output / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
