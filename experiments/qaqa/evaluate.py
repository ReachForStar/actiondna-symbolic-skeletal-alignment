import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import config
from experiments.aqa.evaluation import calibrate
from experiments.cross_scene.statistics import cluster_interval


def main() -> None:
    parser = argparse.ArgumentParser(description='以固定双专家均分评价QAQA，不导出相关系数')
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--research', type=Path,
                       default=config.PROJECT_ROOT / 'experiments/aqa/results/2026-11-25-ablation-research')
    parser.add_argument('--predictions', type=Path,
                       default=config.PROJECT_ROOT / 'experiments/aqa/results/2026-11-25-ablation-predictions/scores.csv')
    parser.add_argument('--comparison', type=Path,
                       default=config.PROJECT_ROOT / 'experiments/aqa/results/two-expert-score-comparison-previous-rule/expert-actiondna-comparison.csv')
    args = parser.parse_args()
    research = args.research
    consensus_path = research / 'consensus-overall.csv'
    consensus = pd.read_csv(consensus_path)
    scores = pd.read_csv(args.scores)
    actiondna = pd.read_csv(args.predictions)
    scores = pd.concat([scores, actiondna[actiondna.method.eq('ActionDNA')]], ignore_index=True)
    rows, raw_rows, action_rows, pairs, mappings = [], [], [], [], []
    for method, group in scores.groupby('method'):
        frame = group.merge(consensus[['sample_id', 'expert_score']], on='sample_id', validate='one_to_one')
        train = frame[frame.split.eq('train')]
        test = frame[frame.split.eq('test')]
        if len(train) != 66 or len(test) != 23:
            raise ValueError(f'{method}专家样本集合不完整：训练{len(train)}、测试{len(test)}')
        prediction, mapping = calibrate(
            train.score.to_numpy(), train.expert_score.to_numpy(), test.score.to_numpy(), 'numeric'
        )
        errors = prediction - test.expert_score.to_numpy()
        raw_errors = test.score.to_numpy() - test.expert_score.to_numpy()
        raw_rows.append({
            'method': method, 'n_test': len(test),
            'mae': float(np.abs(raw_errors).mean()),
            'rmse': float(np.sqrt(np.mean(raw_errors ** 2))),
        })
        low, high = cluster_interval(np.abs(errors), test.person_id.to_numpy(), 2000, 42)
        rows.append({
            'method': method, 'n_train': len(train), 'n_test': len(test),
            'mae': float(np.mean(np.abs(errors))), 'rmse': float(np.sqrt(np.mean(errors ** 2))),
            'mae_low': low, 'mae_high': high,
        })
        # 各式分组为描述性统计；每式测试仅1至4段，八式等权汇总不因此偏估计。
        per_action = test.assign(error=np.abs(errors), squared=errors ** 2).groupby('action_idx')
        action_rows.extend({
            'method': method, 'action': int(action), 'n': len(part),
            'mae': float(part.error.mean()), 'rmse': float(np.sqrt(part.squared.mean())),
        } for action, part in per_action)
        grouped = [row for row in action_rows if row['method'] == method]
        action_rows.append({
            'method': method, 'action': 'macro8', 'n': len(test),
            'mae': float(np.mean([row['mae'] for row in grouped])),
            'rmse': float(np.mean([row['rmse'] for row in grouped])),
        })
        mappings.append({'method': method, **mapping})
        pairs.extend({
            'sample_id': row.sample_id, 'person_id': row.person_id, 'action_idx': row.action_idx,
            'method': method, 'expert_score': row.expert_score,
            'raw_score': row.score, 'prediction': float(value),
        } for row, value in zip(test.itertuples(), prediction))
    args.output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(args.output / 'metrics.csv', index=False, lineterminator='\r\n')
    pd.DataFrame(action_rows).to_csv(args.output / 'metrics-by-action.csv', index=False, lineterminator='\r\n')
    pd.DataFrame(raw_rows).to_csv(args.output / 'raw-test-metrics.csv', index=False, lineterminator='\r\n')
    pd.DataFrame(pairs).to_csv(args.output / 'pairs.csv', index=False, lineterminator='\r\n')
    pd.DataFrame(mappings).to_csv(args.output / 'calibration.csv', index=False, lineterminator='\r\n')
    comparison = pd.read_csv(args.comparison)
    totals = scores[scores.method.eq('ActionDNA')].set_index('sample_id').score
    if not np.allclose(comparison['ActionDNA原始评分'], comparison['样本编号'].map(totals).to_numpy(), atol=1e-9):
        raise ValueError('96段对照表的ActionDNA原始总分与当前预测不一致')
    for method, label in [
        ('DTW', 'DTW原始评分'),
        ('QAQA', 'QAQA原始评分'), ('QAQA-author-code', 'QAQA作者固定阈值评分')
    ]:
        values = scores[scores.method.eq(method)].set_index('sample_id').score
        comparison[label] = comparison['样本编号'].map(values)
    if len(comparison) != 96 or comparison.isna().to_numpy().any():
        raise ValueError('96段专家逐视频对照不完整')
    comparison.to_csv(args.output / 'expert-score-comparison.csv', index=False, encoding='utf-8-sig', lineterminator='\r\n')
    paired = pd.DataFrame(pairs).pivot(index=['sample_id', 'person_id'], columns='method', values=['prediction', 'expert_score'])
    differences = []
    for method in ['DTW', 'QAQA', 'QAQA-author-code']:
        difference = (
            (paired['prediction'][method] - paired['expert_score'][method]).abs()
            - (paired['prediction']['ActionDNA'] - paired['expert_score']['ActionDNA']).abs()
        )
        low, high = cluster_interval(difference.to_numpy(), paired.index.get_level_values('person_id').to_numpy(), 2000, 42)
        differences.append({'method': method, 'mae_minus_actiondna': float(difference.mean()), 'ci_low': low, 'ci_high': high})
    pd.DataFrame(differences).to_csv(args.output / 'paired-mae-differences.csv', index=False, lineterminator='\r\n')
    protocol = {
        'expert_input': 'data/expert-ratings/expert-ratings-dbb60c24-two-expert-consensus.csv',
        'expert_protocol': '两人均值不变，仅66条训练拟合非负线性标定，23条测试；7条验证不选参',
        'metrics': ['MAE', 'RMSE', 'MAE执行者整簇95%区间', '各式分组与八式等权汇总'],
        'research_input': str(research.relative_to(config.PROJECT_ROOT)),
        'predictions_input': str(args.predictions.relative_to(config.PROJECT_ROOT)),
        'qaqa_score_input_sha256': hashlib.sha256(args.scores.read_bytes()).hexdigest(),
        'consensus_sha256': hashlib.sha256(consensus_path.read_bytes()).hexdigest(),
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (args.output / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + '\n')
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
