"""Command-line entry point for all experiments in the IEEE report."""
import argparse
from pathlib import Path

from src.data import load_requests, remove_redundant_code
from src.holdout import run_holdout
from src.advanced import run_advanced
from src.generalization import run_generalization
from src.plots import build_figures


def main():
    parser = argparse.ArgumentParser(
        description='Employee access-decision experiments (ACTION: 0=denied, 1=approved).',
    )
    parser.add_argument('experiment', choices=['all', 'holdout', 'advanced',
                                                'generalization', 'figures'])
    parser.add_argument('--data', default=None,
                        help='Path to original Amazon Employee Access train.csv; '
                             'if omitted, try data/train.csv then CatBoost download.')
    parser.add_argument('--output', default='results/reproduced',
                        help='Where to save new experiment outputs.')
    parser.add_argument('--reference', action='store_true',
                        help='For figures: use archived results/reference CSVs, not new results.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = root / args.output

    if args.experiment == 'figures':
        source = root / 'results/reference' if args.reference else output / 'figure_data'
        build_figures(source, output / 'figures')
        return

    X, y = load_requests(args.data)
    print('Requests:', len(X), '| approved:', int((y == 1).sum()),
          '| denied:', int((y == 0).sum()))
    # Record the execution environment without modifying archived evidence.
    import json
    import platform
    from importlib.metadata import version
    output.mkdir(parents=True, exist_ok=True)
    environment = {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'packages': {name: version(name) for name in [
            'numpy', 'pandas', 'scikit-learn', 'catboost', 'xgboost',
            'matplotlib', 'joblib',
        ]},
        'dataset_records': int(len(X)),
        'historical_denials': int((y == 0).sum()),
        'historical_approvals': int((y == 1).sum()),
        'holdout_seed': 42,
        'outer_fold_seed': 2027,
    }
    (output / 'environment.json').write_text(json.dumps(environment, indent=2) + '\n')
    columns = None
    if args.experiment in {'all', 'holdout'}:
        columns = run_holdout(X, y, output / 'holdout')
    else:
        # The original study selects this redundancy rule on the 64/16/20 holdout training partition.
        from sklearn.model_selection import train_test_split
        dev, _, dev_y, _ = train_test_split(
            X, y, test_size=.20, stratify=y, random_state=42,
        )
        tr, _, _, _ = train_test_split(
            dev, dev_y, test_size=.20, stratify=dev_y, random_state=42,
        )
        columns = remove_redundant_code(tr)

    advanced_rows = None
    if args.experiment in {'all', 'advanced'}:
        advanced_rows = run_advanced(X, y, columns, output / 'advanced', explain=True)
    if args.experiment in {'all', 'generalization'}:
        if advanced_rows is None and args.experiment == 'generalization':
            # The report's random-split reference comes from the advanced study.
            print('Note: run `all` for full random-split comparison in generalization.csv.')
        run_generalization(X, y, columns, output / 'advanced', base_rows=advanced_rows)
    if args.experiment == 'all':
        # New experiments -> manuscript-compatible summary tables -> report figures.
        import shutil
        figdata = output / 'figure_data'
        figdata.mkdir(exist_ok=True)
        for source, name in [
            (output / 'holdout/test_metrics.csv', 'holdout'),
            (output / 'advanced/advanced_model_comparison.csv', 'advanced'),
            (output / 'advanced/review_budgets.csv', 'review'),
            (output / 'advanced/generalization.csv', 'generalization'),
            (output / 'advanced/shap_importance.csv', 'shap'),
        ]:
            shutil.copy2(source, figdata / f'{name}.csv')
        build_figures(figdata, output / 'figures')
    print('Completed:', args.experiment, '| output:', output)


if __name__ == '__main__':
    main()
