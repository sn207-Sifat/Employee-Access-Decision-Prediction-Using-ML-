"""Regenerate the report's seven figures from experiment CSV results."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PURPLE = '#984ea3'
ORANGE = '#ff7f00'
GREEN = '#4daf4a'


def _style():
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'Tinos', 'Liberation Serif', 'DejaVu Serif'],
        'font.size': 29, 'axes.labelsize': 29, 'xtick.labelsize': 25,
        'ytick.labelsize': 25, 'legend.fontsize': 22,
        'axes.linewidth': 3, 'lines.linewidth': 5,
        'xtick.major.width': 3, 'ytick.major.width': 3,
        'xtick.major.size': 10, 'ytick.major.size': 10,
        'axes.edgecolor': 'black', 'axes.labelcolor': 'black',
        'xtick.color': 'black', 'ytick.color': 'black',
        'pdf.fonttype': 42,
    })


def _finish(ax, axis='y'):
    ax.set_axisbelow(True)
    ax.grid(which='major', axis=axis, linewidth=3, alpha=.35)
    for spine in ax.spines.values():
        spine.set_color('black')
        spine.set_linewidth(3)
    ax.tick_params(direction='out', pad=10)


def _save(fig, dest, name):
    fig.savefig(dest / (name + '.pdf'), bbox_inches='tight', pad_inches=.016)
    fig.savefig(dest / (name + '.jpg'), dpi=260, bbox_inches='tight', pad_inches=.016)
    plt.close(fig)


def _protocol(dest):
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.4)
    ax.axis('off')

    def node(x, y, w, h, label, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='square,pad=0',
                                    edgecolor='black', facecolor=color, linewidth=2))
        ax.text(x + w / 2, y + h / 2, label, fontsize=20,
                ha='center', va='center', color='black')

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                     mutation_scale=22, linewidth=2.4,
                                     color='black', shrinkA=0, shrinkB=2))

    node(3.15, 3.52, 3.7, .7, '32,769 labeled requests', '#edf4e8')
    node(.6, 2.11, 3.8, .65, 'Stratified 64/16/20 holdout', '#f1e5f1')
    node(5.6, 2.11, 3.8, .65, 'Three-fold stratified CV', '#fff0e3')
    arrow(5, 3.52, 2.5, 2.76)
    arrow(5, 3.52, 7.5, 2.76)
    node(.55, .85, 3.9, .67, 'Train + validation: model selection', '#f1e5f1')
    node(5.55, .85, 3.9, .67, 'Inner validation: tuning', '#fff0e3')
    arrow(2.5, 2.11, 2.5, 1.52)
    arrow(7.5, 2.11, 7.5, 1.52)
    ax.text(2.5, .32, 'Test: 6,554 requests', ha='center', fontsize=19)
    ax.text(7.5, .32, 'Outer tests: 32,769 total', ha='center', fontsize=19)
    arrow(2.5, .85, 2.5, .59)
    arrow(7.5, .85, 7.5, .59)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    _save(fig, dest, 'protocol')


def build_figures(source, output):
    """Source must contain holdout.csv, advanced.csv, review.csv,
    generalization.csv and shap.csv. Data may be archived or newly reproduced.
    """
    source = Path(source)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    def read(filename):
        path = source / f'{filename}.csv'
        if not path.is_file():
            raise FileNotFoundError(f'Missing figure data: {path}')
        return pd.read_csv(path, index_col=0)
    holdout = read('holdout')
    advanced = read('advanced')
    review = read('review')
    general = read('generalization')
    shap = read('shap')
    _style()
    _protocol(output)

    configurations = [
        ('Always approve', 'Majority'),
        ('Logistic Regression', 'Log. reg.'),
        ('XGBoost', 'XGBoost'),
        ('RF (raw + frequency)', 'Random forest'),
        ('CatBoost + frequency', 'CatBoost + freq.'),
        ('CatBoost + frequency + weights', 'Weighted CatBoost'),
    ]
    x = np.arange(len(configurations))
    fig, ax = plt.subplots(figsize=(10.8, 6.7))
    ax.bar(x - .17, [holdout.loc[k, 'Macro F1'] for k, _ in configurations], .34,
           color=PURPLE, label='Macro F1', zorder=3)
    ax.bar(x + .17, [holdout.loc[k, 'Denial F1'] for k, _ in configurations], .34,
           color=ORANGE, label='Denial F1', zorder=3)
    ax.set_xticks(x, [label for _, label in configurations], rotation=28, ha='right')
    ax.set_ylim(0, .88)
    ax.set_ylabel('F1 score')
    ax.legend(loc='upper left', framealpha=1, edgecolor='black', ncol=2)
    _finish(ax)
    fig.subplots_adjust(left=.09, right=.997, bottom=.27, top=.98)
    _save(fig, output, 'holdout_comparison')

    fig, ax = plt.subplots(figsize=(9, 5.9))
    for label, color in [
        ('Denial precision', PURPLE),
        ('Denial recall', ORANGE),
        ('Macro F1', GREEN),
    ]:
        # Read measured values rather than treating label text as the source of truth.
        key = {'Denial precision': 'Denial Precision',
               'Denial recall': 'Denial Recall',
               'Macro F1': 'Macro F1'}[label]
        a = holdout.loc['CatBoost + frequency', key]
        b = holdout.loc['CatBoost + frequency + weights', key]
        ax.plot([0, 1], [a, b], 'o-', color=color, label=label)
    ax.set_xticks([0, 1], ['Unweighted', 'Weighted'])
    ax.set_xlim(-.16, 1.16)
    ax.set_ylim(0, 1)
    ax.set_ylabel('Score')
    ax.legend(loc='lower center', framealpha=1, edgecolor='black')
    _finish(ax)
    fig.subplots_adjust(left=.16, right=.99, bottom=.16, top=.99)
    _save(fig, output, 'weighting_tradeoff')

    fig, ax = plt.subplots(figsize=(9.7, 6.1))
    names = ['relational', 'Optimized macro F1', 'Security-aware']
    ticks = ['Fixed threshold', 'Macro-F1 tuned', 'Error constrained']
    for key, color, label, marker in [
        ('Incorrect Approvals', PURPLE, 'Incorrect approvals', 'o'),
        ('Incorrect Denials', ORANGE, 'Incorrect denials', 's'),
    ]:
        ax.plot(np.arange(3), [advanced.loc[name, key] for name in names],
                marker + '-', color=color, label=label)
    ax.set_xticks(np.arange(3), ticks, rotation=15, ha='right')
    ax.set_ylim(0, 1700)
    ax.set_ylabel('Error count (3 folds)')
    ax.legend(loc='upper center', framealpha=1, edgecolor='black')
    _finish(ax)
    fig.subplots_adjust(left=.15, right=.99, bottom=.23, top=.99)
    _save(fig, output, 'optimization_errors')

    fig, ax = plt.subplots(figsize=(9.1, 5.8))
    rates = review['Review Rate'].astype(float).values * 100
    ax.plot(rates, review['Incorrect Approvals'].values, 'o-',
            color=PURPLE, label='Incorrect approvals')
    ax.plot(rates, review['Incorrect Denials'].values, 's-',
            color=ORANGE, label='Incorrect denials')
    ax.set_xlabel('Requests deferred for review (%)')
    ax.set_ylabel('Automatic-decision errors')
    ax.set_xlim(-1, 22)
    ax.set_ylim(0, 1570)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.legend(loc='upper right', framealpha=1, edgecolor='black')
    _finish(ax, 'both')
    fig.subplots_adjust(left=.16, right=.99, bottom=.19, top=.99)
    _save(fig, output, 'review_tradeoff')

    scenarios = [('Random split', 'Random'), ('Unseen resource', 'New resource'),
                 ('Unseen role-resource pair', 'New role-resource'),
                 ('Unseen manager', 'New manager')]
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(10.3, 6.3))
    ax.bar(x - .17, [general.loc[name, 'Macro F1'] for name, _ in scenarios],
           .34, color=PURPLE, label='Macro F1', zorder=3)
    ax.bar(x + .17, [general.loc[name, 'Denial Recall'] for name, _ in scenarios],
           .34, color=ORANGE, label='Denial recall', zorder=3)
    ax.set_xticks(x, [label for _, label in scenarios], rotation=19, ha='right')
    ax.set_ylim(0, .85)
    ax.set_ylabel('Score')
    ax.legend(loc='upper right', framealpha=1, edgecolor='black')
    _finish(ax)
    fig.subplots_adjust(left=.10, right=.99, bottom=.25, top=.99)
    _save(fig, output, 'generalization')

    names = ['RESOURCE_ROLE_DEPTNAME_count', 'MGR_ID', 'ROLE_TITLE',
             'ROLE_ROLLUP_2', 'ROLE_DEPTNAME', 'ROLE_FAMILY_DESC']
    ticks = ['Resource-dept. count', 'Manager ID', 'Role title',
             'Role subgroup', 'Department ID', 'Role family desc.']
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    y = np.arange(len(names))[::-1]
    ax.barh(y, [float(shap.loc[name, 'Mean absolute SHAP']) for name in names],
            color=[PURPLE, ORANGE, GREEN, PURPLE, ORANGE, GREEN], height=.7, zorder=3)
    ax.set_yticks(y, ticks)
    ax.set_xlabel('Mean absolute SHAP\n(log-odds)')
    ax.set_xlim(0, .55)
    _finish(ax, 'x')
    fig.subplots_adjust(left=.47, right=.99, bottom=.25, top=.99)
    _save(fig, output, 'shap_importance')
    print(f'Generated seven figures in {output}')
