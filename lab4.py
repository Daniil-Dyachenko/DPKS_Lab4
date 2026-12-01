from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
NAMES = ['Кільце', 'Зірка', 'Тор']
FILES = ['ring.csv', 'star.csv', 'torus.csv']
ZONES = [(1, 45), (46, 70), (71, 1000)]
METRICS = [(2, 'D', 'Діаметр системи'), (3, 'D_avg', 'Середній діаметр'),
           (4, 'S', 'Максимальний ступінь'), (6, 'C', 'Вартість системи'),
           (5, 'Q', 'Топологічний трафік')]
DATA = [np.loadtxt(ROOT / f, delimiter=',', skiprows=1) for f in FILES]

# Оформлення: однакові кольори та типи ліній для всіх рисунків.
COLORS = ['#63469a', '#b34e28', '#087f83']
MARKERS = ['D', 'o', '^']
LINES = ['-', '--', '-.']
ZONE_COLORS = ['#edf0f7', '#f9edd8', '#e7f2ef']
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10,
    'axes.labelcolor': '#29364b', 'axes.edgecolor': '#9ca7b5',
    'xtick.color': '#374151', 'ytick.color': '#374151',
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'savefig.facecolor': 'white', 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.titleweight': 'semibold',
})


def format_axis(ax, symbol, limit, detail=False):
    # Зони визначені за N, межі між цілими значеннями 45/46 і 70/71.
    for (lo, hi), color in zip(ZONES, ZONE_COLORS):
        ax.axvspan(lo - 0.5, hi + 0.5, color=color, alpha=0.8, zorder=0)
    for boundary in (45.5, 70.5):
        ax.axvline(boundary, color='#7a8492', ls=':', lw=1.1, zorder=1)
    ax.set_xlim(0, limit)
    ax.set_xlabel('Кількість процесорів N')
    ax.set_ylabel(r'$\overline{D}$' if symbol == 'D_avg' else symbol)
    ax.grid(axis='y', color='#b6bfca', alpha=.50, linewidth=.55)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=symbol in ('D','S','C')))
    if symbol == 'C':
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:,.0f}'.replace(',', ' ')))
    if symbol == 'Q':
        ax.axhline(1, color='#64748b', ls=':', lw=.9, zorder=1)
    if detail:
        for center, label in [(23, 'Зона 1'), (58, 'Зона 2'), (91, 'Зона 3')]:
            ax.text(center, .98, label, transform=ax.get_xaxis_transform(),
                    ha='center', va='top', fontsize=8, color='#344256',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=2))


def plot_metrics():
    handles = [Line2D([0], [0], color=c, marker=m, linestyle=ls, label=n,
                      linewidth=1.8, markersize=4)
               for n, c, m, ls in zip(NAMES, COLORS, MARKERS, LINES)]
    for col, symbol, title in METRICS:
        # Повний діапазон зверху, деталізація початкового масштабування знизу.
        fig, (ax, zoom) = plt.subplots(2, 1, figsize=(9.0, 5.5))
        fig.subplots_adjust(left=.105, right=.985, bottom=.105, top=.80, hspace=.55)
        fig.suptitle(title, x=.105, y=.98, ha='left', fontsize=17, fontweight='bold', color='#253349')
        fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.095,.93),
                   ncol=3, frameon=False, handlelength=2.8, columnspacing=2.1)
        for a, color, marker, line in zip(DATA, COLORS, MARKERS, LINES):
            style = dict(color=color, marker=marker, linestyle=line, lw=1.65,
                         markersize=3.5, markerfacecolor='white', markeredgewidth=1.0, zorder=3)
            ax.plot(a[:, 0], a[:, col], **style)
            small = a[a[:, 0] <= 112]
            zoom.plot(small[:, 0], small[:, col], **style)
        format_axis(ax, symbol, 1030)
        format_axis(zoom, symbol, 114, detail=True)
        ax.set_title('Повний діапазон експериментів', loc='left', fontsize=10)
        zoom.set_title('Деталізація: N ≤ 112', loc='left', fontsize=10)
        ax.set_ylim(0, max(a[:, col].max() for a in DATA)*1.13)
        # Додатковий простір над кривими для підписів зон.
        ylo, yhi = zoom.get_ylim()
        zoom.set_ylim(ylo, yhi + .20*(yhi-ylo))
        fig.savefig(ROOT / f'graph_{symbol}.png', dpi=250)
        plt.close(fig)


def calculate_scores():
    # Розрахункову частину залишено без зміни.
    scores = []
    with (ROOT / 'calculations.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f, delimiter=';')
        w.writerow(['Зона','Топологія','Кількість експериментів','D','D_avg','S','C','Q','Q скориговане','D норм.','D_avg норм.','S норм.','C норм.','Q норм.','Інтегральна оцінка'])
        for lo, hi in ZONES:
            subsets = [a[(a[:, 0] >= lo) & (a[:, 0] <= hi)] for a in DATA]
            assert all(len(a) for a in subsets)
            avg = np.array([a[:, [2,3,4,6,5]].mean(axis=0) for a in subsets])
            adjusted = avg.copy()
            adjusted[:, 4] = np.where(avg[:, 4] < 1, 2 - avg[:, 4], avg[:, 4])
            norm = adjusted / adjusted.min(axis=0)
            totals = norm.sum(axis=1)
            scores.append(totals)
            for i, name in enumerate(NAMES):
                w.writerow([f'{lo}–{hi}', name, len(subsets[i]), *[f'{x:.6f}' for x in avg[i]], f'{adjusted[i,4]:.6f}', *[f'{x:.6f}' for x in norm[i]], f'{totals[i]:.6f}'])
            print(f'Зона {lo}–{hi}:', dict(zip(NAMES, totals.round(4))))
    return np.array(scores)


def plot_scores(scores):
    # Стовпчики згруповані за зонами, кольори відповідають топологіям.
    fig, ax = plt.subplots(figsize=(8.5, 4.9))
    fig.subplots_adjust(left=.11, right=.98, bottom=.15, top=.78)
    fig.suptitle('Інтегральні оцінки топологій', x=.11, y=.97, ha='left',
                 fontsize=17, fontweight='bold', color='#253349')
    x = np.arange(len(ZONES))
    for i, (name, color, hatch) in enumerate(zip(NAMES, COLORS, ['', '//', '..'])):
        bars = ax.bar(x+(i-1)*.25, scores[:, i], width=.22, label=name,
                      color=color, edgecolor='white', linewidth=.7, hatch=hatch, zorder=3)
        ax.bar_label(bars, labels=[f'{v:.3f}'.replace('.', ',') for v in scores[:, i]],
                     padding=3, fontsize=9, color='#253349')
    ax.set_xticks(x, [f'Зона {i+1}\n{lo}–{hi}' for i,(lo,hi) in enumerate(ZONES)])
    ax.set_ylabel('Інтегральна оцінка')
    ax.set_xlabel('Кількість процесорів N')
    ax.axhline(5, color='#566579', linestyle=':', linewidth=1.5, label='Оптимум = 5', zorder=4)
    ax.set_ylim(0, np.max(scores)*1.16)
    ax.grid(axis='y', color='#b6bfca', alpha=.5, linewidth=.6)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(n) for n in NAMES + ['Оптимум = 5']]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc='upper left', bbox_to_anchor=(.10,.90), ncol=4, frameon=False,
               columnspacing=1.15, fontsize=9)
    fig.savefig(ROOT / 'histogram.png', dpi=250)
    plt.close(fig)


if __name__ == '__main__':
    plot_metrics()
    scores = calculate_scores()
    plot_scores(scores)
    print('Графіки та таблиця розрахунків збережені у:', ROOT)

