"""Build the figures and numbers used by the experiment report.

Everything is derived from the cached gallery features, so the script is cheap to
re-run: `python -B make_figures.py` writes PNGs into `report/figs/` and prints the
metrics that are quoted in the Results section.

    figs/pipeline.png    -- the two towers, the shape at every stage, the ranking
    figs/heatmap.png     -- 10x10 image/caption similarity matrix
    figs/retrieval.png   -- one text query with its top-3 photos and captions
"""
import json
import textwrap
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FIGS = ROOT / 'report' / 'figs'
DEMO = ROOT / 'demo_data'

INK, MUTED, ACCENT = '#141821', '#6b7280', '#c0392b'
IMAGE_TOWER, TEXT_TOWER, SHARED = '#0f766e', '#7c3aed', '#b45309'


def short(text, limit=64):
    text = ' '.join(text.split())
    return text if len(text) <= limit else text[:limit - 1] + '…'


def wrap(text, width):
    return '\n'.join(textwrap.wrap(' '.join(text.split()), width))


# --------------------------------------------------------------- figures
def pipeline(path):
    """Draw both towers, the shape at each stage and the shared embedding space."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, axes = plt.subplots(figsize=(10.4, 4.4))
    axes.set_xlim(0, 12)
    axes.set_ylim(0, 5)
    axes.axis('off')

    def box(x, y, w, h, title, body, color):
        axes.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.1',
                                      linewidth=1.0, edgecolor=color, facecolor=color + '10'))
        if title:
            axes.text(x + w / 2, y + h - 0.14, title, ha='center', va='top',
                      fontsize=8.0, color=INK, fontweight='bold')
        if body:
            axes.text(x + w / 2, y + h - 0.42, body, ha='center', va='top',
                      fontsize=6.5, color=MUTED, linespacing=1.5)

    def arrow(x1, y1, x2):
        axes.add_patch(FancyArrowPatch((x1, y1), (x2, y1), arrowstyle='-|>',
                                       mutation_scale=9, linewidth=0.9, color='#8b95a6'))

    # ---- image tower
    top = [
        ('image input', '[B,3,224,224]\nresize 224 + centre crop\n/255, mean/std'),
        ('patchify', 'reshape B,3,7,32,7,32\ntranspose -> B,7,7,3,32,32\n[B,49,3072]'),
        ('embed', 'patch.T, no bias\nprepend CLS, add position\n[B,50,768]'),
        ('12 x block', 'LN -> 12-head MHSA -> +x\nLN -> MLP -> +x\nbidirectional, [B,50,768]'),
        ('CLS -> 512-D', 'token 0, ln_post\nvisual.proj\nL2 normalise, [B,512]'),
    ]
    for index, (title, body) in enumerate(top):
        x = 0.1 + index * 2.42
        box(x, 3.0, 2.06, 1.7, title, body, IMAGE_TOWER)
        if index:
            arrow(x - 0.36, 3.85, x - 0.02)

    # ---- text tower
    bottom = [
        ('text input', 'byte-level BPE, 49408\nSOT 49406 ... EOT 49407\nPAD 0, [B,77]'),
        ('embed', 'token_embedding[ids]\n+ positional [77,512]\n[B,77,512]'),
        ('12 x block', 'causal = True\nquery i sees keys 0..i\nscores[...,i,i+1:] = -1e9'),
        ('EOT pooling', 'first EOT per row\nln_final, then text_proj\nL2 normalise, [B,512]'),
    ]
    for index, (title, body) in enumerate(bottom):
        x = 0.1 + index * 3.05
        box(x, 0.9, 2.6, 1.7, title, body, TEXT_TOWER)
        if index:
            arrow(x - 0.45, 1.75, x - 0.02)

    # ---- shared space
    box(0.1, 0.05, 11.85, 0.62, '', '', SHARED)
    axes.text(6.02, 0.36, 'shared 512-D space:   cosine = unit_image @ unit_text.T   ->   rank scores',
              ha='center', va='center', fontsize=8, color=SHARED, fontweight='bold')

    fig.text(0.03, 0.965, 'NumPy OpenCLIP ViT-B/32: two towers, one contrastive space',
             fontsize=11.5, color=INK, fontweight='bold')
    fig.text(0.03, 0.925, 'all 45 assignment steps filled; every shape below is asserted by test.py --check',
             fontsize=8, color=MUTED)
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def heatmap(path, images, texts, rows):
    """Ten-by-ten cosine matrix; the diagonal is the true image/caption pairs."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    matrix = images @ texts.T
    fig, axes = plt.subplots(figsize=(6.4, 5.2))
    mesh = axes.imshow(matrix, cmap='RdYlBu_r', vmin=0.42, vmax=0.82)
    axes.set_xticks(range(len(rows)))
    axes.set_yticks(range(len(rows)))
    axes.set_xticklabels([str(i + 1) for i in range(len(rows))], fontsize=8)
    axes.set_yticklabels([f'{i + 1}. {short(row["headline"], 24)}' for i, row in enumerate(rows)],
                         fontsize=6.5)
    axes.set_xlabel('caption index', fontsize=8)
    axes.set_ylabel('photo index', fontsize=8)
    for i in range(len(rows)):
        for j in range(len(rows)):
            axes.text(j, i, f'{matrix[i, j]:.2f}', ha='center', va='center', fontsize=5.6,
                      color='white' if matrix[i, j] > 0.72 else INK)
        axes.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor='#111827', lw=1.1))
    fig.colorbar(mesh, ax=axes, fraction=0.045, pad=0.02).set_label('cosine similarity', fontsize=7)
    axes.set_title('photo (row) vs caption (column): the diagonal wins every row and column',
                   fontsize=8.5, loc='left')
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def retrieval(path, query, scores, rows, top_k=3):
    """Query text on the left, the three best photos with their captions."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image

    order = np.argsort(-scores)[:top_k]
    fig = plt.figure(figsize=(9.8, 3.9))
    grid = fig.add_gridspec(1, top_k + 1, width_ratios=[1.12, 1, 1, 1], wspace=0.1)
    fig.subplots_adjust(bottom=0.32, top=0.88, left=0.015, right=0.985)

    panel = fig.add_subplot(grid[0, 0])
    panel.axis('off')
    panel.text(0.0, 0.88, 'text query', fontsize=7.6, color=MUTED, transform=panel.transAxes)
    panel.text(0.0, 0.75, f'“{query}”', fontsize=11, color=INK, fontweight='bold',
               transform=panel.transAxes)
    for offset, line in zip((0.58, 0.47, 0.36),
                            ('encode_text -> [1,512]', 'scores = units @ q.T', 'rank(scores)[:3]')):
        panel.text(0.0, offset, line, fontsize=7.0, color=MUTED, transform=panel.transAxes,
                   family='monospace')
    panel.text(0.0, 0.20, f'top-1 cosine = {scores[order[0]]:.3f}', fontsize=8.6, color=ACCENT,
               transform=panel.transAxes, fontweight='bold')

    for position, index in enumerate(order, start=1):
        axis = fig.add_subplot(grid[0, position])
        axis.imshow(Image.open(DEMO / rows[int(index)]['image']).convert('RGB'))
        axis.set_aspect('auto')
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(f'#{position}   cosine {scores[index]:.3f}', fontsize=8.2, loc='left',
                       color=INK)
        axis.set_xlabel(wrap(short(rows[int(index)]['caption'], 104), 36) + '\n' +
                        wrap(short(rows[int(index)]['headline'], 60), 36),
                        fontsize=6.1, color=MUTED, labelpad=5, loc='left')

    fig.suptitle('Text-to-image retrieval on the ten-row gallery', fontsize=10.5,
                 x=0.012, ha='left', y=0.99)
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / 'cache' / 'gallery.npz', allow_pickle=False) as data:
        images = data['image_features']
        texts = data['text_features']
    rows = json.loads((DEMO / 'cases.json').read_text(encoding='utf-8'))['gallery']

    from clip import CLIP
    model = CLIP()

    # ---- retrieval quality on the ten curated rows
    matrix = images @ texts.T
    t2i = (matrix.argmax(axis=1) == np.arange(len(rows))).mean()
    i2t = (matrix.argmax(axis=0) == np.arange(len(rows))).mean()
    diagonal = np.diag(matrix)
    off = matrix[~np.eye(len(rows), dtype=bool)]
    print(f'T2I top-1 {t2i:.0%}   I2T top-1 {i2t:.0%}')
    print(f'cosine  diagonal {diagonal.min():.3f}..{diagonal.max():.3f} (mean {diagonal.mean():.3f})')
    print(f'        off-diagonal max {off.max():.3f} (mean {off.mean():.3f})')
    print(f'symmetric CLIP loss {model.contrastive_loss(images, texts):.6f}')

    # ---- latency of one query and of the whole gallery
    start = time.perf_counter()
    model.encode_image(DEMO / rows[7]['image'])
    print(f'encode_image (B=1)   {time.perf_counter() - start:.2f} s')
    start = time.perf_counter()
    model.encode_text(['a panda'])
    print(f'encode_text  (B=1)   {time.perf_counter() - start:.2f} s')
    start = time.perf_counter()
    np.concatenate([model.encode_image(DEMO / row['image']) for row in rows])
    print(f'encode_image (B=10)  {time.perf_counter() - start:.2f} s')

    # ---- figures
    query = 'a panda'
    scores = model.similarity(images, model.encode_text([query]))[:, 0]
    pipeline(FIGS / 'pipeline.png')
    heatmap(FIGS / 'heatmap.png', images, texts, rows)
    retrieval(FIGS / 'retrieval.png', query, scores, rows, top_k=3)
    print('figures written to', FIGS.relative_to(ROOT))


if __name__ == '__main__':
    main()
