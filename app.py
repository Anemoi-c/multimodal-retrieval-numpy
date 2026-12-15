"""Final project: a small multimodal (text <-> image) search app.

The app has three layers:

1. Encoder layer -- the NumPy OpenCLIP towers completed in this project
   (`ImageEncoder`, `TextEncoder`).  No PyTorch, no GPU.
2. Gallery layer -- ten demo photos plus their captions are encoded once into
   512-dimensional unit vectors and cached in ``cache/gallery.npz`` so that
   starting the server again does not recompute 613 MB of weights.
3. Retrieval layer -- a text query is encoded with the text tower and compared
   with every image feature by a dot product (both sides are unit length, so the
   dot product is the cosine similarity).  Uploading a photo runs the same
   comparison in the other direction against the ten caption features.

Run:
    python -B app.py                 # serve on http://127.0.0.1:8000
    python -B app.py --port 8123     # other port
    python -B app.py --warmup        # only build/refresh the feature cache
"""
import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')

import argparse
import base64
import hashlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / 'demo_data'
CACHE = ROOT / 'cache' / 'gallery.npz'


def gallery_text(row):
    """The stored searchable text of one row: caption plus headline."""
    return row['caption'] + ' ' + row['headline']


def short(text, limit=78):
    """Trim a caption for chart labels and card titles."""
    text = ' '.join(text.split())
    return text if len(text) <= limit else text[:limit - 1] + '…'


class Gallery:
    """Ten demo rows, their cached features and the two retrieval directions."""

    def __init__(self, progress=print):
        data = json.loads((DEMO / 'cases.json').read_text(encoding='utf-8'))
        self.rows = data['gallery']
        self.image_features = None
        self.text_features = None
        self.signature = self.fingerprint()
        # The weights are only loaded when the cache is missing or stale.
        self._model = None
        if CACHE.is_file():
            self.load_cache(progress)
        if self.image_features is None:
            self.build_cache(progress)

    # ---------------------------------------------------------------- cache
    @property
    def model(self):
        """Lazily import and build the CLIP model (loads 613 MB of weights)."""
        if self._model is None:
            from clip import CLIP
            self._model = CLIP()
        return self._model

    def fingerprint(self):
        """Cheap identity of the demo data, so a stale cache is rebuilt."""
        digest = hashlib.sha256()
        digest.update((DEMO / 'cases.json').read_bytes())
        for row in self.rows:
            path = DEMO / row['image']
            digest.update(row['image'].encode('utf-8'))
            digest.update(str(path.stat().st_size).encode('ascii'))
        return digest.hexdigest()

    def load_cache(self, progress=print):
        """Read features and accept them only if the demo data is unchanged."""
        with np.load(CACHE, allow_pickle=False) as data:
            if str(data['signature']) != self.signature:
                progress('cache is stale, recomputing the gallery features')
                return
            self.image_features = data['image_features']
            self.text_features = data['text_features']
        progress(f'loaded {len(self.rows)} cached gallery rows from {CACHE.name}')

    def build_cache(self, progress=print):
        """Encode all ten images and all ten captions, then write the cache."""
        progress('encoding the ten demo images ...')
        images = [self.model.encode_image(DEMO / row['image']) for row in self.rows]
        self.image_features = np.concatenate(images)
        progress('encoding the ten demo captions ...')
        self.text_features = self.model.encode_text([gallery_text(row) for row in self.rows])
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE,
                 image_features=self.image_features,
                 text_features=self.text_features,
                 signature=self.signature)
        progress(f'wrote {CACHE.relative_to(ROOT)}')

    # ------------------------------------------------------------- retrieval
    def result(self, rank, index, score):
        """One ranked hit in the shape the web page expects."""
        row = self.rows[index]
        return dict(rank=rank + 1, score=round(float(score), 4),
                    article_id=row['article_id'],
                    image_url='/images/' + Path(row['image']).name,
                    caption=row['caption'], headline=row['headline'], url=row['url'],
                    label=short(row['caption']))

    def text_to_image(self, query, top_k=3):
        """Rank the ten photos against a text query."""
        features = self.model.encode_text([query])            # [1,512]
        scores = self.model.similarity(self.image_features, features)[:, 0]
        order = self.model.rank(scores)[:top_k]
        return [self.result(rank, int(index), scores[index])
                for rank, index in enumerate(order)], scores

    def image_to_text(self, path, top_k=3):
        """Rank the ten captions against an uploaded photo."""
        features = self.model.encode_image(path)             # [1,512]
        scores = self.model.similarity(features, self.text_features)[0]
        order = self.model.rank(scores)[:top_k]
        return [self.result(rank, int(index), scores[index])
                for rank, index in enumerate(order)], scores


def encode_png(figure):
    """Render a Matplotlib figure into a base64 PNG data URL."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format='png', dpi=150, bbox_inches='tight',
                   facecolor=figure.get_facecolor())
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


def score_chart(gallery, scores, title):
    """One bar per gallery row: the visual version of `row_id + score`."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    order = gallery.model.rank(scores)
    labels = [short(gallery.rows[int(i)]['headline'], 30) for i in order][::-1]
    values = [float(scores[int(i)]) for i in order][::-1]
    colors = ['#c0392b' if int(i) == int(order[0]) else '#b6bec9' for i in order][::-1]

    figure, axes = plt.subplots(figsize=(9.0, 2.7))
    figure.patch.set_facecolor('#ffffff')
    bars = axes.barh(range(len(values)), values, color=colors, height=0.66)
    axes.set_yticks(range(len(values)))
    axes.set_yticklabels(labels, fontsize=7.6)
    axes.set_xlabel('cosine similarity', fontsize=8.5)
    axes.set_title(title, fontsize=10, loc='left', color='#141821')
    axes.set_xlim(0, max(values) * 1.14)
    axes.tick_params(axis='x', labelsize=8)
    axes.grid(axis='x', color='#eceff4', linewidth=0.8)
    axes.set_axisbelow(True)
    for spine in ('top', 'right', 'left'):
        axes.spines[spine].set_visible(False)
    for bar, value in zip(bars, values):
        axes.text(bar.get_width() + max(values) * 0.015, bar.get_y() + bar.get_height() / 2,
                  f'{value:.3f}', va='center', fontsize=8)
    return encode_png(figure)


# --------------------------------------------------------------------- web
PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Multimodal Retrieval · NumPy OpenCLIP</title>
<style>
  :root { --ink:#141821; --muted:#6b7280; --line:#e6e8ef; --accent:#c0392b; }
  * { box-sizing: border-box; }
  body { margin:0; background:#f5f6fa; color:var(--ink);
         font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif; }
  .wrap { max-width:1080px; margin:0 auto; padding:30px 24px 46px; }
  header h1 { font-size:24px; margin:0 0 6px; letter-spacing:.2px; }
  header p { margin:0; color:var(--muted); font-size:12.5px; line-height:1.6; }
  .panel { background:#fff; border:1px solid var(--line); border-radius:14px;
           padding:16px 18px; margin-top:16px; box-shadow:0 1px 2px rgba(16,24,40,.04); }
  form { display:flex; gap:10px; align-items:center; }
  input[type=text] { flex:1; padding:11px 14px; font-size:14.5px; border-radius:10px;
                     border:1px solid var(--line); outline:none; }
  input[type=text]:focus { border-color:#b9c0cf; }
  button { padding:11px 20px; font-size:14px; border-radius:10px; border:0; cursor:pointer;
           background:var(--ink); color:#fff; white-space:nowrap; }
  button.ghost { background:#fff; color:var(--ink); border:1px solid var(--line); }
  button:disabled { opacity:.5; cursor:progress; }
  .hint { color:var(--muted); font-size:12px; margin-top:12px; }
  .chips span { display:inline-block; margin:0 6px 6px 0; padding:3px 10px; font-size:12px;
                border:1px solid var(--line); border-radius:999px; cursor:pointer; }
  .chips span:hover { border-color:#b9c0cf; }
  input[type=file] { font-size:12.5px; color:var(--muted); }
  .cards { display:grid; grid-template-columns:repeat(3,1fr); gap:14px; }
  @media (max-width:860px) { .cards { grid-template-columns:1fr; } }
  .card { border:1px solid var(--line); border-radius:12px; overflow:hidden; background:#fff; }
  .card .thumb { position:relative; }
  .card img { width:100%; height:158px; object-fit:cover; display:block; }
  .card .rank { position:absolute; top:8px; left:8px; font-size:12px; color:#fff;
                background:var(--accent); border-radius:6px; padding:2px 8px; }
  .card .score { position:absolute; bottom:8px; right:8px; font-size:11.5px; color:#fff;
                 background:rgba(20,24,33,.78); border-radius:6px; padding:2px 8px;
                 font-variant-numeric:tabular-nums; }
  .card .body { padding:10px 12px 12px; }
  .card h3 { font-size:13px; margin:0 0 5px; line-height:1.4; }
  .card p { font-size:11.5px; color:var(--muted); margin:0; line-height:1.5;
            display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden; }
  .section-title { font-size:13px; color:var(--muted); margin:0 0 12px; }
  #chart { width:100%; display:none; }
  .gallery { display:grid; grid-template-columns:repeat(5,1fr); gap:10px; }
  .gallery figure { margin:0; border:1px solid var(--line); border-radius:10px; overflow:hidden; }
  .gallery img { width:100%; height:92px; object-fit:cover; display:block; }
  .gallery figcaption { font-size:10.5px; color:var(--muted); padding:6px 8px; line-height:1.35; }
  .empty { color:var(--muted); font-size:13px; padding:8px 0; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>图文检索 · NumPy OpenCLIP ViT-B/32</h1>
    <p>文字找图片、图片找标题。两侧都由本项目的纯 NumPy 编码器算出 512 维单位向量，用余弦相似度排序。</p>
  </header>

  <div class="panel">
    <form id="text-form">
      <input id="q" type="text" placeholder="输入一句话，例如 a panda / a vintage car / ice cream shop">
      <button id="go" type="submit">文搜图</button>
    </form>
    <form id="image-form" style="margin-top:10px">
      <input id="file" type="file" accept="image/*">
      <button id="up" type="button" class="ghost">图搜文</button>
    </form>
    <div class="hint chips">试试：
      <span>a panda</span><span>a vintage car</span><span>ice cream shop</span><span>Michelangelo drawing</span>
    </div>
  </div>

  <div class="panel">
    <div class="section-title">最匹配的三条记录</div>
    <div id="results" class="cards"><div class="empty">还没有查询。输入文字或上传一张图片开始。</div></div>
  </div>

  <div class="panel">
    <div class="section-title">十条候选的相似度</div>
    <img id="chart" alt="score chart">
    <div id="chart-empty" class="empty">查询后这里显示十条候选的相似度条形图，最高分标红。</div>
  </div>

  <div class="panel">
    <div class="section-title">图库中的十条记录</div>
    <div id="gallery" class="gallery"></div>
  </div>
</div>

<script>
const results = document.getElementById('results');
const chart = document.getElementById('chart');
const chartEmpty = document.getElementById('chart-empty');
const go = document.getElementById('go');

function render(data) {
  results.innerHTML = data.results.map(r => `
    <div class="card">
      <div class="thumb"><img src="${r.image_url}" alt="">
        <span class="rank">#${r.rank}</span>
        <span class="score">${r.score.toFixed(3)}</span></div>
      <div class="body"><h3>${r.headline}</h3><p>${r.caption}</p></div>
    </div>`).join('');
  chart.src = data.chart;
  chart.style.display = 'block';
  chartEmpty.style.display = 'none';
}

async function search(text) {
  go.disabled = true;
  try {
    const response = await fetch('/api/search?q=' + encodeURIComponent(text) + '&k=3');
    render(await response.json());
  } finally { go.disabled = false; }
}

document.getElementById('text-form').addEventListener('submit', event => {
  event.preventDefault();
  const text = document.getElementById('q').value.trim();
  if (text) search(text);
});
document.querySelectorAll('.chips span').forEach(chip => chip.onclick = () => {
  document.getElementById('q').value = chip.textContent;
  search(chip.textContent);
});
document.getElementById('up').onclick = async () => {
  const file = document.getElementById('file').files[0];
  if (!file) return;
  const body = new FormData();
  body.append('file', file);
  go.disabled = true;
  try {
    const response = await fetch('/api/search/image', {method: 'POST', body});
    render(await response.json());
  } finally { go.disabled = false; }
};

fetch('/api/gallery').then(r => r.json()).then(data => {
  document.getElementById('gallery').innerHTML = data.rows.map(row => `
    <figure><img src="${row.image_url}" alt=""><figcaption>${row.headline}</figcaption></figure>
  `).join('');
});

// ?q=... makes a query shareable and lets the report screenshot a fixed state.
const initial = new URLSearchParams(location.search).get('q');
if (initial) {
  document.getElementById('q').value = initial;
  search(initial);
}
</script>
</body>
</html>
"""


def create_app(gallery):
    """Build the FastAPI application around an already-warm gallery."""
    from fastapi import FastAPI, File, UploadFile
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

    api = FastAPI(title='Multimodal Retrieval', docs_url='/docs')

    @api.get('/', response_class=HTMLResponse)
    def index():
        return PAGE

    @api.get('/api/gallery')
    def gallery_rows():
        return {'rows': [dict(headline=row['headline'], caption=row['caption'],
                              image_url='/images/' + Path(row['image']).name)
                         for row in gallery.rows]}

    @api.get('/api/search')
    def search_text(q: str, k: int = 3):
        """Text -> image. Returns ranked rows plus a chart of all ten scores."""
        if not q.strip():
            return JSONResponse({'detail': 'empty query'}, status_code=400)
        hits, scores = gallery.text_to_image(q, top_k=max(1, min(k, 10)))
        return {'kind': 'text', 'query': q, 'results': hits,
                'chart': score_chart(gallery, scores, f'text query: “{short(q, 46)}”')}

    @api.post('/api/search/image')
    async def search_image(file: UploadFile = File(...)):
        """Image -> text. The upload is written to a temporary file for Pillow."""
        payload = await file.read()
        with tempfile.NamedTemporaryFile(suffix='.img', delete=False) as handle:
            handle.write(payload)
            path = Path(handle.name)
        try:
            hits, scores = gallery.image_to_text(path, top_k=3)
        finally:
            path.unlink(missing_ok=True)
        return {'kind': 'image', 'query': file.filename, 'results': hits,
                'chart': score_chart(gallery, scores,
                                     'image query: “' + short(file.filename or '', 40) + '”')}

    @api.get('/images/{name}')
    def image(name: str):
        path = (DEMO / 'images' / name).resolve()
        if DEMO.resolve() not in path.parents or not path.is_file():
            return JSONResponse({'detail': 'not found'}, status_code=404)
        return FileResponse(path)

    return api


def main():
    parser = argparse.ArgumentParser(description='Multimodal retrieval web app')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--warmup', action='store_true', help='build the feature cache and exit')
    args = parser.parse_args()

    gallery = Gallery()
    if args.warmup:
        print('warm cache ready:', gallery.image_features.shape, gallery.text_features.shape)
        return
    import uvicorn
    uvicorn.run(create_app(gallery), host=args.host, port=args.port, log_level='warning')


if __name__ == '__main__':
    main()
