"""图文检索网页应用（FastAPI + Uvicorn）。

运行：python -B app.py，然后用浏览器打开 http://127.0.0.1:8000
输入一句话找图片，或上传一张图片找标题，页面下方用条形图显示十条记录的分数。
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')

import json
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from clip import CLIP

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / 'demo_data'
STATIC = ROOT / 'static'
STATIC.mkdir(exist_ok=True)

# 十条演示记录：图片路径、说明、标题都在 cases.json 里
info = json.loads((DEMO / 'cases.json').read_text(encoding='utf-8'))
GALLERY = info['gallery']

model = CLIP()

# 图像特征和文本特征各算一次，存到 gallery_features.npz，下次直接读
CACHE = ROOT / 'gallery_features.npz'
if CACHE.exists():
    data = np.load(CACHE)
    image_features = data['image_features']
    text_features = data['text_features']
else:
    image_features = np.concatenate([model.encode_image(DEMO / row['image']) for row in GALLERY])
    text_features = model.encode_text([row['caption'] + ' ' + row['headline'] for row in GALLERY])
    np.savez(CACHE, image_features=image_features, text_features=text_features)

HEAD = '''<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>图文检索</title>
<style>
body { font-family: "Microsoft YaHei", sans-serif; margin: 30px auto; width: 820px; color: #222; }
h1 { font-size: 22px; }
input[type=text] { width: 360px; padding: 6px; }
button { padding: 6px 14px; }
.row { display: flex; margin: 12px 0; }
.row img { width: 150px; height: 100px; object-fit: cover; margin-right: 12px; }
.info { font-size: 14px; line-height: 1.7; }
.small { color: #666; font-size: 12px; }
.chart { width: 760px; margin-top: 12px; }
hr { border: none; border-top: 1px solid #ddd; margin: 16px 0; }
</style>
</head>
<body>
<h1>图文检索（NumPy OpenCLIP ViT-B/32）</h1>
<form action="/search" method="get">
  <input type="text" name="q" placeholder="输入一句话，例如 a panda">
  <button type="submit">文搜图</button>
</form>
<form action="/search_image" method="post" enctype="multipart/form-data" style="margin-top:8px">
  <input type="file" name="file">
  <button type="submit">图搜文</button>
</form>
<hr>
'''

TAIL = '</body></html>'

app = FastAPI()


def show_rows(order, scores):
    """把前三名拼成 HTML。"""
    html = ''
    for rank, i in enumerate(order, 1):
        row = GALLERY[i]
        html += '<div class="row">'
        html += '<img src="/images/' + Path(row['image']).name + '">'
        html += '<div class="info">'
        html += '<b>第 ' + str(rank) + ' 名，分数 %.3f</b><br>' % scores[i]
        html += row['headline'] + '<br>'
        html += row['caption'] + '<br>'
        html += '<span class="small">' + row['url'] + '</span>'
        html += '</div></div>'
    return html


def draw_chart(scores, name):
    """画十条记录的分数条形图，最高分标红，保存到 static/chart.png。"""
    x = []
    colors = []
    best = int(np.argmax(scores))
    for i in range(len(scores)):
        x.append(str(i + 1))
        if i == best:
            colors.append('red')
        else:
            colors.append('steelblue')
    plt.figure(figsize=(8, 3.6))
    plt.bar(x, scores, color=colors)
    plt.xlabel('gallery id')
    plt.ylabel('cosine similarity')
    plt.title('score chart, ' + name)
    plt.tight_layout()
    plt.savefig(STATIC / 'chart.png')
    plt.close()


@app.get('/', response_class=HTMLResponse)
def index():
    return HTMLResponse(HEAD + '输入文字查图片，或上传图片查标题。' + TAIL)


@app.get('/search', response_class=HTMLResponse)
def search(q: str = ''):
    q = q.strip()
    if q == '':
        return HTMLResponse(HEAD + '请输入要查询的文字。' + TAIL)
    query_feature = model.encode_text([q])
    scores = model.similarity(image_features, query_feature)[:, 0]
    order = model.rank(scores)[:3]
    draw_chart(scores, 'text query')
    html = HEAD + '<h3>查询：' + q + '</h3>'
    html += show_rows(order, scores)
    html += '<img class="chart" src="/static/chart.png?t=' + str(time.time()) + '">'
    return HTMLResponse(html + TAIL)


@app.post('/search_image', response_class=HTMLResponse)
async def search_image(file: UploadFile = File(...)):
    content = await file.read()
    upload = STATIC / 'upload.jpg'
    upload.write_bytes(content)
    feature = model.encode_image(upload)
    scores = model.similarity(feature, text_features)[0]
    order = model.rank(scores)[:3]
    draw_chart(scores, 'image query')
    html = HEAD + '<h3>上传的图片</h3><img src="/static/upload.jpg" width="160">'
    html += show_rows(order, scores)
    html += '<img class="chart" src="/static/chart.png?t=' + str(time.time()) + '">'
    return HTMLResponse(html + TAIL)


@app.get('/images/{name}')
def image(name: str):
    return FileResponse(DEMO / 'images' / name)


app.mount('/static', StaticFiles(directory=STATIC), name='static')


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8000)
