# 多模态图文检索（NumPy OpenCLIP ViT-B/32）

Python 程序设计期末项目。用 NumPy 把 OpenCLIP ViT-B/32 的图像编码、文本编码、相似度和对比损失写出来，并做了一个简单的图文检索网页：输入一句话找图片，或者上传一张图片找标题。

## 文件说明

- `image_encoder.py`：图像编码器，patchify、多头注意力、TransformerBlock 等
- `text_encoder.py`：文本编码器，因果注意力 + 取 EOT
- `clip.py`：相似度、对比损失、排序
- `preprocess_image.py` / `preprocess_text.py`：题目给的图像和文本预处理
- `test.py`：检查脚本（`--check` 跑参考值和 10 个用例，也可以直接查询）
- `app.py`：检索网页（FastAPI + Uvicorn + Matplotlib）
- `demo_data/`：十条演示记录（cases.json、图片、reference.npz）
- `report/`：实验报告 report.tex 和两张截图
- `helpers.py`：题目给的辅助函数

## 运行方法

```bash
# 1. 安装依赖（Python 3.9 以上）
python -m pip install -r requirements.txt

# 2. 把课程学生包里的 openclip.npz 放到本目录（613 MB，没有上传）
#    原始数据 data.csv 也不需要改

# 3. 检查：参考值和十个用例，大约 10 秒
python -B test.py --check

# 4. 命令行单条查询
python -B test.py --text "a panda"

# 5. 打开网页，浏览器访问 http://127.0.0.1:8000
python -B app.py
```

第一次运行 `app.py` 会先把十条图片和文本编码好，存到 `gallery_features.npz`（大约 10 秒），之后就快了。

## 运行结果

`python -B test.py --check` 的输出：

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2922595728106223e-05
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

网页输入 `a panda`：

- 第 1 名：In Chengdu, Finding Peace in Parks and Heat in Cuisine，分数 0.713
- 第 2 名：Using the Airbnb Model to Protect the Environment，分数 0.552
- 第 3 名：Weekend Auto Calendar: Pebble, Pebble Everywhere，分数 0.542

十条记录里，图片和自己说明的相似度平均 0.782，不是同一对的最多 0.679。

## 报告

`report/report.tex` 按深大实验报告模板写，封面个人信息留空。用 Overleaf 上传 `report/` 文件夹，编译器选 XeLaTeX 就能编译。
