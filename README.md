# 多模态图文检索：纯 NumPy 复现 OpenCLIP ViT-B/32

Python 程序设计课程期末项目（编码器练习 + 检索应用）。不依赖 PyTorch、不需要 GPU：
用 NumPy 从零实现 OpenCLIP ViT-B/32 的图像塔、文本塔、余弦相似度与对称对比损失，
并在此之上搭一个可以「文字找图片、图片找标题」的本地网页应用。

| 检查 | 结果 |
| --- | --- |
| 图像/文本向量 vs 教师 FP32 参考（`rtol=5e-4, atol=5e-5`） | PASS |
| 十组人工核对用例（文搜图 5 + 图搜文 5） | 10/10 PASS |
| 对称 CLIP 损失（十条记录） | `1.292e-05` |
| 检索 top-1（十条演示记录，文搜图 / 图搜文） | 100% / 100% |
| 对角余弦相似度（均值） | 0.743–0.812（0.782） |

![应用截图](report/figs/app.png)

## 完成的内容

学生包保留了 TODO-01 至 TODO-09 共 45 处步骤空位，全部按原注释的 Step 说明补全，
原有英文 Step 注释与给定代码均未改动：

| 练习 | 文件 / 方法 | 空位数 | 内容 |
| --- | --- | ---: | --- |
| TODO-01 | `image_encoder.py` / `ImageEncoder.patchify` | 3 | `[B,3,224,224] → [B,49,3072]` 分块与轴顺序 |
| TODO-02 | `image_encoder.py` / `MultiHeadAttention.split_heads` | 2 | `[B,L,D] → [B,H,L,64]` 多头拆分 |
| TODO-03 | `image_encoder.py` / `MultiHeadAttention.__call__` | 11 | Q/K/V 投影、缩放点积、softmax、输出投影 |
| TODO-04 | `image_encoder.py` / `TransformerBlock.__call__` | 8 | 两次 LayerNorm + 注意力/MLP + 两次残差 |
| TODO-05 | `image_encoder.py` / `ImageEncoder.embed` | 3 | patch 投影、CLS 前置、位置编码 |
| TODO-06 | `image_encoder.py` / `ImageEncoder.__call__` | 7 | 12 层前向、CLS 池化、投影与 L2 归一化 |
| TODO-07 | `text_encoder.py` / `TextEncoder.__call__` | 4 | 因果 12 层、首个 EOT 池化、文本投影 |
| TODO-08 | `clip.py` / `CLIP.similarity` | 1 | 归一化向量点积 `[N,512] @ [512,M]` |
| TODO-09 | `clip.py` / `CLIP.contrastive_loss` | 6 | 温度缩放、双向交叉熵、标量返回 |

在此之上新增：

- `app.py`：FastAPI 图文检索应用（文搜图 / 图搜文 / 十条画廊 / Matplotlib 评分条形图），
  特征缓存在 `cache/gallery.npz`，查询时只需编码查询本身。
- `make_figures.py`：生成报告中的流水线图、相似度热力图与检索示例，并打印上表指标。
- `report/report.tex`：深圳大学实验报告（Overleaf，XeLaTeX）。

## 目录结构

```
image_encoder.py     图像塔（ViT-B/32，12 层，宽度 768，12 头）
text_encoder.py      文本塔（12 层，宽度 512，8 头，因果注意力）
clip.py              预处理封装、similarity、contrastive_loss、rank
preprocess_image.py  OpenCLIP 最短边缩放 + 中心裁剪 + 均值方差归一化
preprocess_text.py   49,408 词表字节级 BPE（SOT 49406 / EOT 49407）
helpers.py           给定数值辅助（LayerNorm / GELU / causal_mask / unit_vector）
test.py              参考值检查 + 十案例检查 + 交互式检索
app.py               FastAPI 检索网页
make_figures.py      报告插图与指标
demo_data/           十条演示记录：cases.json、images/、data.csv、reference.npz
report/              实验报告 report.tex 与 figs/
docs/                原始学生包说明（README_student_pack.md）
cache/               首次运行自动生成的特征缓存（已被 .gitignore 忽略）
```

`openclip.npz`（613 MB 权重，超过 GitHub 100 MB 单文件上限）与原始 `data.csv`
（20,000 行，24 MB）**不在仓库中**：请从课程发放的 `project4-学生版.zip` 中取出
`openclip.npz` 放到本目录，其余文件保持原样即可运行。

## 复现步骤

```bash
# 1) 安装依赖（Python >= 3.9）
python -m pip install -r requirements.txt

# 2) 参考值与十案例检查，约 10 s，期望看到 10 行 PASS 与 10/10 curated examples
python -B test.py --check

# 3) 单条查询 / 导出 Top-1
python -B test.py --text "a panda"
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"

# 4) 启动网页应用 http://127.0.0.1:8000 （首次约 10 s 建立 cache/gallery.npz）
python -B app.py
python -B app.py --port 8123          # 换端口
python -B app.py --warmup             # 只重建特征缓存后退出

# 5) 重新生成报告插图与指标（写入 report/figs/）
python -B make_figures.py
```

`test.py --check` 的输出：

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2922595728106223e-05
T2I-01 .. T2I-05 PASS
I2T-01 .. I2T-05 PASS
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

## 网页应用

| 接口 | 说明 |
| --- | --- |
| `GET /` | 单页界面：搜索框、图片上传、结果卡片、评分条形图、十条画廊 |
| `GET /api/search?q=a panda&k=3` | 文搜图：返回 Top-k 记录 + 十条候选的评分图（base64 PNG） |
| `POST /api/search/image` | 图搜文：上传图片，返回最匹配的标题与评分图 |
| `GET /api/gallery` | 画廊列表 |
| `GET /images/{name}` | 演示图片文件 |

示例：`a panda` → 第 8 条 *In Chengdu, Finding Peace in Parks and Heat in Cuisine*，余弦 0.713。

## 设计要点

- 权重方向：注意力/MLP 的线性层在 OpenCLIP 中是 `[out,in]`，所以 `x @ W.T + b`；
  而 `visual.proj`、`text_projection` 已经是 `[in,out]`，直接 `x @ W` 不转置。
- Patch 化不用卷积：`reshape(B,3,7,32,7,32) → transpose(0,2,4,1,3,5) → reshape(B,49,3072)`，
  等价于 `kernel=32, stride=32, bias=None` 的卷积。
- 文本塔没有 padding mask：靠因果掩码保证位置 i 只看 0..i，再取**第一个 EOT（49407）**做池化。
- 数值稳定：softmax 先减行最大值再取指数；长度归一化把小于 `1e-12` 的范数钳到 `1e-12`。
- GELU 用 `math.erf` 精确实现（`0.5*x*(1+erf(x/sqrt(2)))`），与权重训练时一致；代价是
  Python 逐元素循环，成为纯 NumPy 前向的主要耗时来源（单图约 2.1 s）。

## 实验报告

`report/report.tex` 为深圳大学实验报告模板，正文为中文，封面个人信息留空。
在 Overleaf 新建项目并上传 `report/` 目录（保持 `figs/` 相对路径），编译器选 **XeLaTeX** 即可。
