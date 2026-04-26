# MosAIc Studio

_Created by Yuanzhi "Julius" Xu, MD_


一个基于 Streamlit + Pillow + OpenCV + NumPy 的 Web 应用，允许你：

- 上传一张主图，或选择纯色背景画布
- 在主图上叠加自定义文本（内容、字号、颜色、位置/对齐）
- 上传多张源图像作为"瓦片"
- 通过欧几里得距离匹配平均 RGB，将主图渲染成照片马赛克
- 使用 Alpha 混合增强最终清晰度
- 以高质量 PNG/JPEG 格式下载结果
- 生成 5 秒 MP4 MOSAIC VIDEO：小图块动态翻转/位移后 zoom out 显示完整效果

## 安装

推荐使用 Python 3.10+ 和虚拟环境：

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 运行

```bash
streamlit run app.py
```

浏览器会自动打开 `http://localhost:8501`。

## 使用流程

应用顶部有两个模式：

- **Photo**：创建并下载静态照片马赛克。
- **Video**：基于已生成的照片马赛克创建 5 秒 MP4 动画。

### Photo 模式

1. **STEP 1: Master Image & Text**：上传主图，或设置纯色画布尺寸与颜色；输入文本、选择字体、调整字号/颜色/位置。
2. **STEP 2: Source Tile Library**：批量上传源图像并设定瓦片像素大小。上传后会自动做中心正方形裁剪并预计算平均颜色。
3. **STEP 3: Mosaic Settings**：设定网格宽度、Alpha 混合、多样性 Top-K、每张瓦片最大使用次数。
4. 点击 **Generate Photomosaic**，结果会直接在同一个 Photo 页面显示，并提供 PNG / JPEG 下载。

### Video 模式

1. 先在 **Photo** 模式生成一张 photomosaic。
2. 切换到 **Video** 标签页。
3. 设置 Duration / FPS / Video width。
4. 点击 **Generate MOSAIC VIDEO**，网页会生成 MP4 预览并提供下载。

## 建议

- 瓦片库越大、颜色分布越广，效果越好（建议 100 张以上）。
- 内置字体和系统字体都支持字号调整，也可以上传 `.ttf` / `.otf` 字体。
- 高分辨率输出：`最终尺寸 = 网格宽度 × 瓦片大小`。请酌情选择以控制内存与生成时间。
- MP4 视频会按 `Video width` 缩放后生成，建议 Streamlit Cloud 上使用 720-1280 px，以降低内存和编码时间。

## Streamlit Cloud 部署注意

- 入口文件：`app.py`
- 依赖文件：`requirements.txt`
- 免费部署适合公开展示；如涉及私人照片，建议本地运行或使用私有部署。
