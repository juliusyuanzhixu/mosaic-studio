# MosAIc Studio

_Created by Yuanzhi "Julius" Xu, MD_


一个基于 Streamlit + Pillow + OpenCV + NumPy 的 Web 应用，允许你：

- 上传一张主图，或选择纯色背景画布
- 在主图上叠加自定义文本（内容、字号、颜色、位置/对齐）
- 上传多张源图像作为"瓦片"
- 通过欧几里得距离匹配平均 RGB，将主图渲染成照片马赛克
- 使用 Alpha 混合增强最终清晰度
- 以高质量 PNG/JPEG 格式下载结果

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

1. **主图与文本** (侧边栏 → 主图与文本)：上传主图，或设置纯色画布尺寸与颜色；输入文本、调整字号/颜色/位置。
2. **源瓦片库** (侧边栏 → 源瓦片库)：批量上传源图像并设定瓦片像素大小。上传后会自动做中心正方形裁剪并预计算平均颜色。
3. **马赛克设置** (侧边栏 → 马赛克设置)：设定网格宽度（横向瓦片数量）和 Alpha 混合强度。
4. 点击 **"生成照片马赛克"**，等待完成后在主区域预览，并通过 **下载** 按钮保存为 PNG 或 JPEG。

## 建议

- 瓦片库越大、颜色分布越广，效果越好（建议 100 张以上）。
- 若希望文本字号可调，请上传一个 `.ttf` / `.otf` 字体文件（PIL 默认字体不支持缩放）。
- 高分辨率输出：`最终尺寸 = 网格宽度 × 瓦片大小`。请酌情选择以控制内存与生成时间。
