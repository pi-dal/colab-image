# Colab Uncensored Qwen-Image-2.1 + Novel Storyboard Pipeline

100% Google Colab 云端执行的无安全过滤层 `Qwen-Image-2.1-Uncensored-Omni`（原生 `FP8` + `8-step Turbo`）与无审查 `Qwen3.8-27B-Abliterated` 小说自动拆镜锁脸插图流水线。**本地机器零算力、零模型缓存占用**，任务结束自动调用 `colab stop` 退卡止费。

## 快速使用

### 0. 启动云端交互式 Web 工作台（推荐：支持上传 EPUB / PDF / TXT 自主选章、文生图、图生图、预览与打包下载）
```bash
python3 ./serve_colab.py
```
启动后会自动在 Colab 云端拉起 GPU 并通过加密 SSH 隧道映射到本地 `http://127.0.0.1:7860`（零公网暴露，本机零算力占用）：
- **小说上传与选章生图**：拖拽上传 `.epub` / `.pdf` / `.txt`（自动兼容 UTF-8 与中文 GB18030），预览各章原文并自由勾选要生成的章节；默认由 **无审查 27B 导演 LLM 按章节篇幅与剧情节奏自动分配分镜页数**（可选标准节奏 / 条漫逐幕高密度 / 精选插画，或手动输入任意页数无 4 页上限），支持先拆镜改词/换参考脸再锁脸出图，或一键生成并下载 `.html` 阅读页与 `.zip` 全集。
- **文生图 (Text-to-Image)**：无安全过滤层提示词直出，支持 `8 步 Turbo` 与 `28 步精绘`、多比例及 1–4 张连抽，可一键将结果送入图生图。
- **图生图 (Image-to-Image)**：支持双参考图 `<image1>/<image2>` 语义锁脸换装换景，以及经典重绘幅度（`Denoise 0.10–1.00`）图生图对比迭代。
- 用完后随时执行 `python3 ./serve_colab.py --stop`（或在终端 `Ctrl+C`）立即销毁远端 Colab 实例停止计费。

### 1. 命令行单张文生图 / 参考图编辑（全程云端）
```bash
python3 ./run_colab.py prompt "A cinematic portrait in rainy neon night, 35mm film grain" --out-dir ./outputs/single
```
带最多 2 张参考图锁脸/改图（提示词中可用 `<image1>`、`<image2>` 指代）：
```bash
python3 ./run_colab.py prompt "Keep the exact person in <image1>, standing on a snowy rooftop at dusk" --ref ./person.png --out-dir ./outputs/edit
```

### 2. 喂入整本 `.txt` 小说 → 云端无审查 LLM 拆角色与分镜 → 定妆照锁脸批量生图 → 本地 HTML 插画阅读器
```bash
python3 ./run_colab.py novel ./sample_novel.txt --scenes-per-chapter 1 --out-dir ./outputs/sample_novel
```
产物自动回传至 `--out-dir`：
- `bible.json`：无审查导演模型提取的角色不可变骨相与服饰设定
- `anchors/*.png`：各主要角色的定妆锚点图
- `images/*.png`：基于 `<image1>/<image2>` 定妆照锁脸生成的各章节插图
- `storyboard.json`：完整去代词分镜脚本与耗时记录
- `illustrated_novel.html`：可直接用浏览器离线打开的沉浸式插画小说阅读页

### 3. 本地单元测试
```bash
uv run pytest
```

## License

本项目代码以 [Apache License 2.0](LICENSE) 开源。项目下载使用的第三方模型（如 Qwen-Image / Huihui ablated LLM）由其各自作者持有版权并受各自许可协议约束，请遵守相应模型的使用条款与当地法律法规。
