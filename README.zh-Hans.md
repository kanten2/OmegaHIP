[English](README.md) · [日本語](README.ja.md) · **简体中文** · [繁體中文](README.zh-Hant.md) · [한국어](README.ko.md)<br>
[Español](README.es.md) · [Português (Brasil)](README.pt-BR.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [English (Australia)](README.en-AU.md)

# OmegaHIP

**在 Windows 上用 AMD Radeon 运行本地 AI，直接与图片和文档对话。**

原生 HIP 引擎，内置聊天界面支持 10 种语言。无需安装 Python 或 ROCm SDK。

> **代码生成 290.86 tok/s**　·　**文本生成 226.71 tok/s**<br>
> RX 7900 XTX · Qwen4-35B-A3B UD-IQ4_XS · DFlash 2 Q8_0 · T = 0

**[下载 Windows x64 版](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.7)** · [发行说明 · v0.1.7](release/v1/RELEASE_NOTES.zh-Hans.md)

## 快速入门

1. 安装兼容的 AMD 驱动和 Microsoft Visual C++ x64 运行库。下载 ZIP 和同名校验文件，核对 SHA-256 后解压。
2. 在解压目录中打开 PowerShell，先查看安装计划，再确认安装运行库。
   - `.\omega-hip.exe setup --dry-run`
   - `.\omega-hip.exe setup --apply`
3. 将 GGUF 放入 `models/`。Qwen4 需要两个分片。图片和扫描版 PDF 还需要匹配的 `mmproj`。
4. 双击 `start-webui.bat`，在浏览器中选择模型。 [http://127.0.0.1:19488/](http://127.0.0.1:19488/)

## 选择模型

显存较少时先试 Qwen3.5-9B。编程和长对话可选 Qwen4。其余模型也支持图片。

Qwen3.5-9B · Qwen3.5-27B · Qwen3.6-35B-A3B · Qwen3.8-27B · Qwen4-35B-A3B · Muse Glimmer 1.5 30B · Inkling 2 Mini

## 实测性能 · RX 7900 XTX 24 GiB

**Qwen4-35B-A3B · DFlash 2 Q8_0 · tok/s**<br>
RX 7900 XTX · `ctx=4096` · `T=0` · ABBA (OFF → ON → ON → OFF) · `6222F619`

| 量化 | Phase 20 | 普通文章 (511) | 日语 (255) | Python (255) | 数列 (95) |
|---|---|---:|---:|---:|---:|
| `UD-IQ4_XS` | OFF | 210.37 | 192.36 | 264.77 | 266.48 |
| `UD-IQ4_XS` | ON | **226.71** | **207.10** | **290.86** | **286.69** |
| `UD-IQ3_XXS` | OFF | 198.92 | 205.46 | 245.60 | 364.11 |
| `UD-IQ3_XXS` | ON | **214.97** | **222.69** | **286.66** | **411.55** |

仅在确认显卡为 RX 7900 XTX 时启用 Phase 20。两种测试顺序下，全部 8 项任务均有提速。若无法分配锁页内存，则回退到同步传输。`QWEN4_PHASE20=0` 优先于各项单独设置。

括号内为不含首个输出词元的生成数量。生成速度取两次运行的平均值，不计输入处理时间。

**Vision Bench 1 (v0.1.6)** · 7 × 250 · **1644 / 1750**<br>
**切换模型** · v0.1.5 · 110 个方向的中位数 · **4.96 s**

实际硬件仅测试了 RX 7900 XTX。图片处理采用 FP16 WMMA，可能影响 OCR 和回答。

完整指南 · [English](README.md) · [日本語](README.ja.md)

## 版本历程

| 版本 | 主要变化 |
|---|---|
| **[v0.1.7](release/v1/RELEASE_NOTES.zh-Hans.md)** | 加快 Qwen4 DFlash 2 生成速度，支持三级 KV 缓存和 Inkling 图像与工具调用并用 |
| [v0.1.6](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6) | 图片和文档输入、NVMe 持久缓存及 10 种界面语言 |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | Qwen4 支持 DFlash 2 和更多 4 位量化格式，改进 Open WebUI 集成 |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | 支持 Muse Glimmer 1.5，可切换标准和快速输入模式 |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | Qwen4 自适应 MTP 与长文本输入加速 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | 显存检测、安装引导和四款 Qwen 模型的函数调用 |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | 分开控制停止生成、卸载模型和关闭服务 |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | 本地 GGUF 对话、自动路由和 OpenAI 兼容 API |
