[English](README.md) · [日本語](README.ja.md) · **简体中文** · [繁體中文](README.zh-Hant.md) · [한국어](README.ko.md)<br>
[Español](README.es.md) · [Português (Brasil)](README.pt-BR.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [English (Australia)](README.en-AU.md)

# OmegaHIP

**在 Windows 上用 AMD Radeon 运行本地 AI，直接与图片和文档对话。**

原生 HIP 引擎，内置聊天界面支持 10 种语言。无需安装 Python 或 ROCm SDK。

> **32K 输入处理 · 标准 3334 token/s · 高速 5008 token/s**<br>
> Qwen4-35B-A3B UD-IQ4_XS · RX 7900 XTX 24 GiB · T = 0 · E7 `78194915`

**[下载 Windows x64 版](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.8)** · [发行说明 · v0.1.8](release/v1/RELEASE_NOTES.zh-Hans.md)

<!-- github-banner -->
![适用于 Windows 和 AMD Radeon 的 OmegaHIP v0.1.8](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-01-hero-zh-Hans.png)
<!-- /github-banner -->

## 快速入门

1. 安装兼容的 AMD 驱动和 Microsoft Visual C++ x64 运行库。下载 ZIP 和同名校验文件，核对 SHA-256 后解压。
2. 在解压目录中打开 PowerShell，先查看安装计划，再确认安装运行库。
   - `.\omega-hip.exe setup --dry-run`
   - `.\omega-hip.exe setup --apply`
3. 将 GGUF 放入 `models/`。Qwen4 需要两个分片。图片和扫描版 PDF 还需要匹配的 `mmproj`。
4. 双击 `start-webui.bat`，在浏览器中选择模型。 [http://127.0.0.1:19488/](http://127.0.0.1:19488/)

<!-- github-banner -->
<details>
<summary>功能与四步安装指南</summary>

![功能与四步安装指南](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-04-start-zh-Hans.png)

</details>
<!-- /github-banner -->

## 选择模型

显存较少时先试 Qwen3.5-9B。编程和长对话可选 Qwen4。其余模型也支持图片。

Qwen3.5-9B · Qwen3.5-27B · Qwen3.6-35B-A3B · Qwen3.8-27B · Qwen4-35B-A3B · Muse Glimmer 1.5 30B · Inkling 2 Mini

## 实测性能 · RX 7900 XTX 24 GiB

<!-- github-banner -->
![Qwen4 生成 Python 代码的速度为 334.2 tok/s。32K 输入标准及高速模式下，Qwen4 为 3,334 和 5,008 tok/s，Muse 为 790 和 1,397 tok/s。](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-02-speed-zh-Hans.png)
<!-- /github-banner -->

**32K 输入处理 · RX 7900 XTX 24 GiB · T = 0 · E7 `78194915`**

| 模型 | 标准 | 高速 |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | 3334 | **5008** |
| Muse Glimmer 1.5 30B INT4-Q4_K | 790 | **1397** |

E7 测试版两次运行的平均输入速度，单位为 token/s。每次输入 32,768 个词元，关闭推测解码和 KV 复用。

建议先使用标准模式。阅读长文档时，可在聊天输入栏选择高速模式。高速模式会改变舍入方式，答案也可能变化。

在内存预算允许时，Qwen4 和 Muse 可复用多个请求的共同前缀。兼容客户端可通过 `POST /v1/messages` 获取 JSON 或流式响应。

**Vision Bench 1 (v0.1.6)** · 7 × 250 · **1644 / 1750**<br>
**切换模型** · v0.1.5 · 110 个方向的中位数 · **4.96 s**

实际硬件仅测试了 RX 7900 XTX。图片处理采用 FP16 WMMA，可能影响 OCR 和回答。

完整指南 · [English](README.md) · [日本語](README.ja.md)

<!-- github-banner -->
<details>
<summary>自研 HIP 内核与 120,931,840 个 FP32 logits 的逐位一致性验证</summary>

![自研 HIP 内核与 120,931,840 个 FP32 logits 的逐位一致性验证](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-03-engine-zh-Hans.png)

</details>
<!-- /github-banner -->

## 版本历程

| 版本 | 主要变化 |
|---|---|
| **[v0.1.8](release/v1/RELEASE_NOTES.zh-Hans.md)** | 加快 Qwen4 和 Muse 的长文本输入，支持共享前缀缓存和 Anthropic Messages API |
| [v0.1.7](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.7) | 加快 Qwen4 DFlash 2 生成速度，支持三级 KV 缓存和 Inkling 图像与工具调用并用 |
| [v0.1.6](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6) | 图片和文档输入、NVMe 持久缓存及 10 种界面语言 |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | Qwen4 支持 DFlash 2 和更多 4 位量化格式，改进 Open WebUI 集成 |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | 支持 Muse Glimmer 1.5，可切换标准和快速输入模式 |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | Qwen4 自适应 MTP 与长文本输入加速 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | 显存检测、安装引导和四款 Qwen 模型的函数调用 |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | 分开控制停止生成、卸载模型和关闭服务 |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | 本地 GGUF 对话、自动路由和 OpenAI 兼容 API |
