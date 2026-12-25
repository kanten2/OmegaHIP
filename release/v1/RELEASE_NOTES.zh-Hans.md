# OmegaHIP v0.1.6 for Windows x64

**加速 Qwen4 DFlash 2，支持 NVMe 持久缓存、图像与文档输入及 Open WebUI 集成。**

哈希一致仅限列出的文本生成结果。RDNA3 图像处理使用 FP16 WMMA，可能改变 OCR 结果和回答。 `OMEGA_VISION_WMMA=0` · Vision Bench 1 (RX 7900 XTX, Phase 12-E, SHA-256 `B15EB005…A199`)

内置聊天界面支持 10 种语言（English、日本語、简体中文、繁體中文、한국어、Español、Português (Brasil)、Deutsch、Français、English (Australia)）。

## 主要更新

- **DFlash 2 短宽度轻量 HIP Graph（`active = 2 / 3 / 7`）**：追加显存 0 B，在 RX 7900 XTX（`UD-IQ4_XS` + `DFlash2 Q8_0`, `temp=0`）上全面超越内置 MTP：常规文本 `gen_512` **160.10 tok/s**（较旧版 +12.89%，反超 MTP +5.85%）、代码生成 `code_256` **276.84 tok/s**、代码编辑 `code_edit` **251.86 tok/s**、数列 `num_96` **457.52 tok/s**，全部与 M1 保持 SHA-256 100% 一致。
- **3 级 NVMe 持久 KV 缓存（GPU → 系统内存 → NVMe SSD）**：为 Qwen4-35B-A3B 与 Muse Glimmer 1.5 自动持久化长对话缓存（`OMEGAKV2` 格式、32 字节模型/模式指纹、高速 256-bit 校验、默认 `OMEGA_KV_CACHE_GIB=8`，`0` 为禁用）。服务器完整重启后恢复 25,203 token（705.4 MiB `.okv`）仅需 **272.5 ms**，端到端耗时从 5.731 秒降至 **0.416 秒（提速 13.76×）**，SHA-256 完全一致。
- **Open WebUI 虚拟 `-Fast` 别名与显存释放 API**：在所有支持 WMMA 的 RDNA3 GPU（`gfx1100` / `gfx1101` / `gfx1102`，RDNA4 保持安全隔离）上，`/v1/models` 自动提供 `<模型ID>-Fast`（无需复制 GGUF，`OMEGA_FAST_ALIASES=0` 可关闭）；新增 `POST /v1/models/unload` 以在不关闭路由器的情况下释放全部显存；修复 Muse Glimmer 1.5 接收 Open WebUI 发送的 `reasoning_effort: "none"` 时返回 HTTP 400 的问题。
- **内置 Web UI 升级**：新增基于 IndexedDB 的可折叠对话历史侧边栏（搜索、恢复、删除、Markdown/JSON 导出与导入）、UTF-8 文本/代码文件按钮与拖拽附件（上限 2 MB）、按模型切换上下文长度（`auto / 4K / 16K / 32K / 64K / 128K`）。

## 全 7 模型原生视觉（Vision）、RDNA3 WMMA ViT 与扫描 PDF 自动 OCR

- **全 7 个模型系列支持原生图像输入**：自动配对 `mmproj-*.gguf`、常驻视觉 VRAM **0 B**；RX 7900 XTX 250 题 × 7 模型实测 **1,644 / 1,750 精确正答**（Muse **250/250** 平均 `2,143 ms`、Qwen4 **240/250** 平均 `435 ms`、Inkling 2 Mini `369 ms`）。
- **文档与扫描 PDF**：内置 Web UI 支持本地解析 PDF / Word / Excel / PowerPoint（20 MB 以内），无文本层的扫描 PDF 自动提取图像送入视觉 OCR，并新增左侧滑动历史侧边栏与视觉徽章。
- 仅支持以下 Ollama 接口，不支持下载、创建或删除模型。

  GET `/api/version`, `/api/tags`, `/api/ps` · POST `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`

  嵌入质量仅用 BGE-small-en-v1.5 F16 的英语任务验证，其他模型和语言尚未验证。 `POST /v1/embeddings` · `--idle-unload` · CORS · `--api-key` · `openwebui/openwebui_omegahip_tool.py`

## 安装与升级

1. 从同一发布页下载 `omega-hip-v0.1.6-windows-x64.zip` 及其 `.sha256` 文件，在保存目录执行以下 PowerShell 命令，仅当返回 `True` 时继续：

~~~powershell
$z='omega-hip-v0.1.6-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 解压到新文件夹并保留旧版直至确认可用。可执行文件未签名；如出现 SmartScreen 提示，请在确认来源与文件名后选择 **更多信息 → 仍要运行**。
3. 需自行保留或配置 GGUF 模型与兼容的运行时 DLL（缺少时可先运行 `.\omega-hip.exe setup --dry-run` 再运行 `.\omega-hip.exe setup --apply`）。
4. 将模型放入 `models/`，运行 `.\omega-hip.exe doctor --report`，然后启动 `start-webui.bat`（默认端口 `19488`）。
