# OmegaHIP v0.1.7 for Windows x64

**Qwen3.6-35B-A3B 比特一致解码提升至最高 183 tok/s（+39.6%），Dense 3 模型解码加速，全 7 模型统一 3 级 Pinned+NVMe KV 缓存，支持 Inkling 2 Mini 原生 Tool Calling + Vision 联合使用。**

哈希一致仅限列出的文本生成结果。RDNA3 图像处理使用 FP16 WMMA，可能改变 OCR 结果和回答（`OMEGA_VISION_WMMA=0` 可切回旧路径）。

内置聊天界面支持 10 种语言（English、日本語、简体中文、繁體中文、한국어、Español、Português (Brasil)、Deutsch、Français、English (Australia)）。

![Qwen4、Qwen3.6 和 Muse Glimmer 1.5 的速度提升 (RX 7900 XTX)](../../docs/images/v017-3models-en.png)

## Qwen4-35B-A3B · DFlash 2 · 生成速度 (tok/s)

RX 7900 XTX · Q8_0 draft · `ctx=4096` · `temperature=0` · ABBA (OFF → ON → ON → OFF) · `6222F619`

| 量化 | Phase 20 | 普通文章 | 日语 | Python | 数列 |
|---|---|---:|---:|---:|---:|
| `UD-IQ4_XS` | OFF | 210.37 | 192.36 | 264.77 | 266.48 |
| `UD-IQ4_XS` | ON | **226.71** | **207.10** | **290.86** | **286.69** |
| `UD-IQ3_XXS` | OFF | 198.92 | 205.46 | 245.60 | 364.11 |
| `UD-IQ3_XXS` | ON | **214.97** | **222.69** | **286.66** | **411.55** |

仅在确认显卡为 RX 7900 XTX 时启用 Phase 20。 两种测试顺序下，全部 8 项任务均有提速。若无法分配锁页内存，则回退到同步传输。`QWEN4_PHASE20=0` 优先于各项单独设置。

32 次运行的输出 SHA-256 前 12 位均与常规生成（M1）一致。独立精度测试覆盖每种量化 11 项任务，共 934 个位置，全部 248,320 个词元的 FP32 logits 均与 M1 逐位一致。

**ABBA + BAAB** (`F86CF897` → `6222F619`) — 修正前后均启用 Phase 20 时，修正后的生成总耗时增加了 0.025%，IQ4_XS 的日语生成速度下降了 0.62%。

## 主要更新

- **Qwen3.6-35B-A3B 解码最高 183 tok/s（+38.0% 至 +39.6%，SHA-256 100% 一致）**：采用 32 通道连续合并加载 Wave-per-row `Q8_0` GEMV、128-bit `uint4` LDS 传输与 MoE 融合核，在 RX 7900 XTX 同二进制 ABBA 实测中 `ja_256` 达 **183.03 tok/s**、`gen_512` 达 **181.66 tok/s（-1.103 s）**，16/16 轮 SHA-256 完全一致，追加显存 0 B（`QWEN35_MOE_FAST=0` 可回退）。
- **Dense 3 模型比特一致解码与长文 WMMA Prefill 加速**：解码 `Qwen3.5-9B` **98.9 → 108.0 tok/s（+9.3%）**、`Qwen3.8-27B` **42.7 → 43.7 tok/s（+2.3%）**、`Qwen3.5-27B-Q3_K_M` **49.7 → 50.5 tok/s（+1.6%）**（36/36 轮 SHA-256 完全一致）；3,982 token 长文 WMMA Prefill（默认 `TILE=128`）达 `9B` **2,196 tok/s（+75.2%）**、`3.8-27B` **616 tok/s（+39.6%）**、`27B-Q3_K_M` **680 tok/s（+51.6%）**，以及 `Qwen3.6` 可选 `QWEN35_MOE_GEMM=1` **1,607 tok/s（+78.2%）**。
- **全 7 模型统一 3 级 Pinned + NVMe `.okv` KV 缓存**：`qwen35` 系 4 模型接入 GPU → Host Pinned RAM → NVMe SSD 缓存体系，并强化 LRU 固定内存预算、异常流同步恢复及 `.okv` 预校验。
- **HIP Graph 与 5 ISA WMMA 类型契约门禁**：新增 Qwen4 多宽度验证 Graph（`active = 2 / 3 / 4`）、Muse DFlash 2 验证 Graph 与融合 Post-Norm（`MUSE_VERIFY_GRAPH=1` 默认开启，+1.8%～+2.9%，最高 **290.3 tok/s**，16/16 轮 SHA-256 一致）及 `build_hip_targets.py --verify` 700/700 自动验证。
- **Inkling 2 Mini 原生 Tool Calling + Vision 与界面升级**：支持 `auto`/`none`/`required`/指定函数名与图像识别联合使用，内置 Web UI 新增设置持久化与动态版本号，Open WebUI 管理工具升至 `v0.1.7`（分离显示专用显存 % 与 GPU 算力占用及 MTP/DFlash 2 状态）。

## 安装与升级

1. 从同一发布页下载 `omega-hip-v0.1.7-windows-x64.zip` 及其 `.sha256` 文件，在保存目录执行以下 PowerShell 命令，仅当返回 `True` 时继续：

~~~powershell
$z='omega-hip-v0.1.7-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 解压到新文件夹并保留旧版直至确认可用。可执行文件未签名；如出现 SmartScreen 提示，请在确认来源与文件名后选择 **更多信息 → 仍要运行**。
3. 需自行保留或配置 GGUF 模型与兼容的运行时 DLL（缺少时可先运行 `.\omega-hip.exe setup --dry-run` 再运行 `.\omega-hip.exe setup --apply`）。
4. 将模型放入 `models/`，运行 `.\omega-hip.exe doctor --report`，然后启动 `start-webui.bat`（默认端口 `19488`）。
