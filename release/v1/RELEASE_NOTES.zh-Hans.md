# OmegaHIP v0.1.5 for Windows x64

**Windows 上的 Radeon 显卡运行 Qwen4-35B-A3B 更快了。** DFlash 2 在数列生成测试中达到 **464.5 token/s**，温度为 0.7 时编辑代码达到 **381.0 token/s**。标准模式的输入处理速度提升 55%，在对照测试中保持逐位一致。高速模式最高达到 **4,682 token/s**。

内置聊天界面目前支持英语和日语。下图使用英文版。

## Qwen4-35B-A3B 的 DFlash 2 推测解码

![数列生成速度对比。另一次 128K 上下文测试达到 161.1 token/s。](../../docs/images/v015-launch-decode-en.png)

将可选的草稿模型 `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` 放在 `models/` 中 Qwen4 分片所在的目录。路由器会自动配对，用 DFlash 2 替代内置 MTP，减少显存占用。Q8_0 版本最快（411 MiB），Q4_K_M 和 Q6_K 版本更省显存（240–340 MiB）。

| 任务 (`UD-IQ4_XS` + `DFlash2 Q8_0`, RX 7900 XTX) | 逐词元生成 (M1) | 内置 MTP | DFlash 2 | 验证结果 |
|---|---:|---:|---:|---|
| 数列 (`temp=0`) | 147.7 tok/s | 293.6 tok/s | **464.5 tok/s** | 输出的 SHA-256 与 M1 一致 |
| 代码编辑 (`temp=0`) | 146.3 tok/s | 275.0 tok/s | **403.9 tok/s** | 输出的 SHA-256 与 M1 一致 |
| 代码编辑 (`temp=0.7, top_p=0.95`) | 136.5 tok/s | — | **381.0 tok/s** | 精确推测采样 (0-TVD) |
| 代码生成 (`temp=0.7, top_p=0.95`) | 137.2 tok/s | — | **214.2 tok/s** | 精确推测采样 (0-TVD) |
| 生成 512 个词元的文章 (`temp=0.7, top_p=0.95`) | 137.9 tok/s | — | **184.0 tok/s** | 精确推测采样 (0-TVD) |

没有草稿文件时，内置 MTP 配合 4-gram 提示词查找，在代码生成中达到 **243.5 tok/s**。通过自动退避和重试，连续生成 1,023 个词元时达到 **201.7 tok/s**。在另一项 128K 上下文测试中，`UD-IQ3_XXS` 读入 118,865 个词元后仍能以 **161.1 tok/s** 生成。

## 长文本输入处理（无需外部 BLAS DLL）

![处理 32,768 个词元，标准模式用时 18.50 秒，高速模式用时 7.17 秒。](../../docs/images/v015-launch-prefill-en.png)

| 模式与量化 (RX 7900 XTX 24 GiB) | 输入处理 4K | 输入处理 32K | 说明 |
|---|---:|---:|---|
| **标准（默认）** · `UD-IQ4_XS` | 1,870.1 tok/s | 1,771.0 tok/s | 全词表 FP32，1,986,560 个元素 · `max_abs = 0.0` |
| **标准（默认）** · `UD-IQ3_XXS` | 2,089.2 tok/s | 1,917.6 tok/s | 逐位一致 |
| **高速 (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ4_XS` (`w=512`) | 4,303.0 tok/s | 4,195.7 tok/s | 额外显存 0 B · HTTP 32K Needle E2E 6.426 s |
| **高速 (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ4_XS` (`w=1024`) | 4,682.0 tok/s | 4,572.9 tok/s | 显存充足时自动选择 · 32K Needle E2E 5.784 s |
| **高速 (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ3_XXS` (`w=1024`) | — | 4,310.1 tok/s | 峰值显存 18.60 GiB |

在内置聊天界面中，点击 **Thinking** 旁的按钮可为每个模型切换模式。标准模式在 4K 测试中与参考输出逐位一致。高速模式可缩短等待时间，但回答可能不同。

## Open WebUI 与智能体 API

![自动生成标题后，复用 1,663 个词元加快了后续提问的处理。](../../docs/images/v015-launch-openwebui-en.png)

- **多会话前缀缓存**在系统内存中保存和恢复 KV 缓存、循环状态和 DFlash 2 环形 KV 缓冲区。默认设置为 `QWEN4_PREFIX_SLOTS=4`，内存预算为 2 GiB，额外显存占用为 **0 B**。在 Open WebUI 后台生成标题后，恢复会话的输入处理时间从 **1,405.6 毫秒降至 159.5 毫秒**。另一项 DFlash 2 测试达到 **362.8 tok/s**，回复与 M1 一致。
- 采样参数与可复现的随机种子 — `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repeat_penalty`, `seed`.
- 结构化输出 — `response_format` (`json_object`, `json_schema`).
- Qwen4 支持强制调用工具或指定函数，兼容 OpenAI 多段文本数组及推理强度设置 (`tool_choice: "required"`, `content`, `reasoning_effort`).
- 路由器健康检查 — `GET /health`.
- 新增三种 Qwen4 4 位量化格式 `UD-Q4_K_M` / `UD-Q4_K_S` / `UD-IQ4_NL`。24 GiB 显卡可自动回退到 `batch128`。在 24 GiB 的 Windows 环境下使用 `UD-Q4_K_M` 时，请关闭其他占用显存的应用。

## 模型切换时间

![11 种配置，110 个切换方向，中位数为 4.96 秒。](../../docs/images/v015-launch-switch-en.png)

在 Windows x64 和 Radeon RX 7900 XTX（24 GiB）上，切换时间中位数为 **4.96 秒**，范围为 1.38–9.24 秒。11 种配置两两双向各测一次，共 110 次，包括相同主模型更换草稿模型。预加载每种配置一次后保留系统文件缓存。通过内置界面使用的 API 计时，从路由器开始切换到模型就绪，不计首次加载、界面渲染和回答生成。

## 稳定性与安全检查

- 切换会话时恢复 DFlash 2 历史，回退到检查点时重置草稿位置。
- 在加载前检查 DFlash 2 全部 81 个张量的形状及量化块对齐。
- 统一 `width=1024` 与 DFlash 2 的显存预算计算，在 GPU 运行前拦截 `QWEN4_REPACK=1` 与 DFlash 2 的不兼容组合。
- 5 种 ISA 的 690 个预编译代码对象全部通过检查，RDNA4 WMMA 指令和 VGPR 溢出均为 0。Rust 单元和集成测试通过，退出后显存残留为 0 B。

## 安装或升级

1. 从同一版本下载 `omega-hip-v0.1.5-windows-x64.zip` 和 `.sha256`。在下载目录中运行以下 PowerShell 命令，仅在结果为 `True` 时继续。

~~~powershell
$z='omega-hip-v0.1.5-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 解压到新目录，确认可用后再移除旧版。程序未签名。若 SmartScreen 弹出提示，请先核实来源和文件名，再选择“更多信息 → 仍要运行”。若检测到威胁，请停止操作。
3. 压缩包不含 GGUF 和运行时 DLL。可沿用已有的兼容文件。若缺少 DLL，先运行 `.\omega-hip.exe setup --dry-run`，核对计划后运行 `.\omega-hip.exe setup --apply`。
4. 将模型放入 `models/`。运行 `.\omega-hip.exe doctor --report`，再双击 `start-webui.bat`，浏览器通过本机端口 `19488` 打开聊天界面。

仅在 RX 7900 XTX（24 GiB）上做过实机验证。较小显存容量通过限制模拟。其他 GPU 仍处于实验阶段，RDNA4 不使用 WMMA。
