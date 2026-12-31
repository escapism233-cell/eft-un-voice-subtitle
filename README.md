# EFT UN Voice Subtitle · 塔科夫 UN 语音实时字幕器

> 面向《逃离塔科夫》UNTAR / 无线电语音的无障碍辅助与**纯本地音频识别中文字幕**开源项目（**原生 C++20 桌面端 + PyTorch/ONNX 训练管线**，公开仓库名：`eft-un-voice-subtitle`）。  
> *An independent, unofficial, local-audio-only accessibility tool & training pipeline for Escape from Tarkov UNTAR/radio voice lines (native C++20 Windows client + PyTorch/ONNX pipeline).*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Windows](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6.svg)](#系统要求)
[![Runtime: CPU ONNX](https://img.shields.io/badge/Inference-CPU%20ONNX%20Runtime-green.svg)](#核心特性)

---

## ⚠️ 重要声明 / Disclaimer

> **请在使用或二次开发前仔细阅读（完整条款见 [DISCLAIMER.md](DISCLAIMER.md) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）：**

1. **非官方独立项目**：本项目与 **Battlestate Games Limited** 及其关联公司无任何隶属、合作、授权或赞助关系。*Escape from Tarkov* 及相关商标、音频与台词的知识产权均归各自权利人所有。
2. **不含任何受版权保护的游戏资产**：本仓库**仅包含原创源码、构建脚本、文档与脱敏后的聚合训练指标**（`experiments/`）。**不包含、不分发**任何游戏 `.bundle` 文件、提取音频（`.wav`）、第三方视频切片、台词数据库、含原文的 `labels.json`、训练权重（`.onnx` / `.pt`）或成品 `.exe`。
3. **仅被动听系统声音，零游戏交互**：运行时仅使用 Windows 标准 **WASAPI Loopback** 被动读取声卡输出音频，并在本地 CPU 上执行 ONNX 推理——**不枚举/打开/读写游戏进程、无内存读写、无 DLL 注入、无 DXGI/D3D Hook、无全局热键、无键鼠模拟**。
4. **无反作弊与账号安全担保**：尽管程序不具备任何外挂特征且默认采用无悬浮窗模式，但**本项目不对 BattlEye 或游戏官方条款判定、账号安全、兼容性及识别准确率作任何明示或暗示的保证**。软件按“原样”（AS IS）提供，使用风险由使用者自行承担。

*English summary: Unofficial hobbyist accessibility project. Not affiliated with Battlestate Games Limited. No proprietary game assets, audio, dialogue databases, or trained weights are included. Runtime only uses passive Windows WASAPI Loopback and local CPU ONNX inference, with zero process/memory/hook/input APIs. Provided AS IS with no guarantee of anti-cheat approval or account safety.*

---

## ✨ 项目简介

在《逃离塔科夫》中，UNTAR 检查站喊话、撤离规则指令（如停火、退弹、禁跑、禁瞄准、自卫核查结果）和无线电语音多为英语或英俄混合，激战或队友开黑报点时很容易听漏关键动作指令。

本项目提供一套完整的**离线音频识别与显示方案**：
- **纯原生 C++20 桌面端**（`native_cpp/`）：零 Python 环境依赖、无 PyInstaller 套壳、无加壳/混淆，直接调用微软官方签名的 `onnxruntime.dll`，体积轻量、纯 CPU 推理不占显卡。
- **双模式字幕显示**：
  - **安全无悬浮窗模式（默认推荐）**：普通非置顶桌面窗口 + 内置实时网页字幕（`http://127.0.0.1:18765/`），可放到副屏或通过局域网地址在手机/平板浏览器查看。
  - **透明置顶穿透窗（可选）**：仅作用于自身 HWND（仅在游戏「无边框窗口」模式下生效），可随时解锁拖动定位并自动保存坐标。
- **抗干扰训练管线**（`src/train/`）：基于轻量 **TC-ResNet14**（64 维 Log-Mel、2.0s 滑动窗口、16 kHz 单声道），加入 SpecAugment、无线电 300–3400 Hz 窄带滤波、环境噪声及中文开黑人声混叠（最高覆盖 `-6 dB` 负信噪比强干扰），并内置 `background/reject` 拒识类与连续帧防抖机制。
- **历史实验可追溯**：每次训练自动在 `experiments/<timestamp>_<arch>_<tag>/` 下保存脱敏指标与参数，历史轮次见 [experiments/TRAINING_HISTORY.md](experiments/TRAINING_HISTORY.md)。

---

## 🧠 工作原理

本项目采用 **“只听声卡输出，不碰游戏本体”** 的纯外部离线识别架构：

```mermaid
flowchart LR
    A["Windows 播放设备输出\n(WASAPI Loopback)"] --> B["流式重采样与缓存\n(16 kHz 单声道 / 2.0s 滑窗)"]
    B --> C["特征提取\n(64 维 Log-Mel + CMVN)"]
    C --> D["TC-ResNet14 ONNX\n(纯 CPU 推理 ~2-3 ms)"]
    D --> E["TriggerGuard 防误触\n(自适应门限 / 2 帧防抖 / 5s 冷却)"]
    E --> F["本地 SHA-256 校验词表\n(labels.json -> 中英短指令)"]
    F --> G1["默认：安全桌面窗 +\nHTTP/SSE 网页字幕"]
    F --> G2["可选：自身 HWND\n透明置顶穿透窗"]
```

### 1. 运行时识别流程（纯本地、零联网、零 Hook）
1. **被动音频抓取（WASAPI Loopback）**：通过 Windows Core Audio `eRender` 共享模式回环捕获你耳朵实际听到的系统声音，不访问麦克风、不读取任何游戏进程或内存。
2. **流式重采样与滑动窗口**：将设备采样率（如 48 kHz / 44.1 kHz）通过有状态多相 Kaiser-sinc 滤波器连续转为 **16 kHz 单声道**，维护 2.0 秒（32,000 采样）环形缓存，每 `0.25 s` 推进一帧。
3. **声学特征提取（Log-Mel + CMVN）**：对窗口做 512 点 FFT、400 点 Hann 窗、160 点帧移，映射到 64 个 Slaney 归一化 Mel 频带并取对数后做全局均值方差归一化（CMVN）。归一化让模型对**音量大小极不敏感**，因此即使在 `-30～-44 dB` 的远距低音量下依然能识别。
4. **轻量分类推理（TC-ResNet14 / ONNX Runtime）**：直接调用微软官方签名的 `onnxruntime.dll`（2 线程纯 CPU，`~18.8 MiB`），输出目标台词组概率及第 0 类 **`__BACKGROUND__` 拒识概率**（枪声、脚步、风声、中文开黑聊天均归入此类）。
5. **多层防误触（TriggerGuard）**：
   - **保守自适应能量门限**：仅在低置信/背景窗口缓慢更新环境底噪，避免持续喊话把门限抬高漏检，同时配合高分位 `active_rms` 防止短促远距语音被静音稀释。
   - **连续命中防抖 + 短词加严**：需要连续 `2` 帧命中且背景概率低于阈值才触发（极短台词要求更高置信度）。
   - **冷却去重与断流保护**：同一句触发后进入 `5 s` 冷却，且当音频流无新包到达时自动冻结状态避免重复弹窗。
6. **词表校验与分级显示**：启动时用 Windows CNG (`bcrypt.dll`) 校验 `labels.json` 的 `labels_sha256` 与模型输出类别数一致，按 `prohibition / command / warning / status` 优先级着色显示，并同步推送到内置 HTTP/SSE 网页（局域网访问需携带随机 session token）。

### 2. 抗干扰训练原理（离线训练管线）
为应对实战中的枪声、无线电滤镜和队友中文开黑干扰，训练端在 64 维 Log-Mel 上动态施加：
- **无线电窄带模拟**：随机 `300–3400 Hz` 带通滤波、电台底噪与对讲机起止按键音拼接。
- **环境与距离退化**：叠加游戏环境噪/枪声/脚步、远距低通滤波与音量衰减。
- **频谱遮蔽（SpecAugment）**：随机遮住短时间或窄频带，模拟爆炸瞬间盖住部分音节。
- **中文人声混叠与负信噪比**：在正样本中混合 TTS 与真实中文车队/解说切片（覆盖 `+18 dB` 到 **`-6 dB` 负信噪比**，模拟队友声音比远处喊话更大），同时将淹没负样本留在 `-16～-12 dB` 形成 `6 dB` 安全保护带。
- **难负样本拒识**：将非目标阵营语音、纯噪声、静音及中文聊天全部放入 `__BACKGROUND__` 类，降低误触发。

---

## 🚀 简单使用方法

### 一、使用原生桌面端（`eft_voice_overlay.exe`）

#### 1. 准备运行目录
本仓库不分发游戏数据与模型权重，自行编译或准备后的运行目录结构如下：

```text
EFT_Voice_Translator/
├─ eft_voice_overlay.exe              # 由 native_cpp/ 编译生成
├─ onnxruntime.dll                    # 微软官方 ONNX Runtime DLL
├─ onnxruntime_providers_shared.dll
├─ models/
│  ├─ eft_voice_cls.onnx              # 自行训练导出的 ONNX 模型
│  └─ labels.json                     # 对应的类别与字幕映射表（含 SHA-256 校验）
└─ config/
   └─ overlay_config.json             # 首次保存设置时自动生成
```

#### 2. 启动与界面操作
双击运行 **`eft_voice_overlay.exe`**（默认进入**安全无悬浮窗模式**）：

1. **选择输出设备**：在第一行下拉框选择你实际听到游戏声音的播放设备（默认跟随系统输出，**不会**读取麦克风）。
2. **查看字幕（任选一种或同时开启）**：
   - **主窗口 / 副屏网页**：点击 **`打开网页字幕`** 即可在本机浏览器打开 `http://127.0.0.1:18765/`；勾选 **`允许局域网网页`** 后，底部状态栏会显示带随机安全 token 的局域网链接，供手机/平板实时看字幕。
   - **透明悬浮窗（可选）**：点击 **`开启透明悬浮窗`** → **`解锁拖动悬浮窗`** 拖到合适位置 → **`锁定穿透并保存`**（仅游戏设为**无边框窗口**时可见）。
3. **调整外观与灵敏度**（第二行，全部实时生效并自动保存）：
   - **`字号`**：`10～42 pt`（主窗口、悬浮窗与网页三端同步，窗体高度自动适配防裁切）。
   - **`边框`**：`0～12 px`（设为 `0` 可完全隐藏边框）。
   - **`显示英文`** / **`预览样式`**：一键显示样例高危指令，方便边看边调。
   - **`灵敏度`**（支持局内热切换）：
     | 档位 | 适用场景 | 置信度 / 短词 | 能量门限范围 |
     | --- | --- | --- | --- |
     | `标准防误触` | 安静环境或语音音量较大 | `0.85` / `0.90` | `0.0015～0.0060` |
     | **`远距增强`（默认推荐）** | 常规实战、远处喊话与队友开黑 | `0.72` / `0.80` | `0.0005～0.0018` |
     | `极敏远距` | 系统总音量很小或极远距离 | `0.65` / `0.75` | `0.0003～0.0012` |

常用命令行参数：`--overlay`（启动时开启悬浮窗）、`--safe`（强制安全模式）、`--lan`（开启局域网网页）、`--port <端口号>`、`--self-test`（无界面启动自检）。

---

### 二、从源码编译原生 C++20 桌面端

#### 系统要求
- Windows 10 / 11 x64
- Visual Studio 2022（安装 **C++ 桌面开发** 工作负载）
- CMake ≥ 3.20

```powershell
cmake -S native_cpp -B native_cpp/build -G "Visual Studio 17 2022" -A x64
cmake --build native_cpp/build --config Release --parallel
```

产物位于 `native_cpp/build/Release/eft_voice_overlay.exe`（发布目录中**不要**放入开发用的 `eft_voice_verify.exe` 或 `.pdb`；若再分发微软 `onnxruntime.dll`，请按 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 一并附上其上游 `LICENSE` 与 `ThirdPartyNotices.txt`）。

---

### 三、Python 管线与测试

```powershell
# 安装基础依赖（训练请按需安装 CUDA 版 PyTorch）
pip install -r requirements.txt

# 运行单元测试（无本地私有数据时自动跳过依赖数据的测试）
python -m unittest discover -s tests -v
```

完整管线常用脚本：
- 本地干扰切片：`python src/data/build_zh_real_corpus.py --input <你的本地音视频路径>`（按时间 70%/30% 自动隔离切分）
- 同步自定义译文：`python src/db/sync_translations.py`
- 训练模型并自动留档：`python src/train/train_classifier.py --arch tc_resnet14 --label-mode phrase_group`
- Python 原型端：`python src/runtime/overlay_app.py --mode live`

---

## 📁 仓库结构

```text
native_cpp/                 # 原生 C++20 Win32 双模式客户端（CMake + VS2022）
  src/                      #   WASAPI Loopback、Log-Mel、TriggerGuard、HTTP/SSE、Win32 UI
  resources/                #   asInvoker manifest 与版本资源
  third_party/onnxruntime/  #   微软官方 onnxruntime_c_api.h（MIT）
src/
  common/                   # 重采样与 64 维 Log-Mel 特征
  data/                     # 本地负样本与人声切分工具（无硬编码路径）
  db/                       # SQLite/CSV 建库与双向校验同步
  train/                    # TC-ResNet14 训练、数据增强与自动时间戳归档
  eval/                     # 抗中文干扰、流式防抖与 ONNX 评测脚本
  runtime/                  # Python 参考原型
  transcribe/               # 本地 Whisper 转写与复核脚本
tests/                      # 可移植单元与回归测试（含反作弊 API 边界检查）
experiments/                # v1–v4 脱敏训练指标汇总与历史记录
```

## 📜 开源协议与致谢

- 原创源码：[MIT License](LICENSE)
- 第三方组件与致谢：[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)（架构思路致谢 `jimokulou2-ops/gamesub-overlay`，未复制其代码）
- 非官方与免责声明：[DISCLAIMER.md](DISCLAIMER.md)
- 训练轮次记录：[experiments/TRAINING_HISTORY.md](experiments/TRAINING_HISTORY.md)
