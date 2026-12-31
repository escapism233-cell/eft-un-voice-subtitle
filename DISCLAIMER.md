# Legal Disclaimer / 免责与非官方声明

## 中文声明

1. **非官方独立项目**：本项目为独立的开源无障碍/音频辅助工具研究项目，与 **Battlestate Games Limited** 及其关联公司无任何隶属、合作、授权或赞助关系。
2. **商标与版权归属**：《逃离塔科夫》（*Escape from Tarkov*）及其所有相关商标、名称、游戏资源、音频录音及台词文本的知识产权均归其各自权利人所有。
3. **不包含受版权保护的游戏资产或第三方数据**：本仓库**不包含、不分发**任何游戏原始 `.bundle` 资源包、提取的 `.wav` 音频、第三方视频/解说切片、合成语音数据集、完整游戏台词库（SQLite/JSON/CSV）、`labels.json` 文本表或训练完成的模型权重（`.onnx` / `.pt`）。`experiments/` 目录仅保留脱敏后的聚合数值训练指标与超参数元数据。
4. **合法使用与合规责任**：使用者须自行确认其本地素材来源合法，并自行遵守所在地区适用法律、游戏最终用户许可协议（EULA）及反作弊政策（含 BattlEye）。请勿在违反相关协议或法律的前提下使用解包工具或发布衍生游戏素材。
5. **非作弊边界与无担保条款**：尽管运行时程序（原生 C++20 `.exe` 及 Python 原型）仅通过 Windows 标准 WASAPI Loopback 被动读取系统输出音频并在本地 CPU 上执行离线推理（不包含进程读取、内存读写、DLL 注入、图形 Hook 或键鼠模拟），但本项目**不对反作弊判定（如 BattlEye）、账号安全、游戏兼容性或识别准确率作任何明示或暗示的保证**。软件按“原样”（AS IS）提供，一切使用风险由使用者自行承担。
6. **说明性质**：本文件与仓库内开源协议仅用于透明度说明，不构成正式法律意见。

---

## English Disclaimer

1. **Independent Unofficial Project**: This is an independent, unofficial accessibility and audio-research project. It is **not** affiliated with, endorsed by, or sponsored by **Battlestate Games Limited** or its affiliates.
2. **Trademarks & Copyright**: *Escape from Tarkov* and all associated trademarks, game assets, audio recordings, and dialogue remain the sole property of their respective rights holders.
3. **No Proprietary Assets Distributed**: This repository does **not** contain or distribute any proprietary game bundles, extracted audio recordings, third-party video/commentary clips, TTS corpora, dialogue databases (SQLite/JSON/CSV), `labels.json` text manifests, or trained model weights (`.onnx` / `.pt`). The `experiments/` directory contains only sanitized aggregate numeric training metrics and configuration metadata.
4. **User Responsibility**: Users are solely responsible for obtaining lawful access to any required local materials and complying with all applicable laws, game end-user license agreements (EULA), and anti-cheat policies.
5. **No Warranty / No Anti-Cheat Guarantee**: Although the runtime application only uses standard Windows WASAPI Loopback to passively read system output audio and runs offline CPU inference (with no process enumeration, memory access, DLL injection, graphics hooking, or input simulation), **no guarantee of anti-cheat approval (including BattlEye), account safety, compatibility, or recognition accuracy is provided**. This software is provided "AS IS" at your own risk.
6. **Not Legal Advice**: This disclaimer is provided for informational clarity and does not constitute formal legal advice.
