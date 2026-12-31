# Third-Party Notices

This repository contains original source code licensed under the [MIT License](LICENSE). It also includes or references the following third-party components and inspirations. All rights remain with their respective copyright holders.

## 1. Vendored Source / Header Files

### ONNX Runtime C API Header (`native_cpp/third_party/onnxruntime/include/onnxruntime_c_api.h`)
- **Copyright**: Copyright (c) Microsoft Corporation. All rights reserved.
- **License**: MIT License
- **Upstream**: https://github.com/microsoft/onnxruntime

```text
MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED *AS IS*, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

> **Note on Binary Redistribution**: This repository does **not** commit `onnxruntime.dll` or `onnxruntime_providers_shared.dll`. If you redistribute compiled binaries bundled with Microsoft ONNX Runtime DLLs, include the exact upstream `LICENSE` and `ThirdPartyNotices.txt` matching that ONNX Runtime release.

## 2. Python Dependencies (Not Vendored — Listed in `requirements.txt`)

| Package | License (verify exact installed version) | Notes |
| --- | --- | --- |
| `torch` | BSD-3-Clause | Training pipeline only (not required by native C++ executable) |
| `numpy` | BSD-3-Clause | Feature extraction & evaluation |
| `scipy` | BSD-3-Clause | Resampling & bandpass filters |
| `onnx` | Apache-2.0 | Model export verification |
| `onnxruntime` | MIT | CPU inference runtime |
| `faster-whisper` / `ctranslate2` | MIT | Offline ASR transcription pipeline |
| `UnityPy` | MIT | Offline asset reading helper |
| `soundfile` | BSD-3-Clause (bundles `libsndfile` LGPL-2.1) | Review LGPL obligations if redistributing bundled wheels/binaries |
| `PyAudioWPatch` | MIT | Optional Python WASAPI loopback capture |
| `av` (PyAV) | BSD-3-Clause (binary wheels bundle **FFmpeg**, LGPL/GPL) | Optional video decoding helper only; **not** linked into the native C++ `.exe`. Verify wheel FFmpeg license flags if redistributing binaries |

## 3. Architectural Inspiration

- **`jimokulou2-ops/gamesub-overlay`**: Referenced solely for the high-level non-intrusive design concept (passive system audio loopback → local matching → local subtitle lookup → standalone display). No source code was copied into this repository.

## 4. Terminology & Localization Caveat

- Any user-created Chinese tactical HUD translations are **not** included in this repository.
- If you separately publish community translation datasets referencing public Escape from Tarkov Wiki pages, note that Fandom/community Wiki content is typically licensed under **CC BY-NC-SA 3.0** (attribution, non-commercial, share-alike). Wiki licensing does **not** authorize redistribution of underlying copyrighted game dialogue or audio.
