# UmaTools CN Assistant

国服《闪耀！优俊少女》离线育成只读 AI 助手（C++20 本地 MCTS/神经网络决策引擎 + PySide6 浅色侧边悬浮窗）。

> **免责声明**
> 本项目为非官方的个人技术与算法研究项目，与 Cygames, Inc. 及《闪耀！优俊少女》国服运营方无任何关联，不用于任何商业牟利用途。
> 客户端严格遵守**只读分析**原则：不读写游戏内存、不抓包改包、不修改游戏文件，所有模拟触控仅用于只读切换训练页签或查看支援卡详情，绝不自动点击任何确认/消耗/推进回合按钮。

---

## 主要特性

- **高性能 C++20 本地决策引擎**：
  - 支持 **凯旋门（Project L'Arc）**、**UAF**、**URA** 剧本。
  - **两档硬件自适应推理**：`High`（独显 DirectML FP16）与 `Balanced`（CPU INT8，支持浅搜与 0 搜索直出），启动时自动加载 `models/` 下对应剧本权重。
  - **事件分支评估**：支持基于公共随机数（CRN）的并发成对 Rollout 评估与技能偏好加权。
- **轻量视觉解析与极速只读扫描**：
  - 锁定 `720×1280` 画布，支持 **雷电 9**（快速捕获 + `MaaTouch`）、**MuMu 12**（IPC 捕获/触控）与通用 **ADB** 回退。
  - 结合轻量本地 ONNX 视觉模型与离线 RapidOCR，支持 **Auto-Watch 静默跟随** 与全局 **`F6`** 快捷键一键分析。
- **低负担浅色悬浮窗与实用工具**：
  - 「编成信息」界面一键读取马娘与支援卡，并支持本地自学习卡面指纹缓存（零版权美术资源入库）。
  - 内置 **模式 A（纯评价点最大化）** 与 **模式 B（短/英/中/长距离大赛）** 目标预设、自主出赛偏好与风险滑块（$\lambda$）。
  - 一键导出兼容 [`uma-skill-optimizer`](https://github.com/mioX-9527/uma-skill-optimizer) 的 JSON 数据。

---

## 快速上手（Windows 便携版）

1. 前往 [Releases](../../releases) 下载最新便携压缩包（如 `UmaTools-v0.1.0-win64.zip`）并解压到任意常规目录（建议避免放在需要管理员权限的 `Program Files` 目录下）。
2. 将安卓模拟器（推荐雷电 9 或 MuMu 12）的显示分辨率设置为 **`720×1280`**（竖屏，DPI `320`），并开启 ADB 调试。
3. 双击运行 **`UmaTools.exe`**，等待顶部引擎状态显示就绪并自动发现模拟器设备。
4. 开始育成前，可在游戏「编成信息」界面点击「从编成信息读取」或按 `F6` 自动导入马娘与支援卡；进入育成后，可开启「自动跟随」或按 `F6` 进行只读 5 页签扫描并查看推荐。

> 所有运行期间产生的预设、配置、日志与本地自学习卡图指纹均保存在程序同级的 `user_data/` 目录中，可随时清理或迁移。

### 便携包目录概览

```text
UmaTools-v0.1.0-win64/
├── UmaTools.exe                 # 客户端主程序（双击运行）
├── _internal/                   # PySide6 / RapidOCR / ONNX Runtime 运行时
├── bin/                         # C++ 本地引擎（uma_engine.exe + DirectML/ORT DLL）
├── data/                        # 脱敏精简纯数值表（无美术/音频/剧情文案）
├── assets/bin/maatouch          # 开源 MaaTouch 代理（Apache-2.0）
├── models/                      # 策略与轻量视觉 ONNX 权重（随 Release 分发）
├── user_data/                   # 首次运行自动创建（配置/预设/日志/本地缓存）
├── LICENSE
├── README.md
└── THIRD_PARTY_NOTICES.md
```

---

## 从源码构建（开发者）

### 1. 编译 C++20 决策引擎

需要 CMake >= 3.20 与支持 C++20 的编译器（Windows 推荐 MSVC 2022+ & Ninja）。如需启用 ONNX Runtime + DirectML 推理，请准备 ONNX Runtime C++ SDK（含 `dml_provider_factory.h`）并通过 `-DONNXRUNTIME_ROOT=...` 指定路径：

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DUMA_ENABLE_ONNXRUNTIME=ON -DONNXRUNTIME_ROOT=<path-to-onnxruntime-sdk>
cmake --build build --config Release
```

运行 C++ 单元测试：

```powershell
.\build\uma_tests.exe
```

### 2. 运行 Python 客户端

建议使用 Python 3.11 虚拟环境安装纯 CPU 运行时依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r client/requirements.txt
```

将编译好的 `uma_engine.exe`（及对应的 `onnxruntime.dll` / `DirectML.dll`）放入 `bin/` 或通过 `UMA_ENGINE_PATH` 指定，并将导出的 `.onnx` 模型放入 `models/`（及 `models/vision/`），然后启动：

```powershell
.\.venv\Scripts\python.exe -m client
```

运行客户端测试：

```powershell
.\.venv\Scripts\python.exe -m pytest client/tests -v
```

### 3. 构建 Windows 便携发布包

在安装了 `pyinstaller` 的客户端环境中运行：

```powershell
.\.venv\Scripts\python.exe tools/release/build_portable.py --version 0.1.0
```

脚本会自动组装可执行程序、引擎与运行时 DLL、脱敏 `data/`、`assets/bin/maatouch`、`models/`、许可证与第三方声明，并输出便携目录、`.zip` 压缩包以及 `SHA256SUMS.txt`。

---

## 版权与数据合规

- 本代码仓库**不包含**任何游戏解包美术立绘、图标、音频、官方剧情文案或原始 `master.mdb` 数据库文件。
- `data/` 仅保留计算所必需的脱敏数值参数、ID 与极简显示名称；`.onnx` 权重文件不提交至 Git 源码库，仅随 Release 便携包发布。

---

## 开源协议与致谢

本项目代码基于 **[MIT License](LICENSE)** 开源。

本项目在机制参考、数据格式兼容、触控组件及便携运行时打包中使用或参考了多个优秀开源项目（包括 `hzyhhzy/UmaAi`、`mioX-9527/uma-skill-optimizer`、`wrrwrr111/pretty-derby`、`nlohmann/json`、`MaaAssistantArknights/MaaTouch`、ONNX Runtime、DirectML、PySide6、RapidOCR、OpenCV 等），完整版权声明、许可证全文及校验值请参见 **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**。
