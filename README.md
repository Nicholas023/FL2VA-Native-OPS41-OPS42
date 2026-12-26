# FL2VA Native · OPS41 / OPS42

Windows x64 上的 MiniMax-H3 FL2VA 文生视频推理源码。两条命令行管线都输出 **1280 × 720，24 fps，39 帧（1.625 秒），H.264 / MP4，无音轨**。共享文本条件与分块视频解码，区别在第 11–20 步的实现。

这是**源码包**，不是免安装程序。无模型、第三方源码或二进制、成片、任务记录和工作台 UI；不会自动下载任何内容。只看实现、编译和检查入口，不需要模型或推理后端。

## 1 · 先编译，不加载模型

解压到可写的本地短路径。打开 **Windows 命令提示符（cmd.exe）**，进入含本文件的根目录。以下各段命令都从这里执行，除非另有说明。

- 编译：Visual Studio 2022 Build Tools（使用 C++ 的桌面开发、MSVC x64、Windows SDK）、CUDA Toolkit 12.6（nvcc、cuBLAS、cuBLASLt）。无需 Python、PyTorch、ComfyUI 或 Rust。
- 默认使用 VS 2022 BuildTools、CUDA 12.6 和 `sm_86`。其他安装位置在同一终端提前设置 `H3_VCVARS`（完整 vcvars64.bat 路径）、`H3_CUDA`（Toolkit 根目录，运行时也要设置）。也识别 `CUDA_PATH_V12_6`。`H3_ARCH` 可指定 nvcc 目标，但换架构不保证内核兼容。

```bat
build.cmd
check.cmd --build-only
```

构建生成 `h3_cpp/build/` 下的 9 个程序和空的 `output/` 目录（若已存在则沿用）。第二条检查本地构建产物和必需图，调用两个入口的 `--help`，不会生成视频。不要在正在推理的目录重新编译。

## 2 · 要运行时，再自行准备外部文件

| 外部项 | 放置位置或要求 |
| --- | --- |
| NVIDIA 驱动与 GPU | 原目标为 RTX 3050 Ti Laptop（SM 8.6，4 GiB）、16 GiB 内存、SSD。不是通用最低配置，建议留出更多余量。 |
| [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp/releases) | 对应版本 `master-1307 / 0a45f1e`，Windows x64 CUDA 12 发布物 `sd-master-0a45f1e-bin-win-cuda12-x64.zip`。保持同一发行版的整套运行库，令 `work/upstream/sdrelease/bin/sd-cli.exe` 可见。 |
| [FFmpeg](https://ffmpeg.org/download.html) | 需支持 `libx264`。默认 `tools/ffmpeg.exe`；也可给 `check.cmd` 传完整路径，实际生成时给入口加 `--ffmpeg "完整路径"`。 |
| 模型 | 见 [WEIGHTS.md](WEIGHTS.md)，包括文本索引与 14 个分片、F32 视频 VAE、**已重排**的专用 GGUF。音频 VAE 不属于固定命令行的必需项。 |

OPS42 直接调用同版本 `ggml-base.dll` 和 `ggml-cuda.dll` 的导出接口。只替换一个 DLL、混装不同版本或随意升级后端都可能导致失败或结果偏差。请从可信来源取得外部文件并遵守各自的使用条款；本包不授予模型或第三方组件的分发许可。

```bat
check.cmd
```

也可执行 `check.cmd "C:\Tools\ffmpeg.exe"`。这会检查文件、指定权重的大小、空间以及两个入口的 DGL 语法和类型（`--stage check`），不加载模型。检查不校验权重内容、QKV 顺序、显存峰值或 FFmpeg 编码能力。缺少外部文件时返回非零并列出缺失项，是正常行为。

## 3 · 选择一条管线

**以下命令会实际推理。** 每次新任务换一个 ID，不要同时启动两个任务。

| 入口 | 1–10 步 | 11–20 步 | 成片 |
| --- | --- | --- | --- |
| OPS41 · 基准 | sd.cpp DGL | sd.cpp DGL | `output/ops41_<ID>_720p.mp4` |
| OPS42 · 混合 | sd.cpp DGL，另存 sigma | 自研 CUDA，中心化注意力 | `output/ops41_42_<ID>_720p.mp4` |

```bat
h3_cpp\build\ops41.exe demo41 --prompt "A butterfly resting on a leaf, macro shot" --seed 12345
h3_cpp\build\ops42.exe demo42 --prompt "A butterfly resting on a leaf, macro shot" --seed 12345
```

两行是独立示例。OPS42 复用 OPS41 的解码器，因此文件名前缀含 `ops41_42_`；这不是误用旧引擎。两种算法不保证逐像素一致，OPS42 后段只接受 1–512 个纯文本 token。建议使用 1–37 个英文字母、数字、下划线或短横线作为 ID，不以 `--` 开头；种子为 0–2147483647。

### 分段与续跑

若要分段运行，用以下命令**代替**整段生成。OPS41 同理，替换入口并另选 ID。

```bat
h3_cpp\build\ops42.exe steps01 --stage cond --prompt "Clouds drifting over a quiet lake"
h3_cpp\build\ops42.exe steps01 --stage 10 --seed 12345
h3_cpp\build\ops42.exe steps01 --stage 20
h3_cpp\build\ops42.exe steps01 --stage finish
```

断点为 `h3_cpp/build/ops{41,42}_<ID>_*.npy`。`cond` 保存 ctx / tags，`10` 保存第 10 步状态（OPS42 还保存 sigma），`20` 读入前述文件并生成第 20 步状态，`finish` 解码并封装。只在前一阶段正常结束且断点完整时续跑。不要跨 ID 或跨引擎拼接，遇残缺文件换新 ID。

## 4 · 读代码从这里开始

- `h3_cpp/src/ops41.cpp`、`ops42.cpp`：参数校验、同机互斥、分阶段调度、防覆盖。`run_fast.cpp` 管理后端子进程；`guard41.cpp`、`guard42.cpp` 分别保护解码和混合后半段。
- `h3_cpp/ops41_cond.dgl` 编码提示词；`ops41_10.dgl`、`ops41_20.dgl`、`ops42_10.dgl` 实现 20 步 Euler 的分段图。
- `h3_cpp/src/dit42.cu` 和 `op42_*`：读 GGUF、预取、Q6_K / Q8_0、cuBLASLt、注意力及采样。`decode41.cu` 和 `op41_*`：校验联合状态、分块视频 VAE、通过管道将 RGB 送至 FFmpeg。
- [计算图扩展](extras/README.md)：长片和联合音频的接口参考，不是桌面程序或新增 CLI 参数。`SHA256SUMS.txt` 列出本包其他各文件的摘要，方便传输后核对。

**资源保护**：启动时要求模型所在项目卷至少剩余 5376 MiB，监控到低于 5120 MiB 会终止任务。解码器另要求初始化后至少 2800 MiB 可用显存。系统内存、提交空间不足或显卡有其他负载时，先释放资源再试，不要绕过监控器启动子程序。
