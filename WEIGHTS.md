# 模型与后端布局

只编译源码无需本页文件。**本包不含任何权重、模型索引、分词器、第三方库或可执行文件。** 运行下列示例的前提是从有权使用的来源取得对应组件。路径相对于解压后的项目根目录，不要多套一层 `bin` 或模型目录。

```text
h3_cpp/build/
  fl2va_dit_q6k_q8.gguf                 已按后端布局重排的混合量化主干
models/MiniMax-H3/FL2VA/
  text_encoder/
    model.safetensors.index.json
    model-00001-of-00014.safetensors    直到 00014，索引与分片须配套
  video_vae/model.safetensors           原始 F32，非半精度替代版
work/upstream/sdrelease/bin/
  sd-cli.exe                            及同一版本的整套配套运行库
  stable-diffusion.dll
  ggml.dll
  ggml-base.dll
  ggml-cuda.dll
  ...
tools/ffmpeg.exe                        或使用 --ffmpeg 指定其他位置
```

## 路线 A · 已有兼容成品权重

复制或按自己的存储方案放置以下文件，回到根目录运行 `check.cmd`。不要再次执行转换或重排。

| 组件 | 约束 | 文件数据量（字节） |
| --- | --- | ---: |
| 文本编码器 | 原版 FL2VA Qwen3-VL-32B，5120 维，14 片，索引 1058 项 | 66,714,912,872 |
| 视频 VAE | FL2VA 原始 F32 | 10,415,548,320 |
| 主干 | GGUF v3，535 张量，Q6_K / Q8_0 混合精度，52 处 QKV 已重排 | 31,330,787,200 |

共 16 个权重文件（约 101.01 GiB），不计索引和外部程序。建议保留原模型的配套配置。**相同大小不能证明行顺序正确**。不要以其他通用 GGUF、图片版 INT8 文本模型或未经核实的同名文件替换。可选原声图另需配套音频 VAE 与配置，见 [扩展说明](extras/README.md)。

## 路线 B · 只有原始模型，需要自行生成专用主干

仅在全新、独立、可写的目录中操作，不要在已有成品主干的目录运行。使用与 [主说明](README.md) 一致的 sd.cpp 版本，先完成 `build.cmd`。原始 `models/MiniMax-H3/FL2VA/transformer/` 须包含 `model.safetensors.index.json` 和全部 13 个 BF16 分片（535 张量）。除原模型及其余运行资产外，另留至少 45 GB 空闲。

1. 以下在 **Git Bash** 中从项目根运行。脚本仅转换主干，拒绝覆盖同名 GGUF；第二条是**重排前**对原始分片的抽样比对。每条成功后再继续。

```bash
bash h3_cpp/convert_fl2va.sh
h3_cpp/build/check_fl2va.exe h3_cpp/build/fl2va_dit_q6k_q8.gguf models/MiniMax-H3/FL2VA/transformer
```

2. 仍在项目根执行下列步骤。`plan` 只解析布局；应有 52 处。`backup` 只对**刚刚新转换、未经重排**的文件执行一次，创建约 4.85 GiB 的 `h3_cpp/build/qkv_original.v1.bin`。`apply` **原地修改新 GGUF**，不是推理步骤。确认备份成功且属于同一个 GGUF，再执行 `apply`。

```bash
h3_cpp/build/repack_qkv.exe plan
h3_cpp/build/repack_qkv.exe backup
h3_cpp/build/repack_qkv.exe apply
h3_cpp/build/repack_qkv.exe status
```

3. 最后的 `status` 对照匹配的备份，期望 `raw=0 reordered=52 other=0 writes=0`。出现 `other`、尺寸不符或备份来源不确定时立即停止。备份只用于重排核验和恢复，正常推理不读取它；没有原配备份时，不能凭文件大小确认来源不明的成品已正确重排。

原因：原始主干逐头保存 Q/K/V（`[56,3,128,5376]`），对应后端按连续的 Q、K、V 段读取（`[3,56,128,5376]`）。工具对 50 个主干矩阵和 2 个细化层矩阵按各自布局整行移动编码数据，不重新量化，不改原始分片。错误的布局即使能通过文件预检，也可能只生成灰噪声。
