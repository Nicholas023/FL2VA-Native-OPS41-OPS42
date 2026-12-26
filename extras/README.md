# 扩展图接口 · 仅供集成

四份图来自工作台的原生后端调用，**不改变 OPS41 / OPS42 的固定 39 帧、静音命令行契约**。不包含工作台、任务编排、音频适配程序或媒体合流器。只使用固定规格命令行时，用不到本目录。

## 可变长度的联合采样

使用相同后端，通过 `-M dgl --script <图路径>` 加载，参数逐项传 `--dgl-arg key=value`。由调用者分配全新的文件名，不能把图中的 `unset` 当成共用缓存。所有路径相对于包根；不要并行写同一任务。

设目标帧数为 F（24 fps）。工作台先计算 `B = max(2, ceil((F - 5) / 17))`，对齐帧数 `A = 5 + 17B`，视频隐变量长度 `V = 2 + 5B`，音频长度 `S = ceil(40A / 24)`。例如目标 120 帧时，B=7、A=124、V=37、S=207。最后只保留目标 120 帧。

1. 用主图 `h3_cpp/ops41_cond.dgl` 得到 `file_ctx`、`file_tags`。
2. `graphs/sample10.dgl`：传入两份条件、`video_length=V`、`sound_length=S`、`seed` 和新 `file_10`。
3. `graphs/sample20.dgl`：沿用两份条件和相同的 `sound_length`，读 `file_10`，写新 `file_20`。预期联合状态为 F32 `[80,46,V,25,1]`。长片不走针对 12 个视频隐变量特化的 OPS42 后半段。
4. `graphs/video.dgl`：传 `file_20`、`frame_count=A` 和新 `avi`。该图提取视频通道，分块解码至 1280×736，调用者负责居中裁为 1280×720、截至 F 帧并封装。

## 实验性模型原声

`graphs/audio.dgl` 读取同一个 `file_20` 的最后一个通道，`frame_count` 也用 A。取 `S × 2 × 32` 个值，重排并除以 4，解码为 PCM16；`wav` 指向新的输出文件。合流和时长处理由调用者完成。

`weights` 不是未处理的原始音频文件。工作台从 `models/MiniMax-H3/FL2VA/audio_vae/` 的 F32 `model.safetensors` 及 `config.json` 准备临时副本：按第 0 维逐行合并 `.weight_g`、`.weight_v` 为 `.weight`（`g × v / ||v||₂`），保留其他张量，并加入 `latents_mean`、`latents_std` 两个长度 32 的 F32 向量。不要覆盖原权重。若未实现该适配，跳过此图。
