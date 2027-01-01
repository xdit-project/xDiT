# CFG 并行

[English](cfg_parallel.md)

无分类器引导（CFG）组合正向和负向提示词的预测结果。
`--use_cfg_parallel` 将 rank 分配到两个预测分支，收集预测后再执行
引导运算和 scheduler 更新。CFG 并行度固定为 2。

[![两个 CFG 分支独立计算预测，收集结果后执行引导运算](../assets/cfg-parallel.svg)](../assets/cfg-parallel.svg)

Z-Image 支持 CFG 并行，默认 guidance scale 为 4：

```bash
xdit --model Z-Image --use_cfg_parallel \
    --prompt "A cat running in a garden"
```

此命令启动两个 rank。添加 `--ulysses_degree 4` 后启动八个 rank，
每个 CFG 分支使用四个序列并行 rank。支持的组合见
[混合并行布局](hybrid.md)和[模型能力表](../runner/models.md)。

只有两个预测分支都启用时，才应使用 CFG 并行。Z-Image-Turbo 和
FLUX.1-dev 不支持此选项：Turbo 默认关闭 CFG，FLUX 则使用 guidance
embedding，而不是两个独立分支。单个 rank 也可以执行普通 CFG；并行收益
取决于工作负载和通信成本。Z-Image 需要 Diffusers 0.36 或更新版本。

不使用 CFG 并行时，Z-Image 把提示词和负向提示词合成一个批次，并让注意力忽略
较短提示词的填充。Ring 注意力、`--use_fp8_comms` 和稀疏注意力后端做不到这一点：
两个提示词填充后的长度（32 个 token 的倍数）不同时，运行会报错停止，
使用 `--use_cfg_parallel` 可以避免。
