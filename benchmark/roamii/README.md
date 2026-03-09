# Roamii benchmark for `qwen3-vl-gguf-deploy`

这个目录把 `roamii` 里的 benchmark 口径冻结成了一个可迁移的部署测试集，专门用于验证当前仓库里的 `Qwen3-VL GGUF + llama.cpp` 部署结果。

## 这份 benchmark 测什么

- 指标完全沿用 `roamii/docs/benchmark_experiments.md`
  - 漏判率 = `1 - TP / N`
  - 误判率 = `FP / N`
- 固定使用 `benchmark_experiments.md` 里最终采用的 `v4` prompt
- 固定使用 `DINOv3-large + FAISS top-1` 产生的候选结果
- 当前仓库只复现 **M3 VLM 验证阶段**，不再在这里重复跑 `DINO/FAISS`

这意味着：

- `roamii` 负责生成 benchmark 口径
- `qwen3-vl-gguf-deploy` 负责在另一台机器上最快复现部署侧 benchmark

## 目录说明

- `build_manifests_from_roamii.py`：从 `roamii` 源结果生成固定 manifest
- `prepare_shared_dataset.py`：把 benchmark 图像子集整理到 `/share/shared_datasets`
- `run_server_benchmark.py`：对 `llama-server` 跑完整 benchmark
- `manifests/merged_all_dinov3_top1_v4.json`：完整 `merged_all` manifest
- `manifests/merged_all_dinov3_top1_v4_smoke16.json`：16 对快速烟测 manifest

## 数据集路径

默认固定为：

```bash
/share/shared_datasets/roamii-benchmark-frozen/merged_all
```

目录结构：

```text
/share/shared_datasets/roamii-benchmark-frozen/merged_all/
├── dataset_index.json
└── images/
    ├── 东山景区_紫金庵__2005853080230940672.jpg
    ├── 东山景区_紫金庵__2005853128134086656.jpg
    └── ...
```

这里放的是 **冻结后的 benchmark 图像子集**，用于复现 `merged_all + DINOv3 top-1 + prompt v4` 的部署测试，不是完整 `roamii` 原始训练库。

## 在当前机器准备共享数据

如果你在当前开发机上操作，可以直接执行：

```bash
python benchmark/roamii/prepare_shared_dataset.py \
  --roamii-root /data1/student/ztr/museum2/roamii \
  --output-dir /share/shared_datasets/roamii-benchmark-frozen/merged_all
```

## 另一台机器最快复现方式

### 1. 同步代码

```bash
git clone https://github.com/trzhu11/qwen3-vl-gguf-deploy.git
cd qwen3-vl-gguf-deploy
```

### 2. 同步 benchmark 数据

如果另一台机器已经挂载同一个 `/share`，这一步通常可以跳过。否则直接同步这份固定数据集：

```bash
rsync -avP <source-host>:/share/shared_datasets/roamii-benchmark-frozen/merged_all/ \
  /share/shared_datasets/roamii-benchmark-frozen/merged_all/
```

### 3. 同步模型权重

```bash
rsync -avP <source-host>:/share/shared_weights/Qwen3-VL-8B-Instruct-GGUF/ \
  /share/shared_weights/Qwen3-VL-8B-Instruct-GGUF/
```

### 4. 安装依赖并编译 runtime

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt

bash fetch_llama_cpp.sh
bash build_llama_cpp.sh
```

### 5. 先跑 16 对烟测

```bash
CUDA_VISIBLE_DEVICES=0 \
python benchmark/roamii/run_server_benchmark.py \
  --launch-server \
  --manifest benchmark/roamii/manifests/merged_all_dinov3_top1_v4_smoke16.json
```

### 6. 再跑完整 `merged_all`

```bash
CUDA_VISIBLE_DEVICES=0 \
python benchmark/roamii/run_server_benchmark.py \
  --launch-server \
  --manifest benchmark/roamii/manifests/merged_all_dinov3_top1_v4.json
```

如果服务已经单独启动好了，可以复用已有接口：

```bash
python benchmark/roamii/run_server_benchmark.py \
  --base-url http://127.0.0.1:8080 \
  --manifest benchmark/roamii/manifests/merged_all_dinov3_top1_v4.json
```

## 参考口径

`roamii/docs/benchmark_experiments.md` 中，`merged_all + DINOv3-large + prompt v4` 的参考结果为：

- `TP = 161`
- `FP = 3`
- `漏判率 = 17.01%`
- `误判率 = 1.55%`

`GGUF Q8_0 + llama.cpp` 的结果不保证与原始 `transformers` 跑法完全相同，但指标定义和 benchmark 样本集合保持一致。

