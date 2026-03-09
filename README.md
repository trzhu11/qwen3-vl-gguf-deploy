# Qwen3-VL-8B 官方 GGUF 单卡部署

这个仓库用于把 `Qwen3-VL-8B-Instruct` 的官方 `GGUF Q8_0` 版本迁移到另一台机器上，目标是在单卡上部署，并优先把显存预算压到 `16GB` 左右，适合迁移到 `3090`。

当前方案固定为官方权重，不做自定义量化：
- 官方仓库：`Qwen/Qwen3-VL-8B-Instruct-GGUF`
- 主模型：`Qwen3VL-8B-Instruct-Q8_0.gguf`
- 视觉 projector：`mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf`
- 推理框架：`llama.cpp`
- 默认权重目录：`/share/shared_weights/Qwen3-VL-8B-Instruct-GGUF`

## 这份仓库里有什么

- `download_model.py`：从 `ModelScope` 下载官方 GGUF 权重
- `fetch_llama_cpp.sh`：优先从 `Gitee` 拉取 `llama.cpp`，失败再试 `GitHub`
- `build_llama_cpp.sh`：自动查找 `cmake` / `nvcc` 并编译 `llama-server`、`llama-mtmd-cli`
- `run_llama_server.sh`：启动 OpenAI 兼容接口
- `run_mtmd_cli.sh`：单图命令行推理
- `test_qwen3_vl.py`：CLI 烟测
- `test_server_api.py`：HTTP API 烟测
- `benchmark/roamii/`：冻结自 `roamii` 的部署侧 benchmark
- `Makefile`：常用命令入口

仓库不会包含这些大文件：
- 模型权重
- `llama.cpp` 源码
- 编译产物
- Python 虚拟环境

## 已验证结论

这套方案已经在当前机器上跑通：
- `llama-mtmd-cli` 烟测通过
- `llama-server` 的 `/v1/chat/completions` 烟测通过
- 返回内容稳定包含 `blue`
- `Q8_0` 主模型 + `Q8_0` projector 可以单卡加载

一组已经验证过的服务参数：

```bash
CTX_SIZE=4096
BATCH_SIZE=256
UBATCH_SIZE=128
PARALLEL=1
```

对应的显存拆分日志里，核心数字大约是：

```text
self 8321 = model 7669 + context 576 + compute 76
```

这说明目标“单卡 16GB 左右部署”是可行的。

## 最短迁移路径

如果你只是想最快把当前方案搬到另一台 `3090`，按下面顺序做：

1. 在 GitHub 建一个空仓库
2. 在当前机器把这个目录 push 上去
3. 在 3090 机器 clone 代码
4. 在 3090 机器下载或同步权重到 `/share/shared_weights/`
5. 拉取并编译 `llama.cpp`
6. 跑 CLI / HTTP 烟测
7. 正式启动服务

下面是完整命令。

## 第 1 部分：在 GitHub 创建远程仓库

在 GitHub 网页端创建一个空仓库，例如：
- 仓库名：`qwen3-vl-gguf-deploy`
- 可见性：`Private` 或 `Public`
- 不要勾选自动生成 `README`、`.gitignore`、`LICENSE`

创建完成后，你会拿到一个远程地址，格式通常是下面两种之一：

HTTPS：

```bash
https://github.com/<yourname>/qwen3-vl-gguf-deploy.git
```

SSH：

```bash
git@github.com:<yourname>/qwen3-vl-gguf-deploy.git
```

## 第 2 部分：把当前机器上的代码 push 到 GitHub

当前这份目录已经是一个独立 git 仓库，并且已经有首个提交。你现在只需要绑定远程并 push。

### 2.1 进入仓库

```bash
cd /data1/student/ztr/museum2/qwen3-vl-gguf-deploy
```

### 2.2 检查本地状态

```bash
git status
git log --oneline -1
```

预期你会看到当前分支是 `main`，并且已经有初始化提交。

### 2.3 如果 GitHub 网络不稳定，先开代理

```bash
source /data1/student/ztr/opt/clashctl/script/cmd/clashctl.sh
clashon
```

### 2.4 绑定远程仓库

如果之前没有设置过远程：

```bash
git remote add origin <你的仓库地址>
```

如果已经设置过远程但地址不对：

```bash
git remote set-url origin <你的仓库地址>
```

例如使用 HTTPS：

```bash
git remote add origin https://github.com/<yourname>/qwen3-vl-gguf-deploy.git
```

例如使用 SSH：

```bash
git remote add origin git@github.com:<yourname>/qwen3-vl-gguf-deploy.git
```

### 2.5 推送到 GitHub

```bash
git push -u origin main
```

如果你使用 HTTPS，GitHub 现在通常要求使用 `Personal Access Token`，而不是账户密码。

## 第 3 部分：在 3090 机器上拉代码

### 3.1 clone 仓库

```bash
git clone <你的仓库地址>
cd qwen3-vl-gguf-deploy
```

如果 3090 机器访问 GitHub 也不稳定，可以先开代理再 clone：

```bash
source /data1/student/ztr/opt/clashctl/script/cmd/clashctl.sh
clashon
git clone <你的仓库地址>
cd qwen3-vl-gguf-deploy
```

### 3.2 创建 Python 环境并安装依赖

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

## 第 4 部分：把权重放到 `/share/shared_weights/`

默认目录固定为：

```bash
/share/shared_weights/Qwen3-VL-8B-Instruct-GGUF
```

### 方案 A：在 3090 机器上直接从 ModelScope 下载

```bash
python download_model.py
```

如果你想显式指定目录：

```bash
python download_model.py \
  --target-dir /share/shared_weights/Qwen3-VL-8B-Instruct-GGUF
```

### 方案 B：从当前机器直接同步权重到 3090

当前机器上的权重路径是：

```bash
/share/shared_weights/Qwen3-VL-8B-Instruct-GGUF/Qwen3VL-8B-Instruct-Q8_0.gguf
/share/shared_weights/Qwen3-VL-8B-Instruct-GGUF/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf
```

可以直接同步整个目录：

```bash
rsync -avP /share/shared_weights/Qwen3-VL-8B-Instruct-GGUF/ <user>@<3090-host>:/share/shared_weights/Qwen3-VL-8B-Instruct-GGUF/
```

同步后，在 3090 机器检查：

```bash
ls -lh /share/shared_weights/Qwen3-VL-8B-Instruct-GGUF
```

## 第 5 部分：拉取并编译 llama.cpp

### 5.1 拉源码

```bash
bash fetch_llama_cpp.sh
```

这个脚本会优先尝试：
- `Gitee`
- `GitHub`

### 5.2 编译

默认情况下，脚本会自动从系统里找 `cmake` 和 `nvcc`：

```bash
bash build_llama_cpp.sh
```

如果你的 CUDA 或 cmake 不在标准位置，可以手动指定：

```bash
CMAKE_BIN=/path/to/cmake \
CUDA_BIN_DIR=/usr/local/cuda/bin \
CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda \
bash build_llama_cpp.sh
```

编译成功后，二进制通常在：

```bash
./llama.cpp/build/bin/llama-server
./llama.cpp/build/bin/llama-mtmd-cli
```

## 第 6 部分：先做烟测

### 6.1 CLI 烟测

```bash
CUDA_VISIBLE_DEVICES=0 python test_qwen3_vl.py
```

预期输出包含：

```text
blue
Smoke test passed.
```

### 6.2 HTTP API 烟测

```bash
CUDA_VISIBLE_DEVICES=0 python test_server_api.py
```

这个脚本会自动：
- 启动本地 `llama-server`
- 轮询 `/health`
- 调用 `/v1/chat/completions`
- 用一张蓝色测试图做多模态请求
- 验证返回里是否包含 `blue`

## 第 7 部分：跑 Roamii benchmark

如果你要在另一台机器上验证当前 `GGUF + llama.cpp` 部署的图像对判断能力，直接使用 `benchmark/roamii`。

默认 benchmark 数据目录：

```bash
/share/shared_datasets/roamii-benchmark-frozen/merged_all
```

建议顺序：

```bash
# 1) 准备共享 benchmark 数据（当前开发机执行一次即可）
python benchmark/roamii/prepare_shared_dataset.py \
  --roamii-root /data1/student/ztr/museum2/roamii \
  --output-dir /share/shared_datasets/roamii-benchmark-frozen/merged_all

# 2) 另一台机器同步数据
rsync -avP <source-host>:/share/shared_datasets/roamii-benchmark-frozen/merged_all/ \
  /share/shared_datasets/roamii-benchmark-frozen/merged_all/

# 3) 先跑 16 对烟测
CUDA_VISIBLE_DEVICES=0 python benchmark/roamii/run_server_benchmark.py \
  --launch-server \
  --manifest benchmark/roamii/manifests/merged_all_dinov3_top1_v4_smoke16.json

# 4) 再跑完整 merged_all
CUDA_VISIBLE_DEVICES=0 python benchmark/roamii/run_server_benchmark.py \
  --launch-server \
  --manifest benchmark/roamii/manifests/merged_all_dinov3_top1_v4.json
```

这个 benchmark 的指标口径与 `roamii/docs/benchmark_experiments.md` 保持一致：

- 漏判率 = `1 - TP/N`
- 误判率 = `FP/N`

更多说明见：`benchmark/roamii/README.md`

## 第 8 部分：正式启动服务

先用这组参数起步，这组是当前已经验证过的：

```bash
CUDA_VISIBLE_DEVICES=0 \
CTX_SIZE=4096 \
BATCH_SIZE=256 \
UBATCH_SIZE=128 \
PARALLEL=1 \
bash run_llama_server.sh
```

默认监听地址：

```bash
http://0.0.0.0:8080
```

如果你需要改端口：

```bash
CUDA_VISIBLE_DEVICES=0 PORT=8081 bash run_llama_server.sh
```

## 显存控制建议

如果你希望尽量贴近 `16GB` 预算，建议按这个顺序调小：

1. `CTX_SIZE=2048`
2. `BATCH_SIZE=128`
3. `UBATCH_SIZE=64`
4. 保持 `PARALLEL=1`

例如：

```bash
CUDA_VISIBLE_DEVICES=0 \
CTX_SIZE=2048 \
BATCH_SIZE=128 \
UBATCH_SIZE=64 \
PARALLEL=1 \
bash run_llama_server.sh
```

## 常用命令

```bash
make download
make fetch-runtime
make build
make smoke-cli
make smoke-server
make serve
```

指定卡号：

```bash
CUDA_VISIBLE_DEVICES=0 make smoke-cli
CUDA_VISIBLE_DEVICES=0 make serve
```

## 故障排查

### 1. `github.com` 访问不稳定

先开代理：

```bash
source /data1/student/ztr/opt/clashctl/script/cmd/clashctl.sh
clashon
```

另外，`fetch_llama_cpp.sh` 会优先使用 `Gitee` 镜像。

### 2. `ModelScope` 下载失败

可以重试，或者切到 Hugging Face：

```bash
python download_model.py --source huggingface
```

### 3. `cmake` 找不到

确认：

```bash
which cmake
cmake --version
```

如果不在 PATH，显式传入：

```bash
CMAKE_BIN=/path/to/cmake bash build_llama_cpp.sh
```

### 4. `nvcc` 找不到

确认：

```bash
which nvcc
nvcc --version
```

如果不在 PATH，显式传入：

```bash
CUDA_BIN_DIR=/usr/local/cuda/bin \
CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda \
bash build_llama_cpp.sh
```

### 5. 服务起来了但显存更高

优先降低这三个参数：
- `CTX_SIZE`
- `BATCH_SIZE`
- `UBATCH_SIZE`

然后再观察：

```bash
nvidia-smi
```

## 建议的迁移原则

为了保证两台机器行为一致，迁移时尽量不要改这些东西：
- 仓库结构
- 模型文件名
- 权重目录结构
- 默认测试脚本

优先只改这些变量：
- `CUDA_VISIBLE_DEVICES`
- `QWEN3_VL_GGUF_DIR`
- `PORT`
- `CTX_SIZE`
- `BATCH_SIZE`
- `UBATCH_SIZE`
- `PARALLEL`
