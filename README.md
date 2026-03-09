# Qwen3-VL-8B 官方 GGUF 单卡部署

这个仓库用于把 `Qwen3-VL-8B-Instruct` 的官方 `GGUF Q8_0` 版本迁移到另一台机器上，目标是单卡部署，并优先把显存预算控制在 `16GB` 左右。

当前方案基于：
- 官方模型仓库：`Qwen/Qwen3-VL-8B-Instruct-GGUF`
- 主模型：`Qwen3VL-8B-Instruct-Q8_0.gguf`
- 视觉 projector：`mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf`
- 推理框架：`llama.cpp`

## 仓库内容

- `download_model.py`：从 `ModelScope` 或 `Hugging Face` 下载官方 GGUF 权重
- `fetch_llama_cpp.sh`：优先从 `Gitee` 拉取 `llama.cpp`，失败再试 `GitHub`
- `build_llama_cpp.sh`：编译 `llama-server` 和 `llama-mtmd-cli`
- `run_llama_server.sh`：启动服务端
- `run_mtmd_cli.sh`：命令行单图推理
- `test_qwen3_vl.py`：CLI 烟测
- `test_server_api.py`：HTTP API 烟测
- `Makefile`：常用命令入口

## 推荐目录

默认模型目录是：

```bash
/share/shared_weights/Qwen3-VL-8B-Instruct-GGUF
```

如果你的机器没有 `/share/shared_weights`，可以改用别的目录，例如：

```bash
export QWEN3_VL_GGUF_DIR=/data/models/Qwen3-VL-8B-Instruct-GGUF
```

## 环境要求

建议：
- Linux
- Python `3.10+`
- CUDA Toolkit `12.1+`
- CMake
- GCC / G++
- 单卡 NVIDIA GPU

目标卡是 `3090`。如果你要严格压在 `16GB` 左右，建议从下面这组参数起步：
- `CTX_SIZE=4096`
- `BATCH_SIZE=256`
- `UBATCH_SIZE=128`
- `PARALLEL=1`
- `MMPROJ=Q8_0`

## 一台新机器上的完整部署步骤

### 1. 建立 GitHub 仓库

在 GitHub 网页端创建一个新仓库，例如：
- 仓库名：`qwen3-vl-gguf-deploy`
- 可见性：`Private` 或 `Public`
- 不要勾选自动生成 `README`、`.gitignore`、`LICENSE`

### 2. 把本地代码整理成独立仓库并推送

在当前机器执行：

```bash
cd /data1/student/ztr/museum2/qwen3-vl-gguf-deploy
git init
git add .
git commit -m "Initial Qwen3-VL GGUF deployment toolkit"
git branch -M main
git remote add origin <你的仓库地址>
git push -u origin main
```

如果你的远程仓库地址是 HTTPS，例如：

```bash
git remote add origin https://github.com/<yourname>/qwen3-vl-gguf-deploy.git
```

如果你用 SSH，例如：

```bash
git remote add origin git@github.com:<yourname>/qwen3-vl-gguf-deploy.git
```

### 3. 在 3090 机器上拉代码

```bash
git clone <你的仓库地址>
cd qwen3-vl-gguf-deploy
```

### 4. 创建 Python 环境并安装依赖

推荐：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

### 5. 下载模型权重

默认从 `ModelScope` 下载：

```bash
python download_model.py
```

如果你想手动指定目录：

```bash
python download_model.py \
  --target-dir /share/shared_weights/Qwen3-VL-8B-Instruct-GGUF
```

如果你的 3090 机器网络更适合直接拷权重，也可以从当前机器把以下两个文件同步过去：

```bash
/share/shared_weights/Qwen3-VL-8B-Instruct-GGUF/Qwen3VL-8B-Instruct-Q8_0.gguf
/share/shared_weights/Qwen3-VL-8B-Instruct-GGUF/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf
```

### 6. 拉取并编译 llama.cpp

```bash
bash fetch_llama_cpp.sh
bash build_llama_cpp.sh $(pwd)/llama.cpp
```

如果你的 `cmake` 或 `nvcc` 路径不一样，可以覆盖环境变量：

```bash
CMAKE_BIN=/path/to/cmake \
CUDA_BIN_DIR=/usr/local/cuda/bin \
CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda \
bash build_llama_cpp.sh $(pwd)/llama.cpp
```

### 7. 先跑 CLI 烟测

```bash
CUDA_VISIBLE_DEVICES=0 python test_qwen3_vl.py
```

预期输出里应包含：

```text
blue
Smoke test passed.
```

### 8. 再跑服务端 API 烟测

```bash
CUDA_VISIBLE_DEVICES=0 python test_server_api.py
```

这个脚本会：
- 启动本地 `llama-server`
- 调用 `/v1/chat/completions`
- 用一张蓝色测试图做多模态请求
- 验证返回里是否包含 `blue`

### 9. 正式启动服务

```bash
CUDA_VISIBLE_DEVICES=0 bash run_llama_server.sh
```

默认服务地址：

```bash
http://0.0.0.0:8080
```

## 显存控制建议

如果你要尽量贴近 `16GB` 预算，先用默认值：

```bash
CUDA_VISIBLE_DEVICES=0 \
CTX_SIZE=4096 \
BATCH_SIZE=256 \
UBATCH_SIZE=128 \
PARALLEL=1 \
bash run_llama_server.sh
```

如果还是超显存，按这个顺序收紧：

1. `CTX_SIZE=2048`
2. `BATCH_SIZE=128`
3. `UBATCH_SIZE=64`
4. 保持 `PARALLEL=1`

示例：

```bash
CUDA_VISIBLE_DEVICES=0 \
CTX_SIZE=2048 \
BATCH_SIZE=128 \
UBATCH_SIZE=64 \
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

如果要指定卡号：

```bash
CUDA_VISIBLE_DEVICES=0 make smoke-cli
CUDA_VISIBLE_DEVICES=0 make serve
```

## 故障排查

### 1. `github.com` 不通

优先使用：

```bash
bash fetch_llama_cpp.sh
```

这个脚本会先走 `Gitee` 镜像。

### 2. `CUDA` 没初始化成功

先检查：

```bash
nvidia-smi
nvcc --version
```

然后确认是不是在受限沙箱里运行。很多情况下需要在正常 shell 里直接执行，而不是受限环境。

### 3. `ModelScope` 下载慢或失败

可以改成直接从 Hugging Face 下载：

```bash
python download_model.py --source huggingface
```

### 4. 服务起来了但显存比预期高

先把：
- `CTX_SIZE`
- `BATCH_SIZE`
- `UBATCH_SIZE`

降下来，再看 `nvidia-smi`。

## 当前已验证结论

这套部署方案已经在当前机器上跑通：
- `llama-mtmd-cli` 烟测通过
- `llama-server` OpenAI 兼容接口烟测通过
- `Q8_0` 主模型 + `Q8_0` projector 可以稳定加载到单卡 GPU 上

如果你要把这套方案迁移到 3090，优先保持这份仓库结构不变，只调整：
- CUDA 工具链路径
- `QWEN3_VL_GGUF_DIR`
- `CUDA_VISIBLE_DEVICES`
- 显存相关参数
