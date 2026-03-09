PYTHON ?= python
CUDA_VISIBLE_DEVICES ?= 0
REPO_DIR := $(CURDIR)

.PHONY: download fetch-runtime build smoke-cli smoke-server serve benchmark-data benchmark-smoke benchmark-roamii

download:
	$(PYTHON) download_model.py

fetch-runtime:
	bash fetch_llama_cpp.sh

build:
	bash build_llama_cpp.sh $(REPO_DIR)/llama.cpp

smoke-cli:
	CUDA_VISIBLE_DEVICES=$(CUDA_VISIBLE_DEVICES) $(PYTHON) test_qwen3_vl.py

smoke-server:
	CUDA_VISIBLE_DEVICES=$(CUDA_VISIBLE_DEVICES) $(PYTHON) test_server_api.py

serve:
	CUDA_VISIBLE_DEVICES=$(CUDA_VISIBLE_DEVICES) bash run_llama_server.sh

benchmark-data:
	$(PYTHON) benchmark/roamii/prepare_shared_dataset.py

benchmark-smoke:
	CUDA_VISIBLE_DEVICES=$(CUDA_VISIBLE_DEVICES) $(PYTHON) benchmark/roamii/run_server_benchmark.py --launch-server --manifest benchmark/roamii/manifests/merged_all_dinov3_top1_v4_smoke16.json

benchmark-roamii:
	CUDA_VISIBLE_DEVICES=$(CUDA_VISIBLE_DEVICES) $(PYTHON) benchmark/roamii/run_server_benchmark.py --launch-server --manifest benchmark/roamii/manifests/merged_all_dinov3_top1_v4.json
