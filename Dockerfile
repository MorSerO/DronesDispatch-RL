FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /workspace

COPY requirements-runtime.txt ./
RUN python -m pip install --no-cache-dir -r requirements-runtime.txt

COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN python -m pip install --no-cache-dir --no-deps --no-build-isolation .

COPY configs/ ./configs/
COPY examples/ ./examples/

RUN python -c "import torch, dronesim; assert torch.__version__.startswith('2.11.0'); print(dronesim.__version__, torch.__version__)"

CMD ["dronesim-train", "--config", "configs/train_20m.yaml", "--device", "cuda:0"]
