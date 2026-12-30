# later CUDA builds of PyTorch drop Pascal
FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-devel

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY cuda/ ./cuda/
COPY src/ ./src/
COPY frontend/ ./frontend/

# there is no GPU at build time, so the targets are listed by hand
ENV TORCH_CUDA_ARCH_LIST="6.0;6.1;7.0;7.5;8.0;8.6;8.9;9.0+PTX"
ENV TORCH_EXTENSIONS_DIR=/app/.kernels
RUN python -c "from src import kernels; assert kernels._load() is not None, 'CUDA kernels failed to build'"

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
