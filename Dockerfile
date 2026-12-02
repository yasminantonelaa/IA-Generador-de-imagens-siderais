FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Instala PyTorch com suporte CUDA 12.1
RUN pip3 install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Instala demais dependencias
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Copia os codigos-fonte e cria diretorio de modelos
COPY src/ ./src/
COPY tests/ ./tests/
RUN mkdir -p /app/models

EXPOSE 7860

CMD ["python3", "src/app.py"]