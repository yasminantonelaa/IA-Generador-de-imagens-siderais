# IA-SPACE — Gerador de Corpos Celestes com IA (Stable Diffusion + LoRA + Docker)

Sistema de geracao de imagens astronomicas a partir de descricoes textuais utilizando *Fine-Tuning* com LoRA (*Low-Rank Adaptation*) acoplado a UNet e ao Text Encoder do Stable Diffusion v1.5, com interface web em Gradio e ambiente conteinerizado via Docker.

## Estrutura do Projeto

- `src/train.py`: Pipeline de download do dataset astronomico (NASA/Hubble e Galaxy10) e treinamento com LoRA.
- `src/app.py`: Interface web interativa construida com Gradio.
- `Dockerfile` & `docker-compose.yml`: Configuracao do ambiente com suporte a aceleracao via GPU NVIDIA (CUDA 12.1).
- `models/`: Diretorio mapeado via volume para armazenamento dos pesos treinados (`meu_modelo_cosmos_completo`).

## Pre-requisitos

- Docker e Docker Compose instalados
- NVIDIA Container Toolkit configurado (para execucao acelerada em GPU)

## Como Executar via Docker

### 1. Clonar o Repositorio
```bash
git clone [https://github.com/SEU_USUARIO/IA-SPACE.git](https://github.com/SEU_USUARIO/IA-SPACE.git)
cd IA-SPACE