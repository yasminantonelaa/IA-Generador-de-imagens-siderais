# IA-SPACE — Gerador de Corpos Celestes com IA (Stable Diffusion + LoRA + Docker)

Sistema de geracao de imagens astronomicas a partir de descricoes textuais utilizando *Fine-Tuning* com LoRA (*Low-Rank Adaptation*) acoplado a UNet e ao Text Encoder do Stable Diffusion v1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`), com interface web em Gradio e ambiente conteinerizado via Docker.

## Estrutura do Projeto

- `src/train.py`: Coleta do dataset pela API publica da NASA (`images-api.nasa.gov`, imagens de dominio publico em 7 categorias) e treinamento com LoRA.
- `notebooks/IA_SPACE.ipynb`: O mesmo pipeline em 4 celulas para Kaggle/Colab (GPU T4).
- `src/app.py`: Interface web interativa construida com Gradio.
- `Dockerfile` & `docker-compose.yml`: Configuracao do ambiente com suporte a aceleracao via GPU NVIDIA (CUDA 12.1).
- `models/`: Diretorio mapeado via volume para armazenamento dos pesos treinados (`meu_modelo_cosmos_completo`).

## Dataset

As imagens e legendas vem da [NASA Image and Video Library](https://images.nasa.gov) nas buscas
*nebula*, *galaxy*, *saturn*, *jupiter*, *supernova*, *comet* e *star cluster* (ate 200 imagens por categoria).
Ficam apenas imagens dos centros JPL, GSFC e STScI: os demais centros trazem fotos de foguetes, lancamentos e eventos.
Cada imagem recebe recorte central 512x512 e a legenda `sks_cosmos astronomical photo, <titulo>, <primeira frase da descricao>`.

## Pre-requisitos

- Docker e Docker Compose instalados
- GPU NVIDIA com o NVIDIA Container Toolkit configurado (obrigatorio para o treino)

## Como Executar via Docker

### 1. Clonar o Repositorio
```bash
git clone git@github.com:yasminantonelaa/IA-Generador-de-imagens-siderais.git
cd IA-Generador-de-imagens-siderais
```

### 2. Construir a Imagem
```bash
docker compose build
```

### 3. Treinar o Modelo
Baixa o dataset da NASA, treina o LoRA e salva os pesos em `./models/meu_modelo_cosmos_completo`.
```bash
docker compose --profile train run --rm cosmos-train
```
Para um teste rapido com 1 epoca: `docker compose --profile train run --rm -e EPOCAS=1 cosmos-train`.

> Se o modelo ja foi treinado no Colab/Kaggle, basta copiar a pasta `meu_modelo_cosmos_completo` para `./models/` e pular este passo.

### 4. Iniciar a Interface Web
```bash
docker compose up cosmos-app
```
Acesse `http://localhost:7860`. As descricoes devem ser escritas em ingles.
Sem pesos em `./models/meu_modelo_cosmos_completo`, a interface roda com o modelo base.
