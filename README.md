# IA-SPACE — Gerador de Corpos Celestes com IA

> Você escreve um texto, por exemplo *"a red nebula with young blue stars"*, e o IA-SPACE gera uma **imagem do espaço com cara de foto de telescópio**.

O projeto ajusta o **Stable Diffusion 1.5** com a técnica **LoRA**, usando **1.155 fotos reais da NASA**. A interface web é feita em **Gradio**, o ambiente é empacotado em **Docker** e os treinos ficam registrados no **MLflow**.

| | |
|---|---|
| **Modelo base** | [`stable-diffusion-v1-5/stable-diffusion-v1-5`](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) |
| **Técnica de ajuste** | LoRA (*Low-Rank Adaptation*) na UNet e no codificador de texto (CLIP) |
| **Dados** | [NASA Image and Video Library](https://images.nasa.gov), domínio público |
| **Treino** | Kaggle, GPU T4 |
| **Stack** | Python, PyTorch, diffusers, peft, Gradio, Docker, pytest, MLflow |

---

## Sumário

1. [Como funciona, em 1 minuto](#1-como-funciona-em-1-minuto)
2. [Estrutura do projeto](#2-estrutura-do-projeto)
3. [Dados: arquitetura medalhão](#3-dados-arquitetura-medalhão-bronze--silver--gold)
4. [Modelo: LoRA e softmax](#4-modelo-lora-e-softmax)
5. [Treino e resultados](#5-treino-e-resultados)
6. [Como executar com Docker](#6-como-executar-com-docker)
7. [Testes](#7-testes)
8. [Registro de experimentos com MLflow](#8-registro-de-experimentos-com-mlflow)
9. [Pipeline de MLOps](#9-pipeline-de-mlops)
10. [Dificuldades e como foram resolvidas](#10-dificuldades-e-como-foram-resolvidas)
11. [Limitações e próximos passos](#11-limitações-e-próximos-passos)

---

## 1. Como funciona, em 1 minuto

Um **modelo de difusão** gera imagens "limpando ruído":

1. Ele começa de um **ruído aleatório**, como o chuvisco de uma TV fora do ar.
2. A cada passo, uma rede neural chamada **UNet** prevê qual parte daquilo é ruído e remove um pouco.
3. Depois de uns 30 passos, sobra uma imagem.

Três peças trabalham juntas:

| Peça | O que faz |
|---|---|
| **CLIP** | Transforma o texto em números que a UNet entende |
| **UNet** | Prevê o ruído a remover em cada passo, guiada pelo texto |
| **VAE** | Comprime a imagem num "rascunho" de 64×64 e depois a expande para 512×512, economizando memória |

**Por que treinar?** O SD 1.5 já sabe desenhar uma nebulosa, mas o resultado parece **ilustração**, porque ele aprendeu com imagens variadas da internet. O objetivo do IA-SPACE é ensinar o **estilo de foto real** das agências espaciais.

> Escreva as descrições **em inglês**: o CLIP do SD 1.5 foi treinado em inglês.

---

## 2. Estrutura do projeto

```
IA-SPACE/
├── src/
│   ├── train.py              # coleta os dados da NASA e treina a LoRA
│   ├── app.py                # interface web (Gradio) que gera as imagens
│   └── registrar_mlflow.py   # registra os treinos no MLflow
├── tests/
│   └── test_dados.py         # 11 testes da camada de dados (pytest)
├── notebooks/
│   └── IA_SPACE.ipynb        # o mesmo pipeline, em células, para rodar no Kaggle/Colab
├── models/                   # pesos treinados (não vão para o Git; mapeados via volume)
├── Dockerfile                # imagem com CUDA 12.1 + PyTorch 2.5.1
├── docker-compose.yml        # 3 serviços: app (GPU), treino (GPU) e app (CPU)
└── requirements.txt          # dependências, com versões travadas
```

---

## 3. Dados: arquitetura medalhão (bronze → silver → gold)

O tratamento dos dados é organizado em **três camadas**. Cada camada recebe o resultado da anterior e entrega um dado mais limpo.

```mermaid
flowchart LR
    A[API da NASA] --> B[🥉 Bronze<br/>dado cru]
    B --> C[🥈 Silver<br/>dado limpo]
    C --> D[🥇 Gold<br/>pronto para treinar]
    D --> E[Treino LoRA]
```

| Camada | O que contém | O que é feito |
|---|---|---|
| **🥉 Bronze** (dado cru) | Metadados em JSON + imagem original | 7 buscas na API: *nebula, galaxy, saturn, jupiter, supernova, comet, star cluster* (até 200 por categoria). Ingestão em batch, com 8 downloads em paralelo e nova tentativa automática em erro temporário (429, 5xx). |
| **🥈 Silver** (dado limpo) | Só imagens válidas e únicas | Aceita apenas os centros **JPL, GSFC e STScI**, porque os outros trazem fotos de foguetes e eventos (buscar *saturn* trazia até o foguete Saturn V). Remove duplicatas pelo `nasa_id` e descarta imagens menores que **256 px**. |
| **🥇 Gold** (pronto para treinar) | **1.155 pares imagem + legenda** (~0,9 GB) | Recorte central **512×512**, sem achatar planetas. Legenda sem HTML e créditos, dentro do limite de 77 tokens do CLIP, com a palavra-gatilho `sks_cosmos`: `sks_cosmos astronomical photo, <título>, <primeira frase da descrição>` |

> As camadas são **etapas do pipeline** dentro de `src/train.py` (`buscar_itens` → `baixar_imagem` → `coletar_dataset`), e não pastas separadas em disco. O volume (~0,9 GB) cabe na memória, por isso não foi necessário usar Spark.

---

## 4. Modelo: LoRA e softmax

### O que é LoRA

Retreinar o SD 1.5 inteiro significaria ajustar **~1 bilhão de parâmetros**, com muita GPU e um arquivo final de 4 GB.

A **LoRA** parte de uma observação: o ajuste necessário costuma ser simples. Então ela:

1. **congela** a matriz original de pesos `W`;
2. aprende só **duas matrizes finas**, `B` e `A`;
3. soma o produto delas à matriz original:

```
W' = W + B · A
```

**Exemplo:** se `W` tem 768 × 768 (589.824 números) e o *rank* é 8, então `B` é 768 × 8 e `A` é 8 × 768. Juntas, têm só **12.288 números treináveis, cerca de 2% de W**.

Como `B` começa com zeros, no início do treino `B · A = 0` e o modelo é idêntico ao original. O treino só **adiciona** o estilo novo.

**No IA-SPACE:**

| Onde | Camadas | Rank (r) | Alpha |
|---|---|---|---|
| UNet | `to_q`, `to_k`, `to_v`, `to_out.0` | 16 | 32 |
| CLIP | `q_proj`, `k_proj`, `v_proj`, `out_proj` | 8 | 16 |

Resultado: **3,78 milhões de parâmetros treinados (0,35% do modelo)** e um arquivo de pesos de **15 MB**, em vez de 4 GB.

### Onde entra o softmax

A LoRA foi colocada nas **camadas de atenção**. É ali que cada região da imagem decide **a quais palavras do texto prestar atenção**:

```
Atenção = softmax(Q · Kᵀ / √d) · V
```

- **Q (query):** a "pergunta" de cada região da imagem.
- **K (key):** a "chave" de cada palavra do prompt.
- **Q · K** dá uma **nota de afinidade**, que pode ser qualquer número.
- O **softmax** transforma essas notas em **pesos positivos que somam 100%**:

```
softmax(zᵢ) = e^zᵢ / Σ e^zⱼ
```

**Exemplo numérico** para o prompt *"red nebula stars"*:

| Palavra | Nota (Q·K) | eˣ | Peso |
|---|---|---|---|
| red | 2,0 | 7,39 | **66%** |
| nebula | 1,0 | 2,72 | **24%** |
| stars | 0,1 | 1,11 | **10%** |
| | | soma = 11,21 | 100% |

Essa região da imagem vai ser desenhada principalmente **vermelha**. A divisão por `√d` evita notas enormes, que fariam o softmax dar quase 100% para uma única palavra.

**A ligação:** a LoRA ajusta justamente **Q, K e V**. Ou seja, ela **muda as notas que entram no softmax** e, com isso, para onde cada região da imagem "olha".

> ⚠️ O softmax aqui **não é a camada de saída**. O modelo não classifica nada: ele prevê o ruído, e a função de perda é **MSE** (erro quadrático médio).

---

## 5. Treino e resultados

**Como o treino funciona** (o inverso da geração):

```
forward   foto real + ruído sorteado → UNet tenta prever o ruído
loss      MSE(ruído previsto, ruído real)
backward  o gradiente atualiza SÓ os adaptadores LoRA (AdamW)
```

**Configuração final:**

| Hiperparâmetro | Valor |
|---|---|
| Épocas | 5 |
| Batch | 2 (× 2 de acumulação de gradiente) |
| Taxa de aprendizado | 5e-5 na UNet · 1e-5 no CLIP |
| Agenda | cosine com aquecimento (*warmup*) de 5% |
| Precisão dos pesos LoRA | fp32 (em fp16 surgiam NaN e imagens pretas) |
| Parada automática | interrompe se a loss passar de **1,5×** a melhor época |
| GPU | Kaggle T4 |

**Loss média por época:**

| Época | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Loss | **0,1359** ✅ | 0,1386 | 0,1461 | 0,1516 | 0,1425 |

A época 1 teve a menor loss e foi a escolhida. O treino guarda cada época e copia a melhor para a pasta final.

**O treino que não funcionou:** com taxa de aprendizado **1e-4 fixa por 10 épocas**, a loss foi de **0,14 para 0,85** e as imagens viraram ruído colorido. Os passos eram grandes demais por milhares de iterações, principalmente no CLIP, que afeta todos os prompts. A correção foi usar taxas menores, agenda cosine e parada automática. As duas configurações estão registradas e comparadas no [MLflow](#8-registro-de-experimentos-com-mlflow).

---

## 6. Como executar com Docker

### Pré-requisitos

- **Docker** e **Docker Compose** instalados.
- Para treinar ou gerar rápido: **GPU NVIDIA** com o [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).
- Sem GPU NVIDIA dá para rodar a interface no **perfil CPU** (passo 4b), mas a geração fica bem mais lenta.

### Passo 1: clonar o repositório

```bash
git clone https://github.com/yasminantonelaa/IA-Generador-de-imagens-siderais.git
cd IA-Generador-de-imagens-siderais
```

### Passo 2: construir a imagem

```bash
docker compose build                 # serviços com GPU
docker compose --profile cpu build   # serviço em CPU
```

### Passo 3: treinar o modelo (precisa de GPU)

Baixa o dataset da NASA, treina a LoRA e salva os pesos em `./models/meu_modelo_cosmos_completo`:

```bash
docker compose --profile train run --rm cosmos-train
```

Para um teste rápido com 1 época:

```bash
docker compose --profile train run --rm -e EPOCAS=1 cosmos-train
```

> 💡 **Já treinou no Kaggle?** Basta copiar a pasta `meu_modelo_cosmos_completo` (com o arquivo `pytorch_lora_weights.safetensors`) para `./models/` e pular este passo.

### Passo 4a: abrir a interface (com GPU)

```bash
docker compose up cosmos-app
```

### Passo 4b: abrir a interface (sem GPU)

```bash
docker compose --profile cpu up cosmos-app-cpu
```

Acesse **http://localhost:7860**, escreva a descrição em inglês e ajuste:

- **guidance scale:** quanto a imagem deve seguir o texto;
- **passos:** quantas etapas de remoção de ruído;
- **seed:** o ruído inicial. A mesma seed com o mesmo texto gera a mesma imagem.

Sem pesos em `./models/meu_modelo_cosmos_completo`, a interface roda com o modelo base.

### Os 3 serviços do `docker-compose.yml`

| Serviço | Perfil | Para quê |
|---|---|---|
| `cosmos-app` | padrão | Interface web com GPU |
| `cosmos-train` | `train` | Coleta dos dados + treino da LoRA (GPU) |
| `cosmos-app-cpu` | `cpu` | Interface web sem GPU, para máquinas sem NVIDIA |

Os volumes guardam os **pesos** (`./models`) e o **cache do Hugging Face**, para o SD 1.5 (~4 GB) não ser baixado de novo a cada execução.

### Por que as versões estão travadas

No `requirements.txt`, `diffusers<0.41` e `transformers<5`. Essas versões novas exigem PyTorch 2.6, mas a imagem usa PyTorch 2.5.1 (índice CUDA 12.1), e o app quebrava já no `import`.

---

## 7. Testes

São **11 testes com pytest** para a camada de dados:

- limpeza de legenda;
- filtro de centros da NASA;
- tamanho mínimo e recorte;
- remoção de duplicatas;
- falha de rede.

Eles **simulam as respostas da API da NASA**, então rodam sem internet e sem GPU.

Para rodar dentro do container:

```bash
docker compose --profile cpu run --rm cosmos-app-cpu pytest -q tests
```

Resultado esperado: `11 passed`.

> O treino e a geração não têm teste automático porque exigem GPU.

---

## 8. Registro de experimentos com MLflow

O MLflow guarda cada treino como uma **run**, com **parâmetros**, **métricas** (a curva de loss) e **artefatos** (os pesos). Assim dá para **comparar** treinos lado a lado.

### Passo 1: instalar o MLflow num ambiente virtual

O MLflow é usado só para registro, por isso fica fora da imagem Docker. Em sistemas que bloqueiam `pip install` global (erro *externally-managed-environment*), use um ambiente virtual:

```bash
python3 -m venv ~/venv-mlflow
~/venv-mlflow/bin/pip install mlflow
```

### Passo 2: registrar os treinos

Na raiz do projeto:

```bash
~/venv-mlflow/bin/python src/registrar_mlflow.py
```

O script cria o experimento **IA-SPACE** com 2 runs. Se elas já existirem, ele não duplica.

| Run | LR UNet / CLIP | Agenda | Épocas | Resultado |
|---|---|---|---|---|
| `lr-1e-4-constante-divergiu` | 1e-4 / 5e-5 | constante | 10 | loss 0,14 → 0,85 ❌ |
| `lr-5e-5-cosine-estavel` | 5e-5 / 1e-5 | cosine + warmup | 5 | melhor loss 0,1359 ✅ |

### Passo 3: abrir a interface

```bash
~/venv-mlflow/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Acesse **http://localhost:5000**, depois:

1. escolha o experimento **IA-SPACE**;
2. use o modo **Model training**;
3. marque as duas runs e clique em **Compare**.

> 📝 Os treinos rodaram no Kaggle antes de o MLflow entrar no projeto. As runs foram **registradas depois, a partir das saídas do notebook**, e cada uma tem uma etiqueta `origem` dizendo isso. O banco `mlflow.db` é local e está no `.gitignore`.

---

## 9. Pipeline de MLOps

```mermaid
flowchart LR
    A[1. Coleta<br/>API NASA → bronze/silver/gold] --> B[2. Treino<br/>Kaggle T4 · LoRA]
    B --> C[3. Registro<br/>MLflow]
    C --> D[4. Artefato<br/>.safetensors · 15 MB]
    D --> E[5. Entrega<br/>App Gradio no Docker]
```

| Prática | Como aparece no projeto |
|---|---|
| **Versionamento de código** | Git + GitHub |
| **Ambiente reproduzível** | Dockerfile + docker-compose com versões travadas |
| **Testes automatizados** | pytest rodando dentro do container |
| **Rastreamento de experimentos** | MLflow (parâmetros, loss, artefatos) |
| **Treino robusto** | Parada automática + salvamento da melhor época |

---

## 10. Dificuldades e como foram resolvidas

| Problema | Causa | Solução |
|---|---|---|
| **Treino divergiu** (loss 0,14 → 0,85) | Taxa de aprendizado alta e fixa por 10 épocas | Taxas menores, agenda cosine com warmup e parada automática |
| **Imagens pretas** | NaN nos pesos LoRA em fp16 | Pesos LoRA mantidos em fp32 |
| **App quebrava no import dentro do Docker** | diffusers ≥ 0.41 e transformers 5 exigem PyTorch 2.6; a imagem tem 2.5.1 | Teto de versão no `requirements.txt` |
| **Pesos treinados no Kaggle não carregavam no Docker** | O transformers 5 (Kaggle) salva as camadas do CLIP sem o nível `text_model`; o transformers 4 (Docker) exige esse nível | O `app.py` renomeia as chaves ao carregar os pesos |
| **Geração muito lenta sem GPU** | CPU leva dezenas de minutos por imagem | Serviço `cosmos-app-cpu` para testes; demonstração feita no Kaggle |

---

## 11. Limitações e próximos passos

**Limitações conhecidas:**

- *"a black hole"* sai com o **centro branco**: nas fotos reais o núcleo é brilhante, e quase não há ilustrações de buraco negro no dataset.
- Alguns **diagramas e mapas de sensores** passaram pelos filtros.
- **Não há conjunto de validação**: a avaliação é visual, comparando o modelo com e sem LoRA com a mesma seed.

**Próximos passos:**

- Separar treino e validação (85/15).
- Métricas automáticas: **CLIP score** e **FID**.
- Versionar o dataset com **DVC**.
- Rodar novos treinos já registrando no MLflow em tempo real.