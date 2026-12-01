"""Coleta imagens da NASA e treina o LoRA do IA-SPACE (mesmo código das Células 2 e 3 do notebook)."""
import warnings

# Avisos de depreciação das bibliotecas não são erros
warnings.filterwarnings("ignore", category=FutureWarning)

import io
import re
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image, ImageOps
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

URL_BUSCA = "https://images-api.nasa.gov/search"
# A API exige que TODAS as palavras apareçam: termos compostos ("saturn jupiter planet rings") quase não acham nada
CATEGORIAS = ["nebula", "galaxy", "saturn", "jupiter", "supernova", "comet", "star cluster"]
# Só centros que publicam imagens astronômicas; KSC/HQ/JSC trazem foguetes, eventos e equipes,
# e MSFC traz o foguete Saturn V nas buscas por "saturn"
CENTROS_ASTRONOMIA = ("JPL", "GSFC", "STScI")
IMAGENS_POR_CATEGORIA = 200
TAMANHO_TREINO = 512   # resolução nativa do SD 1.5
TAMANHO_MINIMO = 256   # abaixo disso a imagem ampliada fica borrada e piora o treino
MINIMO_DATASET = 100   # menos que isso o LoRA não aprende o estilo e o treino é desperdício de GPU

# Repete automaticamente quando a NASA responde lento ou com erro temporário (429/5xx), em vez de derrubar a célula
sessao = requests.Session()
sessao.mount("https://", HTTPAdapter(
    max_retries=Retry(total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504]),
    pool_maxsize=16,
))


def limpar_legenda(titulo, descricao):
    # Descrições da NASA vêm com HTML, créditos e parágrafos longos; o CLIP só lê 77 tokens
    texto = re.sub(r"<[^>]+>", " ", descricao or "")
    texto = re.sub(r"(Image )?Credits?:.*", "", texto, flags=re.IGNORECASE | re.DOTALL)
    texto = re.sub(r"\s+", " ", texto).strip()
    texto = re.sub(r"^Caption:\s*", "", texto, flags=re.IGNORECASE)
    primeira_frase = re.split(r"(?<=[.!?])\s", texto, maxsplit=1)[0]
    partes = [p for p in ((titulo or "").strip(), primeira_frase) if p]
    return "sks_cosmos astronomical photo, " + ", ".join(partes)[:200]


def buscar_itens(termo, quantidade):
    itens, pagina = [], 1
    while len(itens) < quantidade and pagina <= 10:
        try:
            resposta = sessao.get(
                URL_BUSCA,
                params={"q": termo, "media_type": "image", "page": pagina},
                timeout=30,
            )
            resposta.raise_for_status()
            novos = resposta.json()["collection"]["items"]
        except (requests.RequestException, ValueError, KeyError) as erro:
            # Uma página com falha não derruba a coleta: fica com o que já veio dessa categoria
            print(f"  Aviso: busca '{termo}' parou na página {pagina} ({erro.__class__.__name__})")
            break
        if not novos:
            break
        itens += [i for i in novos if (i["data"][0].get("center") or "").startswith(CENTROS_ASTRONOMIA)]
        pagina += 1
    return itens


def baixar_imagem(item):
    links = item.get("links") or []
    if not links:
        return None
    miniatura = links[0]["href"]
    # A busca só devolve a miniatura; "~medium" e "~large" são versões maiores do mesmo arquivo.
    # "~orig" fica de fora porque pode ser TIFF de dezenas de MB
    for sufixo in ("~medium.jpg", "~large.jpg"):
        try:
            resposta = sessao.get(miniatura.replace("~thumb.jpg", sufixo), timeout=30)
            if not resposta.ok:
                continue
            imagem = Image.open(io.BytesIO(resposta.content)).convert("RGB")
        except Exception:
            continue
        if min(imagem.size) >= TAMANHO_MINIMO:
            # Recorte central quadrado: redimensionar direto para 512x512 achataria planetas e galáxias
            return ImageOps.fit(imagem, (TAMANHO_TREINO, TAMANHO_TREINO), Image.LANCZOS)
    return None


def coletar_dataset():
    dataset = []
    ids_vistos = set()  # a mesma foto aparece em buscas diferentes; duplicata pesaria em dobro no treino

    for categoria in CATEGORIAS:
        candidatos = []
        # Busca 50% a mais porque parte dos downloads falha ou é pequena demais
        for item in buscar_itens(categoria, int(IMAGENS_POR_CATEGORIA * 1.5)):
            dados = item["data"][0]
            if dados.get("nasa_id") and dados["nasa_id"] not in ids_vistos:
                ids_vistos.add(dados["nasa_id"])
                candidatos.append(item)

        with ThreadPoolExecutor(max_workers=8) as executor:
            imagens = list(executor.map(baixar_imagem, candidatos))

        aceitas = 0
        for item, imagem in zip(candidatos, imagens):
            if imagem is None or aceitas >= IMAGENS_POR_CATEGORIA:
                continue
            dados = item["data"][0]
            dataset.append({
                "formatted_image": imagem,
                "text": limpar_legenda(dados.get("title"), dados.get("description")),
            })
            aceitas += 1
        print(f"{categoria}: {aceitas} imagens")

    if len(dataset) < MINIMO_DATASET:
        raise RuntimeError(
            f"Só {len(dataset)} imagens baixadas (mínimo {MINIMO_DATASET}). "
            "Verifique se a Internet do notebook está ligada e rode esta célula de novo."
        )
    return dataset


import math
import os
import shutil

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from diffusers import StableDiffusionPipeline, DDPMScheduler
from diffusers.optimization import get_scheduler
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict

GRAD_ACCUM = 2
# O treino de 10 épocas com 1e-4/5e-5 divergiu a partir da 4ª época (loss 0,14 -> 0,85); taxas menores mantêm o LoRA estável
LR_UNET = 5e-5
LR_TEXTO = 1e-5  # o text encoder é o mais instável: se ele desanda, todos os prompts viram ruído
LIMITE_DIVERGENCIA = 1.5  # loss da época acima de 1,5x o melhor = treino desandando, para antes de piorar mais


def treinar(dataset, model_id, pasta_saida, epocas, device="cuda"):
    dtype = torch.float16 if device == "cuda" else torch.float32
    os.makedirs(pasta_saida, exist_ok=True)

    pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype, safety_checker=None).to(device)
    unet, vae, text_encoder, tokenizer = pipe.unet, pipe.vae, pipe.text_encoder, pipe.tokenizer
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

    unet.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    # add_adapter nativo do diffusers em vez de get_peft_model: evita o conflito peft x torchao
    unet.add_adapter(LoraConfig(
        r=16, lora_alpha=32, init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    ))
    text_encoder.add_adapter(LoraConfig(
        r=8, lora_alpha=16, init_lora_weights="gaussian",
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
    ))

    # Pesos LoRA em fp16 estouram (NaN -> imagem preta); só eles vão para fp32, o resto segue em fp16
    for modelo in (unet, text_encoder):
        for p in modelo.parameters():
            if p.requires_grad:
                p.data = p.data.to(torch.float32)

    parametros_unet = [p for p in unet.parameters() if p.requires_grad]
    parametros_texto = [p for p in text_encoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": parametros_unet, "lr": LR_UNET},
        {"params": parametros_texto, "lr": LR_TEXTO},
    ])

    # Imagens já chegam 512x512 da coleta; o flip dobra a variedade sem custo
    preprocess = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    def collate_fn(exemplos):
        pixel_values = torch.stack([preprocess(ex["formatted_image"]) for ex in exemplos])
        tokens = tokenizer(
            [ex["text"] for ex in exemplos],
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        return {"pixel_values": pixel_values, "input_ids": tokens.input_ids}

    def salvar_lora(pasta):
        # Passar o módulo inteiro gravaria a UNet completa (GBs); aqui vão só as camadas LoRA
        StableDiffusionPipeline.save_lora_weights(
            save_directory=pasta,
            unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)),
            text_encoder_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(text_encoder)),
        )

    train_dataloader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)
    passos_otimizador = math.ceil(len(train_dataloader) / GRAD_ACCUM) * epocas
    # Cosine com warmup: sobe a taxa devagar no início e reduz até o fim, em vez de 1e-4 constante por milhares de passos
    lr_scheduler = get_scheduler(
        "cosine", optimizer=optimizer,
        num_warmup_steps=max(1, passos_otimizador // 20), num_training_steps=passos_otimizador,
    )
    unet.train()
    text_encoder.train()
    melhor_loss, melhor_epoca = float("inf"), None

    for epoca in range(epocas):
        optimizer.zero_grad()
        soma_loss, passos_validos = 0.0, 0

        for passo, batch in enumerate(tqdm(train_dataloader, desc=f"Época {epoca + 1}/{epocas}", leave=False)):
            latents = vae.encode(batch["pixel_values"].to(device, dtype=dtype)).latent_dist.sample()
            latents = latents * vae.config.scaling_factor

            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=device
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            encoder_hidden_states = text_encoder(batch["input_ids"].to(device))[0]
            model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
            loss = F.mse_loss(model_pred.float(), noise.float()) / GRAD_ACCUM

            if torch.isnan(loss):
                print("Aviso: NaN detectado e ignorado neste passo.")
                optimizer.zero_grad()
                continue

            loss.backward()
            soma_loss += loss.item() * GRAD_ACCUM
            passos_validos += 1

            if (passo + 1) % GRAD_ACCUM == 0 or (passo + 1) == len(train_dataloader):
                torch.nn.utils.clip_grad_norm_(parametros_unet, 1.0)
                torch.nn.utils.clip_grad_norm_(parametros_texto, 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

        if passos_validos == 0:
            raise RuntimeError("Todos os passos da época deram NaN; o treino não está aprendendo.")
        loss_medio = soma_loss / passos_validos
        # Cada época na própria pasta: sobrescrever um arquivo só apagou as épocas boas no treino anterior
        pasta_epoca = os.path.join(pasta_saida, f"epoca_{epoca + 1}")
        salvar_lora(pasta_epoca)

        if loss_medio < melhor_loss:
            melhor_loss, melhor_epoca = loss_medio, epoca + 1
            # A pasta principal (lida pela Célula 4) fica sempre com a melhor época até agora
            shutil.copy(os.path.join(pasta_epoca, "pytorch_lora_weights.safetensors"), pasta_saida)
            print(f"Época {epoca + 1}/{epocas} | Loss médio: {loss_medio:.4f}  <- melhor até agora")
        else:
            print(f"Época {epoca + 1}/{epocas} | Loss médio: {loss_medio:.4f}")

        if loss_medio > LIMITE_DIVERGENCIA * melhor_loss:
            print(f"Parando: loss {loss_medio:.4f} passou de {LIMITE_DIVERGENCIA}x o melhor ({melhor_loss:.4f}); o treino divergiu.")
            break

    arquivo = os.path.join(pasta_saida, "pytorch_lora_weights.safetensors")
    print(f"Treinamento concluído! Usando a época {melhor_epoca} (loss {melhor_loss:.4f}): "
          f"{arquivo} ({os.path.getsize(arquivo) / 1e6:.1f} MB)")
    return melhor_epoca


# Espelho oficial do SD 1.5: o repositório "runwayml/stable-diffusion-v1-5" foi removido do Hugging Face
MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
PASTA_MODELO = "/app/models/meu_modelo_cosmos_completo"
EPOCAS = int(os.environ.get("EPOCAS", "5"))  # mesmo valor do treino no Kaggle; EPOCAS=1 para um teste rápido


if __name__ == "__main__":
    # Sem GPU o treino levaria dias e o fp16 nem funciona direito em CPU
    if not torch.cuda.is_available():
        raise SystemExit("GPU NVIDIA não encontrada. Rode com o NVIDIA Container Toolkit configurado.")
    dataset = coletar_dataset()
    print(f"Total de imagens carregadas: {len(dataset)}")
    treinar(dataset, MODEL_ID, PASTA_MODELO, EPOCAS)
