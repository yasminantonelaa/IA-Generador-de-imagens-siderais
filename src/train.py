import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_dataset
from diffusers import StableDiffusionPipeline, DDPMScheduler
from peft import LoraConfig


def main():
    model_id = "runwayml/stable-diffusion-v1-5"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = "/app/models/meu_modelo_cosmos_completo"
    os.makedirs(output_dir, exist_ok=True)

    print(f"Iniciando treinamento no dispositivo: {device}")

    # 1. Carregar Dataset Real (NASA/Hubble com fallback para Galaxy10)
    try:
        dataset = load_dataset("Superar/nasa-images", split="train[:1200]")
        text_col = "text" if "text" in dataset.column_names else "caption"
    except Exception:
        dataset = load_dataset("matthieulel/galaxy10_decals", split="train[:1200]")
        text_col = None

    label_descriptions = {
        0: "disturbed irregular galaxy with cosmic dust",
        1: "two merging galaxies colliding in deep space",
        2: "bright round smooth elliptical galaxy",
        3: "smooth elliptical galaxy with glowing halo",
        4: "cigar shaped edge-on galaxy",
        5: "barred spiral galaxy with bright central bar",
        6: "tight spiral galaxy with glowing blue arms",
        7: "loose spiral galaxy with open star-forming arms",
        8: "thin edge-on disk galaxy",
        9: "edge-on galaxy with bright central bulge",
    }

    def format_data(example):
        if text_col and example.get(text_col):
            desc = str(example[text_col]).strip()[:200]
            caption = f"sks_cosmos astronomical photo, {desc}"
        else:
            caption = f"sks_cosmos astronomical photo of {label_descriptions[example['label']]}"
        return {"formatted_image": example["image"], "text": caption}

    dataset = dataset.map(format_data)

    # 2. Carregar Pipeline Base
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipe.to(device)

    unet = pipe.unet
    vae = pipe.vae
    text_encoder = pipe.text_encoder
    tokenizer = pipe.tokenizer
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

    unet.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    # 3. Configurar Adaptadores LoRA (UNet + Text Encoder)
    unet.add_adapter(
        LoraConfig(
            r=16,
            lora_alpha=32,
            init_lora_weights="gaussian",
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        )
    )
    text_encoder.add_adapter(
        LoraConfig(
            r=8,
            lora_alpha=16,
            init_lora_weights="gaussian",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        )
    )

    # Mantem parametros treinaveis do LoRA em float32 para estabilidade numerica
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)

    for p in text_encoder.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)

    trainable_params = [
        {"params": [p for p in unet.parameters() if p.requires_grad], "lr": 1e-4},
        {"params": [p for p in text_encoder.parameters() if p.requires_grad], "lr": 5e-5},
    ]

    preprocess = transforms.Compose(
        [
            transforms.Resize((512, 512)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )

    def collate_fn(examples):
        pixel_values = torch.stack(
            [preprocess(ex["formatted_image"].convert("RGB")) for ex in examples]
        )
        inputs = tokenizer(
            [ex["text"] for ex in examples],
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        return {"pixel_values": pixel_values, "input_ids": inputs.input_ids}

    train_dataloader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)
    optimizer = torch.optim.AdamW(trainable_params)

    epochs = 10
    grad_accum = 2
    unet.train()
    text_encoder.train()

    for epoch in range(epochs):
        optimizer.zero_grad()
        epoch_loss = 0.0

        for step, batch in enumerate(train_dataloader):
            latents = vae.encode(
                batch["pixel_values"].to(device, dtype=dtype)
            ).latent_dist.sample()
            latents = latents * vae.config.scaling_factor

            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=device
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            encoder_hidden_states = text_encoder(batch["input_ids"].to(device))[0]
            model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
            loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean") / grad_accum

            if torch.isnan(loss):
                print("Aviso: NaN detectado e ignorado neste passo.")
                optimizer.zero_grad()
                continue

            loss.backward()
            epoch_loss += loss.item() * grad_accum

            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_dataloader):
                torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
                torch.nn.utils.clip_grad_norm_(text_encoder.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

        print(f"Epoca {epoch + 1}/{epochs} | Loss medio: {epoch_loss / len(train_dataloader):.4f}")

    pipe.save_lora_weights(
        save_directory=output_dir,
        unet_lora_layers=unet,
        text_encoder_lora_layers=text_encoder,
    )
    print(f"Treinamento concluido! Pesos salvos em: {output_dir}")


if __name__ == "__main__":
    main()