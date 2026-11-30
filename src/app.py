import os
import traceback
import torch
import gradio as gr
from diffusers import StableDiffusionPipeline

model_id = "runwayml/stable-diffusion-v1-5"
lora_path = "/app/models/meu_modelo_cosmos_completo"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

print(f"Carregando pipeline no dispositivo: {device}")
pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)

# Desativa filtro NSFW (evita falso-positivo em imagens espaciais escuras)
pipe.safety_checker = None
pipe.requires_safety_checker = False

# Carrega os pesos LoRA treinados, se disponiveis
if os.path.exists(lora_path) and os.listdir(lora_path):
    print(f"Carregando pesos LoRA personalizados de {lora_path}...")
    pipe.load_lora_weights(lora_path)
else:
    print("Aviso: Pesos LoRA personalizados nao encontrados. Rodando com o modelo base.")

pipe.to(device)
if device == "cuda":
    pipe.vae.config.force_upcast = True

pipe.unet.eval()
pipe.text_encoder.eval()


def gerar_corpo_celeste(descricao_en, guidance_scale, passos, seed):
    if not descricao_en or not descricao_en.strip():
        return None, "Please enter a celestial body description before generating."

    try:
        prompt_final = (
            f"sks_cosmos astronomical photo, {descricao_en.strip()}, "
            "Hubble telescope view, highly detailed, deep space"
        )
        negative_prompt = (
            "cartoon, anime, painting, drawing, illustration, blurry, "
            "low quality, text, watermark, signature, frame, border"
        )

        generator = None
        if seed is not None and int(seed) >= 0:
            generator = torch.Generator(device=device).manual_seed(int(seed))

        with torch.inference_mode():
            image = pipe(
                prompt_final,
                negative_prompt=negative_prompt,
                num_inference_steps=int(passos),
                guidance_scale=float(guidance_scale),
                height=512,
                width=512,
                generator=generator,
            ).images[0]

        return image, prompt_final

    except Exception as e:
        erro_detalhado = f"Generation failed: {str(e)}\n\n{traceback.format_exc()}"
        print(erro_detalhado)
        return None, f"Technical error: {str(e)}"


custom_css = """
.gradio-container {
    max-width: 100% !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding: 16px !important;
    box-sizing: border-box !important;
}
.responsive-row {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 16px !important;
}
.responsive-col {
    flex: 1 1 320px !important;
    min-width: 280px !important;
}
"""

with gr.Blocks(title="Celestial Body AI Generator") as demo:
    gr.Markdown("## Celestial Body AI Generator (LoRA Fine-Tuned)")
    gr.Markdown(
        "Describe the celestial body characteristics in *English*. "
        "The system automatically applies the trained cosmos weights."
    )

    with gr.Row(elem_classes=["responsive-row"]):
        with gr.Column(elem_classes=["responsive-col"]):
            entrada_texto = gr.Textbox(
                label="Celestial Body Characteristics (in English)",
                placeholder="Ex: A white dwarf star in a binary system with a medium-sized blue star...",
                lines=3,
            )

            slider_guidance = gr.Slider(
                minimum=1.0,
                maximum=15.0,
                value=8.5,
                step=0.5,
                label="Guidance Scale (Text adherence - recommended: 7.5 to 10.0)",
            )

            slider_passos = gr.Slider(
                minimum=15,
                maximum=60,
                value=35,
                step=5,
                label="Inference Steps (More steps = more detail, slightly slower)",
            )

            numero_seed = gr.Number(
                value=-1,
                label="Seed (-1 for a random image on every click)",
            )

            btn_gerar = gr.Button("Generate Image", variant="primary")

            gr.Examples(
                examples=[
                    ["A pink comet in a violet galaxy entering a binary system of white stars", 8.5, 35, -1],
                    ["Glowing red and violet nebula with a young star cluster nursery in the center", 8.5, 35, -1],
                    ["Two spiral galaxies colliding in deep space with glowing tidal star trails", 9.0, 40, -1],
                    ["Giant gas planet with bright icy rings illuminated by a distant blue star", 8.5, 35, -1],
                ],
                inputs=[entrada_texto, slider_guidance, slider_passos, numero_seed],
                label="Ready-to-Use Examples (Click to fill)",
            )

        with gr.Column(elem_classes=["responsive-col"]):
            saida_imagem = gr.Image(label="Generated Celestial Body", type="pil", height=380)
            saida_prompt = gr.Textbox(label="Full Prompt Sent to Model", interactive=False, lines=3)

    btn_gerar.click(
        fn=gerar_corpo_celeste,
        inputs=[entrada_texto, slider_guidance, slider_passos, numero_seed],
        outputs=[saida_imagem, saida_prompt],
    )

if __name__ == "__main__":
    demo.queue(max_size=1).launch(
        server_name="0.0.0.0",
        server_port=7860,
        theme=gr.themes.Soft(),
        css=custom_css,
    )