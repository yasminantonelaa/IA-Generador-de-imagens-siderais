"""Registra no MLflow os treinos já executados no Kaggle, a partir das saídas do notebook.

Uso (na raiz do projeto):
    pip install mlflow
    python3 src/registrar_mlflow.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db     # abre em http://localhost:5000
"""
import os

import mlflow

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PESOS = os.path.join(RAIZ, "models", "meu_modelo_cosmos_completo", "pytorch_lora_weights.safetensors")
NOTEBOOK = os.path.join(RAIZ, "notebooks", "IA_SPACE.ipynb")

# Os treinos rodaram no Kaggle antes de o MLflow existir no projeto; a etiqueta deixa isso explícito
ORIGEM = "registrado depois, a partir das saídas do notebook do Kaggle (não é um treino novo)"

PARAMS_COMUNS = {
    "modelo_base": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "lora_rank_unet": 16,
    "lora_alpha_unet": 32,
    "lora_rank_texto": 8,
    "lora_alpha_texto": 16,
    "camadas_lora": "to_q, to_k, to_v, to_out (UNet) e q/k/v/out_proj (CLIP)",
    "batch": 2,
    "grad_accum": 2,
    "dataset": "NASA images-api, 7 categorias",
    "imagens": 1155,
    "gpu": "Kaggle T4",
}

RUNS = [
    {
        "nome": "lr-5e-5-cosine-estavel",
        "params": {"lr_unet": 5e-5, "lr_texto": 1e-5, "agenda": "cosine com warmup 5%", "epocas": 5},
        # Loss média por época, copiada da saída da Célula 3 do notebook
        "loss_por_epoca": [0.1359, 0.1386, 0.1461, 0.1516, 0.1425],
        "tags": {"resultado": "estável; época 1 escolhida (menor loss)"},
        "artefatos": True,
    },
    {
        "nome": "lr-1e-4-constante-divergiu",
        "params": {"lr_unet": 1e-4, "lr_texto": 5e-5, "agenda": "constante", "epocas": 10},
        # Só os valores inicial e final foram anotados; não inventamos a curva intermediária
        "metricas": {"loss_inicial": 0.14, "loss_final": 0.85},
        "tags": {"resultado": "divergiu a partir da 4ª época; imagens viraram ruído colorido"},
        "artefatos": False,
    },
]


def registrar():
    mlflow.set_tracking_uri("sqlite:///" + os.path.join(RAIZ, "mlflow.db"))
    mlflow.set_experiment("IA-SPACE")

    for run in RUNS:
        # Rodar o script duas vezes não deve duplicar as runs
        existentes = mlflow.search_runs(filter_string=f"tags.mlflow.runName = '{run['nome']}'")
        if len(existentes):
            print(f"Já registrada: {run['nome']}")
            continue

        with mlflow.start_run(run_name=run["nome"]):
            mlflow.log_params({**PARAMS_COMUNS, **run["params"]})
            mlflow.set_tags({"origem": ORIGEM, **run["tags"]})
            for epoca, loss in enumerate(run.get("loss_por_epoca", []), start=1):
                mlflow.log_metric("loss_treino", loss, step=epoca)
            if run.get("loss_por_epoca"):
                mlflow.log_metric("melhor_loss", min(run["loss_por_epoca"]))
            mlflow.log_metrics(run.get("metricas", {}))

            if run["artefatos"]:
                for arquivo in (PESOS, NOTEBOOK):
                    if os.path.isfile(arquivo):
                        mlflow.log_artifact(arquivo)
                    else:
                        print(f"  Aviso: {arquivo} não encontrado; a run fica sem esse artefato")
        print(f"Registrada: {run['nome']}")

    total = len(mlflow.search_runs())
    assert total >= len(RUNS), f"esperava {len(RUNS)} runs no experimento, achei {total}"
    print(f"\nPronto: {total} runs no experimento IA-SPACE.")
    print("Para ver: mlflow ui --backend-store-uri sqlite:///mlflow.db  (abre em http://localhost:5000)")


if __name__ == "__main__":
    registrar()