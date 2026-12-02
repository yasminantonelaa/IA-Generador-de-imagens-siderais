"""Testes da coleta e limpeza do dataset (camada de dados), sem GPU e sem internet."""
import io
import os
import sys

import pytest
import requests
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import train  # noqa: E402


class RespostaFalsa:
    # Imita só o que o train.py usa de requests.Response, para os testes não dependerem da API da NASA
    def __init__(self, ok=True, content=b"", json_data=None):
        self.ok = ok
        self.content = content
        self._json = json_data

    def json(self):
        return self._json

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError("erro simulado")


def jpeg(largura, altura):
    buffer = io.BytesIO()
    Image.new("RGB", (largura, altura), "navy").save(buffer, format="JPEG")
    return buffer.getvalue()


def item_nasa(nasa_id, centro="JPL"):
    return {
        "data": [{"nasa_id": nasa_id, "center": centro, "title": f"Titulo {nasa_id}", "description": "Uma nebulosa."}],
        "links": [{"href": f"https://images-assets.nasa.gov/image/{nasa_id}/{nasa_id}~thumb.jpg"}],
    }


# ---------- limpar_legenda ----------

def test_legenda_remove_html_creditos_e_caption():
    descricao = "Caption: <b>A bright</b> nebula glows. Second sentence here. Credits: NASA/JPL"
    legenda = train.limpar_legenda("Orion Nebula", descricao)
    assert legenda == "sks_cosmos astronomical photo, Orion Nebula, A bright nebula glows."


def test_legenda_sempre_comeca_com_palavra_gatilho_e_respeita_limite():
    legenda = train.limpar_legenda("x" * 500, "y" * 500)
    assert legenda.startswith("sks_cosmos astronomical photo, ")
    # 200 caracteres de conteúdo além do prefixo: o CLIP só lê 77 tokens
    assert len(legenda) == len("sks_cosmos astronomical photo, ") + 200


def test_legenda_sem_titulo_nem_descricao_nao_quebra():
    assert train.limpar_legenda(None, None) == "sks_cosmos astronomical photo, "


# ---------- baixar_imagem ----------

def test_imagem_grande_vira_512_quadrada(monkeypatch):
    monkeypatch.setattr(train.sessao, "get", lambda url, timeout: RespostaFalsa(content=jpeg(1024, 768)))
    imagem = train.baixar_imagem(item_nasa("a1"))
    assert imagem.size == (512, 512)


def test_imagem_pequena_demais_e_descartada(monkeypatch):
    monkeypatch.setattr(train.sessao, "get", lambda url, timeout: RespostaFalsa(content=jpeg(200, 200)))
    assert train.baixar_imagem(item_nasa("a1")) is None


def test_usa_versao_large_quando_medium_falha(monkeypatch):
    urls = []

    def get_falso(url, timeout):
        urls.append(url)
        return RespostaFalsa(ok=url.endswith("~large.jpg"), content=jpeg(600, 600))

    monkeypatch.setattr(train.sessao, "get", get_falso)
    assert train.baixar_imagem(item_nasa("a1")).size == (512, 512)
    assert [u.rsplit("~", 1)[1] for u in urls] == ["medium.jpg", "large.jpg"]


def test_item_sem_link_e_descartado():
    assert train.baixar_imagem({"data": [{}], "links": []}) is None


# ---------- buscar_itens ----------

def test_busca_mantem_so_centros_de_astronomia(monkeypatch):
    paginas = {
        1: [item_nasa("j1", "JPL"), item_nasa("k1", "KSC"), item_nasa("s1", "STScI"), item_nasa("m1", "MSFC")],
        2: [],
    }
    monkeypatch.setattr(
        train.sessao, "get",
        lambda url, params, timeout: RespostaFalsa(json_data={"collection": {"items": paginas[params["page"]]}}),
    )
    ids = [i["data"][0]["nasa_id"] for i in train.buscar_itens("saturn", 10)]
    assert ids == ["j1", "s1"]  # KSC (foguetes) e MSFC (Saturn V) ficam de fora


def test_busca_com_falha_de_rede_devolve_o_que_ja_veio(monkeypatch):
    def get_falso(url, params, timeout):
        if params["page"] == 1:
            return RespostaFalsa(json_data={"collection": {"items": [item_nasa("j1")]}})
        raise requests.ConnectionError("rede caiu")

    monkeypatch.setattr(train.sessao, "get", get_falso)
    assert len(train.buscar_itens("nebula", 10)) == 1


# ---------- coletar_dataset ----------

def test_coleta_remove_duplicatas_entre_categorias(monkeypatch):
    # A mesma foto ("dup") aparece em duas buscas; ela só pode entrar uma vez no treino
    resultados = {"nebula": [item_nasa("dup"), item_nasa("n1")], "galaxy": [item_nasa("dup"), item_nasa("g1")]}
    monkeypatch.setattr(train, "CATEGORIAS", ["nebula", "galaxy"])
    monkeypatch.setattr(train, "MINIMO_DATASET", 1)
    monkeypatch.setattr(train, "buscar_itens", lambda termo, quantidade: resultados[termo])
    monkeypatch.setattr(train, "baixar_imagem", lambda item: Image.new("RGB", (512, 512)))

    dataset = train.coletar_dataset()
    legendas = [ex["text"] for ex in dataset]
    assert len(dataset) == 3
    assert sum("Titulo dup" in legenda for legenda in legendas) == 1


def test_coleta_abaixo_do_minimo_gera_erro(monkeypatch):
    monkeypatch.setattr(train, "CATEGORIAS", ["nebula"])
    monkeypatch.setattr(train, "buscar_itens", lambda termo, quantidade: [item_nasa("n1")])
    monkeypatch.setattr(train, "baixar_imagem", lambda item: Image.new("RGB", (512, 512)))
    with pytest.raises(RuntimeError, match="mínimo"):
        train.coletar_dataset()
