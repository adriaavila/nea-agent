"""Freno de texto roto (incidente SAMER 2026-12-10): una salida degenerada del
modelo nunca llega al cliente — reintenta y, si sigue rota, LlmExhausted
(silencio + handoff `error`)."""
from __future__ import annotations

import httpx
import pytest

from app.llm import LlmExhausted, OpenAiLlm, texto_roto

OPENROUTER = "https://openrouter.ai/api/v1"
OPENROUTER_CHAT = f"{OPENROUTER}/chat/completions"
MSGS = [{"role": "user", "content": "Soy de Potosí"}]

# Fragmentos reales de lo que salió el 10-dic (sin datos del cliente).
ROTOS = [
    '-.that:... Holly [{"\n\n整数 leds::Hmm\n\n:"bytes:WithTr:m: establishedworks\n\n'
    ":\n\nwill first leadSはتative (:and\n\n...呢",
    "thousands ped , , , , , \\ , , , , , First , , , , , , , , \\ , , , , , , \" \"H , , ,",
    '—:`_{(,``.**<"\n\nI\n\nI\n\nTRUE',
    "16 namedtuple serving, we instinct",
    # 11-dic a un cliente real: una nota interna como respuesta.
    "_island: *(esperando respuesta de Miguel)*",
    "*(esperando que el cliente responda)*",
    # Lab 10-dic: el razonamiento del modelo salió como respuesta.
    "Las quiero para vivir, de qué te cuento más?\n\nHmm, let me re-check. Actually my message "
    "should be natural: respond what was asked (done: prices + image), then one question if it fits.",
]

BUENOS = [
    "Hola, qué tal! Te escribo de SAMER por las casas de Santorini, en Miraflores: "
    "dos plantas, 3 dormitorios y patio propio, desde $us 120.000, y este mes están "
    'en la preventa por el mes de diciembre.\n\nVi que escribiste por el anuncio de '
    '"aunque hoy vivas lejos": estás en Tarija o nos escribes de afuera?',
    "Son 148,10 m² cubiertos por casa, en dos plantas, más el terreno individual con "
    "patio propio. Te gustaría pasar a ver la casa modelo en Miraflores?",
    "Quedo atento, saludos",
    "👍",
    "Perfecto 🙌🏽🏡",
    "Ok",
    "*Casa 2*: entrega próxima. Te paso el recorrido: https://desamer.com/proyectos/santorini/recorrido?ambiente=sala&utm_source=wa",
    "Hola 𝒢𝑒𝑜𝓋𝒾, gracias por escribir!",
    "Te espero el sábado 13/12 a las 10:00 en Miraflores (calle 3, esquina 4).",
    "Precio: $us 120.000 - $us 135.000 según la casa.",
    "Ok, let me know! Gracias por escribir.",
    "La casa tiene 3 dormitorios (uno con baño privado) y patio propio.",
    "(Te paso el link abajo)\nAhí ves la casa por dentro.",
    "Te paso el link del recorrido, ahí ves la casa por dentro.",
]


@pytest.mark.parametrize("texto", ROTOS)
def test_detecta_salidas_degeneradas_reales(texto):
    assert texto_roto(texto) is not None


@pytest.mark.parametrize("texto", BUENOS)
def test_no_toca_respuestas_normales(texto):
    assert texto_roto(texto) is None


def _chat(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "z-ai/glm-5.3-flash",
            "choices": [
                {"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": content}}
            ],
        },
    )


async def test_texto_roto_reintenta_y_se_queda_con_el_bueno(respx_mock, monkeypatch):
    monkeypatch.setattr("app.llm.asyncio.sleep", _no_sleep)
    route = respx_mock.post(OPENROUTER_CHAT).mock(
        side_effect=[_chat(ROTOS[0]), _chat(BUENOS[1])]
    )
    llm = OpenAiLlm("sk-x", "z-ai/glm-5.3-flash", base_url=OPENROUTER, max_retries=0)
    reply = await llm.complete(MSGS)
    assert reply.content == BUENOS[1]
    assert route.call_count == 2
    await llm.aclose()


async def test_texto_roto_siempre_termina_en_exhausted(respx_mock, monkeypatch):
    monkeypatch.setattr("app.llm.asyncio.sleep", _no_sleep)
    route = respx_mock.post(OPENROUTER_CHAT).mock(return_value=_chat(ROTOS[2]))
    llm = OpenAiLlm("sk-x", "z-ai/glm-5.3-flash", base_url=OPENROUTER, max_retries=0)
    with pytest.raises(LlmExhausted):
        await llm.complete(MSGS)
    assert route.call_count == llm.RETRIES + 1
    await llm.aclose()


async def _no_sleep(*_a, **_k):
    return None
