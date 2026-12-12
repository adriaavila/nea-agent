"""Materiales del negocio (imagen/PDF) que el agente puede MANDAR.

El CRM los trae en `materials` del perfil; el modelo los pide con la
herramienta `send_material` y Nea los manda vía `POST
/api/bot/materials/send` DESPUÉS del texto del turno (seq 1, 2…) y ANTES del
handoff. Sin materiales, la herramienta ni siquiera se le ofrece al modelo.
"""
from __future__ import annotations

import json
from typing import Any

import httpx

from app import stateless
from app.llm import LlmReply, ToolCall
from app.profile import BusinessProfile, Material, profile_from_payload
from app.prompt import build_system_prompt, prompt_version
from app.state import Conversation
from app.tools import SEND_MATERIAL_SCHEMA, TOOL_SCHEMAS, ToolRuntime, tools_for
from tests.conftest import CRM_URL, FakeLLM, make_ctx, mock_crm_basics
from tests.test_stateless import hist, v2_raw

OFERTA = {
    "id": "amat_oferta",
    "title": "Oferta de diciembre",
    "whenToSend": "Cuando pregunten por la preventa de diciembre",
    "kind": "image",
}
FOLLETO = {"id": "amat_folleto", "title": "Folleto Santorini", "whenToSend": "", "kind": "document"}


def payload_con_materiales(materials: list[dict[str, Any]], **kwargs: Any) -> stateless.DispatchPayloadV2:
    raw = v2_raw(**kwargs)
    raw["profile"]["materials"] = materials
    return stateless.DispatchPayloadV2.model_validate(raw)


def material_route(respx_mock: Any, status: int = 200, body: dict[str, Any] | None = None):
    return respx_mock.post(f"{CRM_URL}/api/bot/materials/send").mock(
        return_value=httpx.Response(status, json=body or {"messageId": "msg_mat"})
    )


def pide_material(material_id: str = "amat_oferta", texto: str = "Te mando la oferta de diciembre 👇") -> FakeLLM:
    return FakeLLM(
        [
            LlmReply(
                content=None,
                tool_calls=[ToolCall(id="t1", name="send_material", arguments={"material_id": material_id})],
            ),
            LlmReply(content=texto),
        ]
    )


# ------------------------------------------------------------- perfil ---


def test_perfil_lee_materiales_y_tolera_basura():
    prof = profile_from_payload(
        {"profile": {}, "materials": [OFERTA, FOLLETO, {"id": "", "title": "x"}, "nada", {"id": "a"}]},
        default_name="Nea",
    )
    assert prof.materials == (
        Material(id="amat_oferta", title="Oferta de diciembre", when_to_send=OFERTA["whenToSend"], kind="image"),
        Material(id="amat_folleto", title="Folleto Santorini", when_to_send="", kind="document"),
    )
    assert profile_from_payload({"profile": {}}, default_name="Nea").materials == ()


def test_sin_materiales_la_herramienta_no_se_ofrece_ni_aparece_en_el_prompt():
    prof = BusinessProfile()
    assert tools_for(prof) == TOOL_SCHEMAS
    prompt = build_system_prompt(profile=prof, context=None, conv=Conversation(id=0, wa_identity="x"))
    assert "MATERIALES" not in prompt


def test_con_materiales_la_herramienta_y_la_lista_llegan_al_modelo_y_cambian_la_version():
    sin = BusinessProfile()
    con = profile_from_payload({"profile": {}, "materials": [OFERTA]}, default_name="Nea")
    assert tools_for(con) == [*TOOL_SCHEMAS, SEND_MATERIAL_SCHEMA]
    prompt = build_system_prompt(profile=con, context=None, conv=Conversation(id=0, wa_identity="x"))
    assert "material_id=amat_oferta · «Oferta de diciembre» (imagen)" in prompt
    assert "cuándo mandarlo: Cuando pregunten por la preventa de diciembre" in prompt
    assert prompt_version(con) != prompt_version(sin)


# ------------------------------------------------------------ runtime ---


async def test_runtime_valida_el_id_y_no_repite():
    prof = profile_from_payload({"profile": {}, "materials": [OFERTA, FOLLETO]}, default_name="Nea")
    rt = ToolRuntime(ctx=make_ctx(), conv=None, crm_conversation_id="cv", profile=prof,
                     materials_already_sent=frozenset({"Folleto Santorini"}))

    malo = await rt.execute("send_material", {"material_id": "amat_inventado"})
    assert malo["ok"] is False and malo["error"] == "material_desconocido"
    assert {m["material_id"] for m in malo["materiales"]} == {"amat_oferta", "amat_folleto"}

    ok = await rt.execute("send_material", {"material_id": "amat_oferta"})
    assert ok["ok"] is True
    otra_vez = await rt.execute("send_material", {"material_id": "amat_oferta"})
    assert otra_vez == {**otra_vez, "ok": False, "error": "ya_enviado"}
    ya_en_historial = await rt.execute("send_material", {"material_id": "amat_folleto"})
    assert ya_en_historial["error"] == "ya_enviado"
    assert [m.id for m in rt.materials_to_send] == ["amat_oferta"]


# -------------------------------------------------------------- turno ---


async def test_turno_manda_el_texto_y_despues_el_material_con_el_mismo_despacho(respx_mock):
    ctx = make_ctx(llm=pide_material())
    routes = mock_crm_basics(respx_mock, conv_id="cv_mat_1")
    mat = material_route(respx_mock)
    orden: list[str] = []
    routes["messages"].side_effect = lambda r: (orden.append("texto"), httpx.Response(200, json={"messageId": "m"}))[1]
    mat.side_effect = lambda r: (orden.append("material"), httpx.Response(200, json={"messageId": "x"}))[1]

    payload = payload_con_materiales(
        [OFERTA], dispatch_id="dsp_mat", history=[hist("lead", "¿cuál es la oferta de diciembre?", pending=True)]
    )
    result = await stateless.run_turn(ctx, payload, organization_id="org_a")

    assert result.action == "replied"
    assert orden == ["texto", "material"]
    body = json.loads(mat.calls[0].request.content)
    assert body == {"conversationId": "cv_v2_1", "materialId": "amat_oferta", "dispatchId": "dsp_mat", "seq": 1}
    # La herramienta llegó al modelo y el rastro de decisión la cuenta.
    assert any(t["function"]["name"] == "send_material" for t in ctx.llm.calls[0]["tools"])
    assert {"tool": "send_material", "summary": "mandó un material del negocio", "ok": True} in result.decision["steps"]


async def test_turno_antes_del_handoff_y_sin_material_si_el_texto_no_salio(respx_mock):
    # 1) material + handoff en el mismo turno: el material sale ANTES de pausar.
    llm = FakeLLM(
        [
            LlmReply(
                content=None,
                tool_calls=[
                    ToolCall(id="t1", name="send_material", arguments={"material_id": "amat_oferta"}),
                    ToolCall(id="t2", name="handoff", arguments={"reason": "pidió humano"}),
                ],
            ),
            LlmReply(content="Te paso con Marcelo y te dejo la oferta."),
        ]
    )
    ctx = make_ctx(llm=llm)
    routes = mock_crm_basics(respx_mock, conv_id="cv_mat_2")
    orden: list[str] = []
    mat = material_route(respx_mock)
    mat.side_effect = lambda r: (orden.append("material"), httpx.Response(200, json={"messageId": "x"}))[1]
    handoff_side = routes["handoff"].side_effect
    routes["handoff"].side_effect = lambda r: (orden.append("handoff"), handoff_side(r))[1]
    await stateless.run_turn(ctx, payload_con_materiales([OFERTA]), organization_id="org_a")
    assert orden == ["material", "handoff"]

    # 2) el CRM bloqueó el texto (un humano tomó el chat): tampoco sale el material.
    ctx2 = make_ctx(llm=pide_material())
    mock_crm_basics(respx_mock, conv_id="cv_mat_3")
    respx_mock.post(f"{CRM_URL}/api/bot/messages").mock(
        return_value=httpx.Response(409, json={"code": "ai_paused"})
    )
    antes = mat.call_count  # respx reusa la misma ruta del paso 1
    result = await stateless.run_turn(ctx2, payload_con_materiales([OFERTA]), organization_id="org_a")
    assert result.action == "silent"
    assert mat.call_count == antes


async def test_material_que_falla_no_tumba_el_turno(respx_mock):
    ctx = make_ctx(llm=pide_material())
    mock_crm_basics(respx_mock, conv_id="cv_mat_4")
    mat = material_route(respx_mock, status=404, body={"error": {"code": "material_not_found"}})
    result = await stateless.run_turn(ctx, payload_con_materiales([OFERTA]), organization_id="org_a")
    assert result.action == "replied"
    assert mat.call_count >= 1


async def test_historial_con_el_material_ya_mandado_no_lo_repite_y_lo_avisa_al_modelo(respx_mock):
    ctx = make_ctx(llm=pide_material())
    mock_crm_basics(respx_mock, conv_id="cv_mat_5")
    mat = material_route(respx_mock)
    history = [
        hist("lead", "hola", id="m1"),
        hist("agent", "¡Hola! Te mando la oferta.", id="m2"),
        hist("agent", None, id="m3", type="image", media={"mediaId": "wa1", "mime": "image/png",
                                                          "fileName": "Oferta de diciembre"}),
        hist("lead", "¿me la mandas otra vez?", id="m4", pending=True),
    ]
    result = await stateless.run_turn(ctx, payload_con_materiales([OFERTA], history=history), organization_id="org_a")
    assert result.action == "replied"
    assert mat.call_count == 0
    sistema = [m["content"] for m in ctx.llm.calls[0]["messages"] if m["role"] == "system"]
    assert "(Ya le mandaste al lead el material «Oferta de diciembre».)" in sistema
    assert {"tool": "send_material", "summary": "intentó mandar un material (falló: ya lo había mandado)", "ok": False} in result.decision["steps"]


async def test_el_texto_que_acompana_al_material_no_se_pierde(respx_mock):
    """Lab 10-dic: «¿cuándo entregan la casa 2 y cuánto cuesta?» → el modelo
    contestó el dato EN LA MISMA ronda en que pidió la imagen, y en la ronda
    siguiente solo agregó la pregunta de cierre. Salía únicamente la pregunta:
    el cliente se quedaba sin precio ni entrega."""
    dato = "La Vivienda 2 es de entrega próxima y cuesta $us 120.000."
    cierre = "¿Te gustaría pasar a verla esta semana?"
    ctx = make_ctx(
        llm=FakeLLM(
            [
                LlmReply(
                    content=dato,
                    tool_calls=[ToolCall(id="t1", name="send_material", arguments={"material_id": "amat_oferta"})],
                ),
                LlmReply(content=cierre),
            ]
        )
    )
    routes = mock_crm_basics(respx_mock, conv_id="cv_mat_txt")
    material_route(respx_mock)
    payload = payload_con_materiales(
        [OFERTA], dispatch_id="dsp_txt", history=[hist("lead", "¿cuándo entregan la casa 2 y cuánto cuesta?", pending=True)]
    )
    result = await stateless.run_turn(ctx, payload, organization_id="org_a")

    assert result.action == "replied"
    enviado = json.loads(routes["messages"].calls[0].request.content)["text"]
    # El dato sale; la ronda final (que en el Lab repetía el mensaje con
    # otras palabras) se descarta cuando ya hubo texto junto a la herramienta.
    assert enviado == dato


async def test_si_el_modelo_repite_el_texto_no_sale_dos_veces(respx_mock):
    """Lab 11-dic: «Ahí te paso la tabla…» + «Ahí te llegó la tabla…»."""
    dato = "Te paso la tabla de precios de diciembre."
    ctx = make_ctx(
        llm=FakeLLM(
            [
                LlmReply(
                    content=dato,
                    tool_calls=[ToolCall(id="t1", name="send_material", arguments={"material_id": "amat_oferta"})],
                ),
                LlmReply(content="Ahí te llegó la tabla. ¿Qué día te queda bien la visita?"),
            ]
        )
    )
    routes = mock_crm_basics(respx_mock, conv_id="cv_mat_dup")
    material_route(respx_mock)
    payload = payload_con_materiales(
        [OFERTA], dispatch_id="dsp_dup", history=[hist("lead", "¿me pasas la tabla?", pending=True)]
    )
    await stateless.run_turn(ctx, payload, organization_id="org_a")
    enviado = json.loads(routes["messages"].calls[0].request.content)["text"]
    assert enviado == dato
