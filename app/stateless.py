"""Despacho v2: el turno SIN estado propio.

Con dispatch v2 el CRM manda TODO lo que Nea necesita para pensar un turno —
`context`/`profile` son los cuerpos EXACTOS de `GET /api/bot/context` y
`GET /api/bot/profile`, `history` es la conversación completa (incluida la voz
del dueño/equipo del negocio, que Nea antes no veía) y `offers` es lo último
que se le ofreció al lead. Este módulo NUNCA usa `ctx.store`: ni
`mark_processed`, ni `bot_conversation`, ni `bot_message`, ni `pending_send`.
El dedup de reintentos del CRM lo resuelve `dispatchId` de su lado (mensajes
idempotentes); aquí el único "estado" que existe vive y muere con el turno
(`app.tools.MemoryOfferBook`).

`app/dispatch.py` es quien decide, por `version`, si un despacho llega aquí o
al camino v1/legacy (`app/turn.py`, sin tocar). Esa frontera la vigila un
test con un Store que revienta ante cualquier llamada (`app.state.NullStore`).
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, SecretStr, field_validator

from app import media
from app.config import access_policy, canonical_identity
from app.crm import CrmClient, CrmConflict, CrmError, CrmPaymentRequired, canonical_handoff_reason
from app.decision import DecisionTrace
from app.hostility import ALERT as HOSTILITY_ALERT, hostile_streak
from app.llm import Llm, LlmAuthFailed, LlmExhausted, LlmNoCredits, OpenAiLlm
from app.multiorg import crm_for
from app.profile import BusinessProfile, profile_from_payload
from app.prompt import (
    TEAM_OWNER_MARKER_PREFIX,
    TEAM_OWNER_NOTE,
    build_system_prompt,
    prompt_version,
)
from app.state import AppContext, Conversation, InboundMessage, OfferedSlot, TurnCommit
from app.tools import TOOL_SCHEMAS, AlreadyBooked, MemoryOfferBook, ToolRuntime, tools_for
from app.turn import _agent_tz

logger = logging.getLogger("nea.stateless")

MAX_TOOL_ROUNDS = 5
SEND_ATTEMPTS = 3  # backoff 1 s, 2 s — el despacho entero tiene 75 s (dispatch.py)

RESET_COMMANDS = frozenset({"/reset", "#reset"})
RESET_NOTICE = (
    "🧹 Listo: memoria reiniciada. Te trato como lead nuevo desde tu próximo "
    "mensaje. (Comando de pruebas, solo líneas autorizadas.)"
)

# mismo mapeo mime→extensión que app/media.py, para el nombre de archivo que
# se le manda a la transcripción (algunos proveedores lo usan para elegir el
# decoder).
_AUDIO_EXT = {
    "audio/ogg": "ogg",
    "audio/mpeg": "mp3",
    "audio/mp4": "m4a",
    "audio/aac": "aac",
    "audio/amr": "amr",
    "audio/wav": "wav",
}


# ------------------------------------------------------------------ tipos ---


class DispatchMediaIn(BaseModel):
    mediaId: str | None = None
    mime: str | None = None
    fileName: str | None = None
    caption: str | None = None
    transcript: str | None = None
    location: dict[str, Any] | None = None
    # Objetos de contacto CRUDOS de Meta (name{formatted_name,first_name} o
    # string; phones[].phone), tal cual los reenvía el CRM — NUNCA
    # normalizados a `list[str]`: eso rechazaba con 400 TODO despacho que
    # tuviera una tarjeta de contacto en el historial. Se renderizan con
    # `_contact_summaries` (nombre + teléfono si hay).
    contacts: list[Any] | None = None


class DispatchHistoryItemIn(BaseModel):
    id: str | None = None
    role: str  # lead | agent | team | owner
    type: str = "text"
    text: str | None = None
    at: str | None = None
    pending: bool = False
    media: DispatchMediaIn | None = None


class DispatchOfferIn(BaseModel):
    startUtc: str
    label: str | None = None


class DispatchLlmIn(BaseModel):
    # Literal, no `str`: un valor mal escrito/capitalizado (p.ej. "OpenRouter")
    # con `str` suelto pasaba silencioso y mandaba la clave de OpenRouter del
    # negocio a api.openai.com (base_url=None por default) — 401 confuso en
    # el proveedor EQUIVOCADO en vez de un 400 claro aquí.
    provider: Literal["openrouter", "openai"]
    model: str
    apiKey: SecretStr


class DispatchPayloadV2(BaseModel):
    """Valida los TIPOS del contrato v2 (400 si no calzan). Los campos v1
    (`contact`, `messages` a nivel raíz) se ignoran a propósito — pydantic los
    descarta solo (default `extra='ignore'`), nunca se declaran aquí."""

    version: int = 2
    # Obligatorio (contrato v2): es la clave de idempotencia de cada envío
    # (ver app/stateless._send) — sin él, un reintento del CRM no podría
    # dedupear el mensaje real en /api/bot/messages.
    dispatchId: str
    attempt: int = 0
    organizationId: str | None = None
    conversationId: str | None = None
    isTest: bool = False
    context: dict[str, Any] = Field(default_factory=dict)
    profile: dict[str, Any] = Field(default_factory=dict)
    history: list[DispatchHistoryItemIn] = Field(default_factory=list)
    offers: list[DispatchOfferIn] = Field(default_factory=list)
    llm: DispatchLlmIn | None = None

    @field_validator("isTest", mode="before")
    @classmethod
    def _is_test_debe_ser_bool(cls, v: Any) -> Any:
        if not isinstance(v, bool):
            raise ValueError("isTest debe ser boolean, no string/número")
        return v


@dataclass
class V2Result:
    """Lo que `app/dispatch.py` traduce al sobre de respuesta del contrato.

    `llm_source` es de quién es la clave que el CRM debe evaluar para
    invalidar: "org" siempre que se haya intentado usar la del negocio —
    incluso si terminó respondiendo la plataforma tras un fallback. El CRM
    solo marca una clave inválida cuando `source == "org"`, así que reportar
    "platform" tras un fallback dejaría la clave rota del negocio viva para
    siempre. `llm_answered_with` (extra, fuera del contrato mínimo) es quién
    contestó DE VERDAD — solo informativo."""

    action: str  # replied | silent | noop | reset
    llm_source: str = "platform"
    llm_status: str = "ok"
    llm_answered_with: str = "platform"
    handoff_reason: str | None = None
    handoff_applied: bool | None = None
    #: Rastro de decisión (app/decision.py) — solo en los turnos que llegaron
    #: al LLM; `None` en noop/silencio previo/reset. Aditivo y opcional.
    decision: dict[str, Any] | None = None


@dataclass
class _LlmState:
    """Qué clave está bajo reporte y quién terminó respondiendo — sobrevive
    aunque `_tool_loop` termine en `LlmExhausted` (la excepción no puede
    cargar esto y el llamador necesita saberlo igual para el `llm` de la
    respuesta).

    `source` se fija UNA vez al arrancar el turno (según si había clave de
    negocio) y NUNCA cambia — es "de quién es la clave en juego", no "quién
    contestó" (ver `V2Result`). Solo `status` y `answered_with` cambian
    durante `_tool_loop`."""

    source: str = "platform"
    status: str = "ok"
    answered_with: str = "platform"


# --------------------------------------------------------------- identidad ---


def turn_identity(payload: DispatchPayloadV2) -> str:
    """La identidad para el lock por (organización, identidad) y la allowlist.

    Pruebas del Laboratorio (`isTest`): una identidad propia por conversación,
    igual que v1 — dos corridas nunca comparten candado ni allowlist. Fuera de
    eso, la del contacto que ya viene en `context` (mismo shape que
    `GET /api/bot/context`): no hace falta el `contact.identity` de nivel
    raíz (campo v1, ignorado en v2)."""
    conversation_id = (payload.conversationId or "").strip()
    if payload.isTest:
        return f"test:{conversation_id}"
    contact = (payload.context or {}).get("contact") or {}
    raw = contact.get("waIdentity") or contact.get("phone") or ""
    return str(raw).strip()


def _normalized(text: str) -> str:
    return " ".join(text.split()).casefold()


def _activation_matches(profile: BusinessProfile, incoming_text: str) -> bool:
    incoming = _normalized(incoming_text)
    return bool(incoming) and any(
        _normalized(m) == incoming for m in profile.activation_messages
    )


def _is_reset_command(pending: list[DispatchHistoryItemIn]) -> bool:
    return any((m.text or "").strip().lower() in RESET_COMMANDS for m in pending)


# ------------------------------------------------------------------ media ---


def _render_location_text(loc: dict[str, Any] | None) -> str:
    """Mismo blindaje que app/media.py._location: jamás "lat None, long None"."""
    loc = loc or {}
    detalles = ", ".join(str(loc[k]) for k in ("name", "address") if loc.get(k))
    lat, lon = loc.get("latitude"), loc.get("longitude")
    coords = f"lat {lat}, long {lon}" if lat is not None and lon is not None else None
    if coords is None and not detalles:
        return "[Compartió su ubicación, pero no llegaron las coordenadas.]"
    cuerpo = f"{detalles} — {coords}" if detalles and coords else (coords or detalles)
    return f"[Compartió su ubicación: {cuerpo}.]"


def _caption_suffix(media_: DispatchMediaIn | None) -> str:
    if media_ and media_.caption:
        return f' Nota junto al envío: "{media_.caption}".'
    return ""


def _contact_name(c: dict[str, Any]) -> str:
    name = c.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    if isinstance(name, dict):
        found = name.get("formatted_name") or name.get("first_name")
        if found:
            return str(found)
    return "Contacto"


def _contact_phone(c: dict[str, Any]) -> str | None:
    phones = c.get("phones")
    if isinstance(phones, list) and phones and isinstance(phones[0], dict):
        phone = phones[0].get("phone")
        if phone:
            return str(phone)
    phone = c.get("phone")
    return str(phone) if phone else None


def _contact_summaries(contacts: Any) -> list[str]:
    """`media.contacts` trae los objetos CRUDOS de Meta (name{formatted_name,
    first_name} o string suelto; phones[].phone) — mismo shape que ingiere el
    CRM (`src/server/inbox/ingest.ts`) sin normalizar. Nunca se declara
    `list[str]` en el modelo (eso rechazaba con 400 cualquier despacho con
    una tarjeta de contacto en el historial): se recorre tolerante aquí."""
    if not isinstance(contacts, list):
        return []
    out: list[str] = []
    for c in contacts:
        if not isinstance(c, dict):
            continue
        name = _contact_name(c)
        phone = _contact_phone(c)
        out.append(f"{name} ({phone})" if phone else name)
    return out


def _settled_media_text(item: DispatchHistoryItemIn) -> str | None:
    """Media de un mensaje YA resuelto (no pendiente de esta ráfaga): solo
    texto, con lo que el CRM ya trae — nunca se vuelve a descargar nada."""
    media_ = item.media
    if item.type == "audio":
        if media_ and media_.transcript:
            return f"[Nota de voz, transcrita]: {media_.transcript}"
        return f"[Nota de voz — sin transcripción disponible.{_caption_suffix(media_)}]"
    if item.type == "location":
        return _render_location_text(media_.location if media_ else None)
    if item.type == "contacts":
        nombres = ", ".join(_contact_summaries(media_.contacts if media_ else None)) or "alguien"
        return f"[Compartió una tarjeta de contacto de: {nombres}.]"
    etiquetas = {
        "image": "una imagen",
        "document": "un documento",
        "video": "un video",
        "sticker": "un sticker",
    }
    etiqueta = etiquetas.get(item.type, "contenido")
    return f"[Envió {etiqueta}.{_caption_suffix(media_)}]"


async def _transcribe_pending_audio(
    media_ctx: AppContext, item: DispatchHistoryItemIn
) -> str:
    """Nota de voz PENDIENTE: si ya trae transcripción del CRM, se usa tal
    cual (jamás se repite la llamada al LLM). Si no, se baja el binario y se
    transcribe SIEMPRE con `media_ctx.llm` — el llamador (run_turn) garantiza
    que ese es el cliente de PLATAFORMA, nunca la clave de un negocio — y se
    escribe de vuelta al CRM antes de seguir (best-effort: un fallo aquí no
    tumba el turno, ver contrato)."""
    media_ = item.media
    if media_ and media_.transcript:
        return f"[Nota de voz del lead, transcrita]: {media_.transcript}"
    honesto = (
        "[El lead mandó una nota de voz que NO pudiste abrir/procesar. Sé "
        "honesta: dile que no la pudiste abrir y pídele el contenido en "
        "texto.]"
    )
    if not media_ or not media_.mediaId:
        return honesto
    try:
        data, mime = await media_ctx.crm.get_media(media_.mediaId)
        mime_clean = (mime or media_.mime or "audio/ogg").split(";")[0].strip()
        ext = _AUDIO_EXT.get(mime_clean, "ogg")
        transcript = await media_ctx.llm.transcribe(
            data, mime_clean, filename=f"nota-de-voz.{ext}"
        )
    except Exception:
        logger.exception(
            "stateless: transcripción de %s falló", media_.mediaId
        )
        return honesto
    if item.id:
        try:
            await media_ctx.crm.post_transcript(item.id, transcript)
        except Exception as exc:
            logger.warning(
                "stateless: no pude escribir la transcripción de %s: %s",
                item.id,
                exc,
            )
    return f"[Nota de voz del lead, transcrita]: {transcript}"


async def _describe_pending_item(
    media_ctx: AppContext, item: DispatchHistoryItemIn
) -> tuple[str | None, str | None]:
    """Todo lo demás (imagen, documento, sticker, video, ubicación,
    contactos) reutiliza app/media.py tal cual — mismo código probado del
    camino legacy, ninguno de esos handlers toca el LLM."""
    media_ = item.media
    msg = InboundMessage(
        wa_message_id=item.id,
        identity="",
        type=item.type,
        text=item.text,
        media_id=media_.mediaId if media_ else None,
        media_mime=media_.mime if media_ else None,
        media_filename=media_.fileName if media_ else None,
        media_caption=media_.caption if media_ else None,
        media_voice=(item.type == "audio"),
        location=media_.location if media_ else None,
        # app/media.py._contacts solo une `contact_names` tal cual (piensa
        # que ya son nombres de texto) — se le pasan las tarjetas YA
        # renderizadas ("Nombre (teléfono)"), no los objetos crudos.
        contact_names=_contact_summaries(media_.contacts if media_ else None),
    )
    part = await media.describe_item(media_ctx, msg)
    return part.text, part.image_data_uri


async def _process_pending(
    media_ctx: AppContext, pending: list[DispatchHistoryItemIn]
) -> tuple[list[str], list[str]]:
    """Baja y describe/transcribe lo pendiente, EN ORDEN — como las ráfagas
    de siempre, solo que la fuente es `payload.history` y no el coalescer."""
    texts: list[str] = []
    images: list[str] = []
    for item in pending:
        if item.type in ("text", "button", "interactive"):
            if item.text:
                texts.append(item.text)
            continue
        if item.type == "audio":
            texts.append(await _transcribe_pending_audio(media_ctx, item))
            continue
        text, image_uri = await _describe_pending_item(media_ctx, item)
        if text:
            texts.append(text)
        if image_uri:
            images.append(image_uri)
    return texts, images


# --------------------------------------------------------------- prompt ---


#: Desde cuántas horas de silencio el agente lo debe saber: menos que esto es
#: la misma charla; más, y "como te decía" suena a robot que no ve el reloj.
GAP_NOTE_HOURS = 6


def _parse_at(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _gap_note(prev: datetime | None, at: datetime | None) -> str | None:
    """Aviso de sistema cuando pasó mucho tiempo entre dos mensajes. Sin él el
    modelo ve un hilo continuo y retoma una charla de hace una semana como si
    fuera de hace un minuto (sin saludar, o volviendo a una oferta vencida)."""
    if prev is None or at is None:
        return None
    hours = (at - prev).total_seconds() / 3600
    if hours < GAP_NOTE_HOURS:
        return None
    if hours < 36:
        cuanto = f"unas {round(hours)} horas"
    else:
        dias = round(hours / 24)
        cuanto = f"{dias} días" if dias < 60 else "más de dos meses"
    return (
        f"(Pasaron {cuanto} sin mensajes en esta conversación. Retómala como "
        "alguien que vuelve a escribir: no sigas como si fuera la misma charla, "
        "y lo que se ofreció antes puede ya no valer.)"
    )


def _history_messages(
    history: list[DispatchHistoryItemIn],
) -> tuple[list[dict[str, Any]], bool]:
    """Historial YA resuelto (sin los pendientes de esta ráfaga, que se unen
    al mensaje final aparte) para el LLM, en orden cronológico. `team`/`owner`
    llevan un marcador — nunca los escribió el lead ni Nea."""
    out: list[dict[str, Any]] = []
    had_team_or_owner = False
    prev_at: datetime | None = None
    for item in history:
        # La pausa se marca también antes de lo pendiente: es justo ahí donde
        # un lead que vuelve después de días necesita que el agente lo note.
        at = _parse_at(item.at)
        gap = _gap_note(prev_at, at)
        if gap:
            out.append({"role": "system", "content": gap})
        if at is not None:
            prev_at = at
        if item.role == "lead" and item.pending:
            continue
        if item.role == "lead":
            text = (
                item.text
                if item.type in ("text", "button", "interactive")
                else _settled_media_text(item)
            )
            if text:
                out.append({"role": "user", "content": text})
        elif item.role == "agent":
            if item.text:
                out.append({"role": "assistant", "content": item.text})
            elif item.media and item.media.fileName:
                # Un material que el agente ya mandó (imagen/PDF sin texto):
                # nota de sistema, no turno de "assistant" — que el modelo no
                # aprenda a escribir marcadores en sus respuestas.
                out.append(
                    {
                        "role": "system",
                        "content": f"(Ya le mandaste al lead el material «{item.media.fileName}».)",
                    }
                )
        else:  # team | owner
            had_team_or_owner = True
            if item.text:
                out.append(
                    {
                        "role": "assistant",
                        "content": f"{TEAM_OWNER_MARKER_PREFIX}: {item.text}",
                    }
                )
    return out, had_team_or_owner


# Envoltura tolerada alrededor del marcador filtrado: negritas/cursivas de
# markdown (`*`, `_`) y comillas (rectas o tipográficas) — el modelo a veces
# "decora" lo que ve en su propio historial en vez de repetirlo literal.
_MARKER_DECOR = r'[\s"\'“”‘’*_]*'
_MARKER_WORDS = r"respuesta\s+de\s+una\s+persona\s+del\s+negocio"
# Solo al INICIO del texto (^): en medio sería parte legítima de la
# respuesta (p.ej. el lead preguntó por esa frase), no una fuga del
# marcador. `re.IGNORECASE` cubre la variante en minúsculas.
_LEAKED_MARKER_RE = re.compile(
    rf"^{_MARKER_DECOR}\[{_MARKER_DECOR}{_MARKER_WORDS}{_MARKER_DECOR}\]{_MARKER_DECOR}:?{_MARKER_DECOR}",
    re.IGNORECASE,
)


def _strip_leaked_marker(text: str) -> str:
    """El modelo VE el marcador de equipo/dueño en su propio historial (como
    turno de "assistant") y a veces lo repite al generar su respuesta —
    literal, en negritas, entre comillas o en minúsculas — eso jamás debe
    llegarle al lead."""
    return _LEAKED_MARKER_RE.sub("", text.lstrip(), count=1)


def _burst_text(item: DispatchHistoryItemIn) -> str | None:
    """El texto de UN mensaje del lead para el conteo de hostilidad: el texto
    tal cual, o — para una nota de voz sin texto propio — su transcripción.
    Sin este fallback, una hostilidad dicha por audio nunca contaba (AC-18
    exige contar la hostilidad SOSTENIDA sin importar el canal)."""
    if item.text:
        return item.text
    if item.type == "audio" and item.media and item.media.transcript:
        return item.media.transcript
    return None


def _bursts(history: list[DispatchHistoryItemIn], pending_text: str) -> list[str]:
    """Agrupa mensajes CONSECUTIVOS del lead en una ráfaga — la hostilidad
    sostenida (AC-18) cuenta ráfagas, no mensajes sueltos. Cualquier mensaje
    de agent/team/owner corta la racha, igual que un mensaje no-hostil."""
    bursts: list[str] = []
    current: list[str] = []
    for item in history:
        if item.role == "lead" and item.pending:
            continue  # el pendiente se agrega aparte, al final
        if item.role == "lead":
            text = _burst_text(item)
            if text:
                current.append(text)
        elif current:
            bursts.append("\n".join(current))
            current = []
    if current:
        bursts.append("\n".join(current))
    if pending_text:
        bursts.append(pending_text)
    return bursts


def _parse_utc(value: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except (TypeError, ValueError, AttributeError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _offers_from_payload(offers: list[DispatchOfferIn]) -> list[OfferedSlot]:
    out: list[OfferedSlot] = []
    for raw in offers:
        start = _parse_utc(raw.startUtc)
        if start is None:
            continue
        out.append(
            OfferedSlot(
                conversation_id=0,
                start_utc=start,
                end_utc=None,
                label=raw.label or raw.startUtc,
            )
        )
    return out


def _already_booked_from_context(context: dict[str, Any]) -> AlreadyBooked | None:
    """La cita YA agendada de este lead (`context.booking.next`, shape real
    HOY: `{id, scheduledAtUtc, label, meetingLink}` — ver
    `server/agencia/bot-perfil.ts:proximaCita` del CRM; ese shape NO incluye
    `linkPending` todavía). Sirve para que un REINTENTO del despacho
    (create_booking/reschedule_booking 2xx en el intento anterior, pero la
    confirmación nunca salió) reconozca la reserva como propia en vez de
    rechazarla por "no ofrecida" — ver `ToolRuntime.already_booked` en
    app/tools.py."""
    next_booking = ((context or {}).get("booking") or {}).get("next")
    if not isinstance(next_booking, dict):
        return None
    start = _parse_utc(str(next_booking.get("scheduledAtUtc") or ""))
    if start is None:
        return None
    return AlreadyBooked(
        start_utc=start,
        label=str(next_booking.get("label") or ""),
        meeting_url=next_booking.get("meetingLink"),
        # El CRM no manda esto hoy (proximaCita no lo incluye) — se lee de
        # todas formas, por si lo agrega: sin el campo, esto es simplemente
        # `bool(None)` = False, el mismo default que había antes.
        link_pending=bool(next_booking.get("linkPending")),
    )


# ------------------------------------------------------------------- LLM ---


def _build_org_llm(llm_in: DispatchLlmIn) -> OpenAiLlm:
    """Cliente del NEGOCIO, vivo solo durante este turno — `run_turn` lo
    cierra siempre en su `finally`. Nunca sirve para transcribir (eso es
    SIEMPRE la plataforma, ver app/llm.py). `max_retries=0`: es un cliente de
    usar y cerrar dentro del presupuesto de 75 s del despacho — a diferencia
    del cliente COMPARTIDO de plataforma (app/main.py, sin este parámetro,
    con el default del SDK — v1/legacy no cambia de comportamiento)."""
    base_url = "https://openrouter.ai/api/v1" if llm_in.provider == "openrouter" else None
    return OpenAiLlm(
        llm_in.apiKey.get_secret_value(), llm_in.model, base_url=base_url, max_retries=0
    )


async def _tool_loop(
    messages: list[dict[str, Any]],
    runtime: ToolRuntime,
    org_llm: Llm | None,
    platform_llm: Llm,
    state: _LlmState,
    trace: DecisionTrace | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> str | None:
    """Rondas de tool-calling hasta obtener texto final (o rendirse) — igual
    que app/turn.py._tool_loop, más el fallback de clave por negocio: si el
    cliente del negocio falla por credenciales/crédito, esta MISMA llamada se
    reintenta YA con la plataforma, y el resto del turno sigue con ella
    (`active` es local a este loop: las rondas siguientes ya no vuelven a
    intentar la del negocio).

    Nota: `state.source` NUNCA se toca aquí — se fija una sola vez al armar
    `state` (ver `run_turn`) y representa de quién es la clave reportada, no
    quién contestó (ver `V2Result`).

    `trace` (rastro de decisión, app/decision.py) registra el modelo del
    cliente que contesta —el de la plataforma tras un fallback—, los tokens
    de cada respuesta y un paso por cada herramienta que se ejecuta; sigue
    lleno aunque el loop termine en `LlmExhausted`."""
    trace = trace if trace is not None else DecisionTrace()
    tools = tools if tools is not None else TOOL_SCHEMAS
    active = org_llm or platform_llm
    trace.use_model(active)
    # Texto que el modelo escribió JUNTO a una llamada a herramienta (típico:
    # da el precio y en la misma ronda pide mandar la imagen). Si existe, ESE
    # es el mensaje: la ronda final, después de la herramienta, casi siempre
    # repite lo mismo con otras palabras («Ahí te paso la tabla» → «Ahí te
    # llegó la tabla»; «te escribe Marcelo» dos veces) — Laboratorio 11-dic.
    # Solo si no hubo texto junto a la herramienta se usa la ronda final.
    previos: list[str] = []
    for _ in range(MAX_TOOL_ROUNDS):
        try:
            reply = await active.complete(messages, tools=tools)
        except (LlmAuthFailed, LlmNoCredits) as exc:
            status = "auth_failed" if isinstance(exc, LlmAuthFailed) else "no_credits"
            if active is platform_llm:
                # La plataforma (sola — sin clave de negocio en este turno —
                # o ya tras el fallback) TAMBIÉN falló por credenciales: no
                # hay a dónde más caer. Se reporta igual (informativo: el CRM
                # solo invalida con `source=="org"`, pero un incidente real
                # de la clave de PLATAFORMA no debe leerse como "ok" en los
                # logs) y nunca debe escapar como 500 — el CRM reintentaría
                # el despacho ENTERO contra las MISMAS claves rotas, una
                # tormenta de reintentos que no arregla nada. Se vuelve un
                # agotamiento normal: silencio + handoff `error`, 200 con el
                # `llm` ya reportado.
                state.status = status
                raise LlmExhausted(str(exc)) from exc
            state.status = status
            state.answered_with = "platform"
            logger.warning(
                "stateless: LLM del negocio falló (%s) — cae a la plataforma", exc
            )
            active = platform_llm
            trace.use_model(active)
            try:
                reply = await active.complete(messages, tools=tools)
            except (LlmAuthFailed, LlmNoCredits) as exc2:
                raise LlmExhausted(str(exc2)) from exc2
        trace.add_usage(reply.usage)
        if not reply.tool_calls:
            return unir_textos(previos) if previos else reply.content
        if reply.content and reply.content.strip():
            previos.append(reply.content)
        messages.append(
            {
                "role": "assistant",
                "content": reply.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in reply.tool_calls
                ],
            }
        )
        for tc in reply.tool_calls:
            result = await runtime.execute(tc.name, tc.arguments)
            trace.add_step(tc.name, tc.arguments, result)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result, ensure_ascii=False, default=str),
                }
            )
    logger.warning("stateless: demasiadas rondas de herramientas — corto sin texto")
    return None


def unir_textos(partes: list[str]) -> str | None:
    """Une el texto de las rondas de un turno en un solo mensaje, en orden,
    sin repetir una parte que el modelo volvió a escribir igual (o que ya
    está contenida en otra)."""
    limpias = [p.strip() for p in partes if p and p.strip()]
    out: list[str] = []
    for parte in limpias:
        if any(parte in ya for ya in out):
            continue
        out = [ya for ya in out if ya not in parte]
        out.append(parte)
    return "\n\n".join(out) or None


# ----------------------------------------------------------------- envío ---


async def _send(
    crm: CrmClient,
    conversation_id: str,
    text: str,
    *,
    dispatch_id: str | None,
    commit: TurnCommit | None,
) -> bool:
    """Envía vía el CRM con `dispatchId`/`seq` (mensajes idempotentes, PR 2A).

    El commit se marca SOLO tras un 2xx — a diferencia de app/turn.py._send,
    que lo marca antes de intentar (ahí hace falta: sin envío idempotente, un
    reintento del turno completo podría mandar una SEGUNDA respuesta real).
    Aquí no: sin `pending_send` que encole el resultado, una respuesta que
    nunca se confirmó DEBE volver 5xx para que el CRM reintente el despacho —
    reintentar es seguro porque el CRM dedupea por el mismo `dispatchId`.
    """
    last_error: Exception | None = None
    for attempt in range(SEND_ATTEMPTS):
        try:
            await crm.send_message(conversation_id, text, dispatch_id=dispatch_id, seq=0)
        except CrmConflict as exc:
            if exc.code == "send_in_progress" and attempt < SEND_ATTEMPTS - 1:
                logger.warning(
                    "envío v2: send_in_progress (intento %d) — reintento", attempt + 1
                )
                last_error = exc
                await asyncio.sleep(1.0 * (attempt + 1))
                continue
            if exc.code == "send_in_progress":
                raise  # agotó reintentos con el CRM en vuelo: 5xx, que reintente el despacho
            # ai_paused / window_closed: silencio respetuoso, sin reintento.
            logger.info("envío v2 bloqueado por el CRM (%s) — silencio", exc.code)
            return False
        except CrmPaymentRequired:
            logger.warning("envío v2: 402 (límite del plan) — final, silencio")
            return False
        except CrmError as exc:
            last_error = exc
            logger.warning("envío v2 falló (intento %d): %s", attempt + 1, exc)
            if attempt < SEND_ATTEMPTS - 1:
                await asyncio.sleep(2.0**attempt)
                continue
            raise
        else:
            if commit is not None:
                commit.mark()
            return True
    if last_error is not None:
        raise last_error
    return False


def _materials_already_sent(history: list[DispatchHistoryItemIn]) -> frozenset[str]:
    """Títulos de los materiales que el agente YA mandó en esta conversación
    (el CRM guarda el envío con el título como nombre de archivo; el PDF con
    su extensión)."""
    out: set[str] = set()
    for item in history:
        if item.role != "agent" or item.text or not item.media or not item.media.fileName:
            continue
        name = item.media.fileName.strip()
        out.add(name)
        if name.lower().endswith(".pdf"):
            out.add(name[:-4])
    return frozenset(out)


async def _send_materials(
    crm: CrmClient,
    conversation_id: str,
    materials: list[Any],
    *,
    dispatch_id: str | None,
) -> int:
    """Manda los materiales que el modelo pidió, DESPUÉS del texto (seq 1, 2…
    — el texto es seq 0). Best-effort: el texto ya salió y el turno ya está
    comprometido; un material que no sale se registra y no tumba nada. Con el
    mismo `dispatch_id`/`seq` el CRM no duplica un reintento."""
    sent = 0
    for seq, material in enumerate(materials, start=1):
        for attempt in range(SEND_ATTEMPTS):
            try:
                await crm.send_material(
                    conversation_id, material.id, dispatch_id=dispatch_id, seq=seq
                )
                sent += 1
                break
            except CrmConflict as exc:
                if exc.code == "send_in_progress" and attempt < SEND_ATTEMPTS - 1:
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue
                logger.info("material %s bloqueado por el CRM (%s)", material.id, exc.code)
                if exc.code in ("ai_paused", "window_closed"):
                    return sent  # nada más va a salir en esta conversación
                break
            except CrmPaymentRequired:
                return sent
            except CrmError as exc:
                logger.warning(
                    "material %s falló (intento %d): %s", material.id, attempt + 1, exc
                )
                if attempt < SEND_ATTEMPTS - 1:
                    await asyncio.sleep(2.0**attempt)
                    continue
                break
    return sent


async def _safe_handoff(crm: CrmClient, conversation_id: str, reason: str) -> bool:
    try:
        await crm.post_handoff(conversation_id, reason)
        logger.info("stateless: handoff registrado (reason=%s)", reason)
        return True
    except CrmError as exc:
        logger.error("stateless: no pude registrar el handoff (%s): %s", reason, exc)
        return False


async def _run_reset(
    crm: CrmClient,
    payload: DispatchPayloadV2,
    *,
    conversation_id: str,
    commit: TurnCommit | None,
) -> V2Result:
    """`/reset` en v2: sin `bot_conversation` que borrar, el CRM es quien
    limpia SU cursor de memoria y manda el aviso — Nea solo se lo pide."""
    await crm.post_reset(conversation_id, notice=RESET_NOTICE, dispatch_id=payload.dispatchId)
    if commit is not None:
        commit.mark()
    logger.info("stateless %s: reset de pruebas ejecutado", conversation_id)
    return V2Result(action="reset")


# ------------------------------------------------------------------ turno ---


async def run_turn(
    ctx: AppContext,
    payload: DispatchPayloadV2,
    *,
    organization_id: str,
    commit: TurnCommit | None = None,
) -> V2Result:
    """Corre UN turno v2 completo. `ctx.store` NUNCA se toca — todo lo que se
    necesita ya viene en `payload` (ver el docstring del módulo).

    Los turnos que llegan al LLM devuelven además `decision` (rastro de
    decisión, app/decision.py); el reloj de su `latencyMs` arranca aquí."""
    trace = DecisionTrace()
    context = payload.context or {}
    conv_info = dict(context.get("conversation") or {})
    conversation_id = (payload.conversationId or "").strip()

    pending = [m for m in payload.history if m.role == "lead" and m.pending]
    if not pending:
        logger.info("stateless %s: nada pendiente — noop", conversation_id)
        return V2Result(action="noop")

    identity = turn_identity(payload)
    restricted, allowed = access_policy(ctx.settings, context)
    bypass = payload.isTest
    in_allowlist = restricted and canonical_identity(identity) in allowed
    if restricted and not bypass and not in_allowlist:
        logger.info(
            "stateless %s: %s no autorizado — silencio", conversation_id, identity
        )
        return V2Result(action="silent")

    scoped_crm = crm_for(ctx, organization_id)

    if _is_reset_command(pending) and (bypass or in_allowlist):
        return await _run_reset(
            scoped_crm, payload, conversation_id=conversation_id, commit=commit
        )

    profile = profile_from_payload(payload.profile or {}, default_name=ctx.settings.agent_name)

    if not conv_info.get("aiEnabled", False):
        pending_text = "\n".join(m.text for m in pending if m.text)
        if not profile.activation_enabled or not _activation_matches(profile, pending_text):
            logger.info(
                "stateless %s: chat pausado y sin mensaje activador — silencio",
                conversation_id,
            )
            return V2Result(action="silent")
        try:
            await scoped_crm.post_activate(conversation_id)
        except CrmError as exc:
            # Se propaga (dispatch.py la vuelve 5xx, nada comprometido
            # todavía) para que el CRM reintente — igual que v1 en modo
            # estricto (app/turn.py: `if strict: raise`). v2 ES ese modo
            # estricto siempre: degradar a silencio aquí dejaría el mensaje
            # activador respondido con "nada" para siempre, sin reintento.
            logger.warning(
                "stateless %s: no pude activar el chat (%s) — 5xx para reintentar",
                conversation_id,
                exc,
            )
            raise
        conv_info["aiEnabled"] = True
        logger.info("stateless %s: IA activada por mensaje configurado", conversation_id)

    if not conv_info.get("windowOpen", False):
        logger.info("stateless %s: ventana de 24 h cerrada — silencio", conversation_id)
        return V2Result(action="silent")

    try:
        await scoped_crm.post_typing(conversation_id)
    except Exception as exc:  # best-effort absoluto (007)
        logger.debug("stateless %s: typing falló (%s) — sigo", conversation_id, exc)

    # ctx de PLATAFORMA para media/transcripción: crm de la organización, llm
    # SIEMPRE el de ctx (nunca la clave de un negocio — ver app/llm.py).
    media_ctx = dataclasses.replace(ctx, crm=scoped_crm)
    pending_texts, image_uris = await _process_pending(media_ctx, pending)
    if not pending_texts and not image_uris:
        logger.info("stateless %s: nada procesable en la ráfaga — silencio", conversation_id)
        return V2Result(action="silent")
    final_user_text = "\n".join(pending_texts)

    history_messages, had_team_or_owner = _history_messages(payload.history)
    streak = hostile_streak(_bursts(payload.history, final_user_text))

    offer_book = MemoryOfferBook(_offers_from_payload(payload.offers))
    fake_conv = Conversation(
        id=0,
        wa_identity=identity or conversation_id,
        greeted=bool(conv_info.get("agentHasSpoken")),
    )
    system = build_system_prompt(
        profile=profile,
        context=context,
        conv=fake_conv,
        offered=await offer_book.get(),
        tz=_agent_tz(ctx.settings, profile),
    )
    trace.prompt_version = prompt_version(profile)
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
    if had_team_or_owner:
        messages.append({"role": "system", "content": TEAM_OWNER_NOTE})
    messages += history_messages
    if streak >= 3:
        messages.append({"role": "system", "content": HOSTILITY_ALERT})
    final_content: Any = final_user_text
    if image_uris:
        final_content = [{"type": "text", "text": final_user_text}] + [
            {"type": "image_url", "image_url": {"url": uri}} for uri in image_uris
        ]
    messages.append({"role": "user", "content": final_content})

    runtime = ToolRuntime(
        ctx=media_ctx,
        conv=None,
        crm_conversation_id=conversation_id,
        profile=profile,
        # `commit=None`, NUNCA `commit=commit`: `_book_session` marca el
        # commit ANTES de reservar (ver app/tools.py, necesario en v1 donde
        # el envío no es idempotente). En v2 eso es un bug — un
        # create_booking 201 seguido de un envío que agota sus reintentos
        # marcaría "comprometido" sin que el lead haya recibido NADA, y
        # dispatch.py respondería 200 (sin reintento posible: no hay
        # pending_send en v2 que rescate ese mensaje). El ÚNICO commit válido
        # en v2 es el de `_send`, tras su propio 2xx.
        commit=None,
        offers=offer_book,
        already_booked=_already_booked_from_context(context),
        materials_already_sent=_materials_already_sent(payload.history),
    )
    org_llm = _build_org_llm(payload.llm) if payload.llm is not None else None
    # `source` se fija UNA vez aquí y no cambia — ver el docstring de
    # `_LlmState`/`V2Result` (es de quién es la clave, no quién contestó).
    state = _LlmState(
        source="org" if org_llm is not None else "platform",
        answered_with="org" if org_llm is not None else "platform",
    )
    try:
        try:
            final_text = await _tool_loop(
                messages, runtime, org_llm, ctx.llm, state, trace, tools_for(profile)
            )
        except LlmExhausted as exc:
            logger.error(
                "stateless %s: LLM agotó reintentos (%s) — silencio + handoff error",
                conversation_id,
                exc,
            )
            applied = await _safe_handoff(scoped_crm, conversation_id, "error")
            return V2Result(
                action="silent",
                llm_source=state.source,
                llm_status=state.status,
                llm_answered_with=state.answered_with,
                handoff_reason="error",
                handoff_applied=applied,
                decision=trace.to_dict(),
            )
    finally:
        if org_llm is not None:
            await org_llm.aclose()

    if streak >= 3 and runtime.handoff_reason is None:
        runtime.handoff_reason = "hostilidad"

    sent = False
    if final_text and final_text.strip():
        # El modelo ve el marcador de equipo/dueño en su propio historial y a
        # veces lo repite — nunca debe llegarle al lead (ver
        # `_strip_leaked_marker`).
        texto = _strip_leaked_marker(final_text.strip())
        if not texto:
            # El modelo solo repitió el marcador (o una variante) y no dijo
            # NADA más — un 200 silencioso aquí sería peor que agotado: nadie
            # se entera de que la conversación se quedó sin respuesta. Se
            # trata como el mismo fallo que un LLM agotado (silencio +
            # handoff), respetando un handoff que el modelo YA hubiera
            # decidido en esta misma ronda (p.ej. el backstop de hostilidad).
            logger.error(
                "stateless %s: la respuesta del modelo quedó vacía tras "
                "quitar el marcador filtrado — se trata como agotado",
                conversation_id,
            )
            reason = runtime.handoff_reason or "error"
            applied = await _safe_handoff(scoped_crm, conversation_id, reason)
            return V2Result(
                action="silent",
                llm_source=state.source,
                llm_status=state.status,
                llm_answered_with=state.answered_with,
                handoff_reason=canonical_handoff_reason(reason),
                handoff_applied=applied,
                decision=trace.to_dict(),
            )
        sent = await _send(
            scoped_crm,
            conversation_id,
            texto,
            dispatch_id=payload.dispatchId,
            commit=commit,
        )

    # Los materiales (imagen/PDF) salen DESPUÉS del texto y ANTES del handoff
    # (con la IA ya en pausa el CRM los rechazaría con 409 ai_paused).
    if sent and runtime.materials_to_send:
        await _send_materials(
            scoped_crm,
            conversation_id,
            runtime.materials_to_send,
            dispatch_id=payload.dispatchId,
        )

    # El handoff se ejecuta DESPUÉS de la despedida (si no, el CRM la rechaza
    # con 409 ai_paused) — igual que en app/turn.py.
    handoff_applied: bool | None = None
    handoff_reason: str | None = None
    if runtime.handoff_reason is not None:
        handoff_reason = canonical_handoff_reason(runtime.handoff_reason)
        handoff_applied = await _safe_handoff(scoped_crm, conversation_id, runtime.handoff_reason)

    return V2Result(
        action="replied" if sent else "silent",
        llm_source=state.source,
        llm_status=state.status,
        llm_answered_with=state.answered_with,
        handoff_reason=handoff_reason,
        handoff_applied=handoff_applied,
        decision=trace.to_dict(),
    )
