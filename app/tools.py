"""Herramientas del LLM: update_ficha, propose_slots, book_session, route_out, handoff.

La validación es server-side: `book_session` SOLO acepta slots previamente
ofrecidos (tabla offered_slots, comparación por epoch exacto). Un fallo del
CRM dentro de una tool regresa `{"ok": false, ...}` al LLM — nunca tumba el
turno.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from app.crm import AgendaUnavailable, CrmError, SlotTaken
from app.profile import BusinessProfile, Material
from app.state import AppContext, Conversation, OfferedSlot, TurnCommit

logger = logging.getLogger("nea.tools")

MAX_OFFERED = 3
#: Cuántos horarios del catálogo del CRM quedan reservables (y a la vista del
#: buscador). Antes se cortaba en MAX_OFFERED: de los 48 que manda el CRM solo
#: llegaban los 3 primeros (el jueves a las 9, 11 y 12) y el agente le decía
#: «el viernes en la tarde no tengo» a quien sí tenía hueco (Lumen, 30-12).
MAX_CATALOGO = 60


class OfferBook(Protocol):
    """Dónde vive "lo que ya se le ofreció a este lead" — el catálogo que
    `book_session` valida por epoch exacto (ver `_book_session`). Dos
    implementaciones: una respaldada por el Store (v1/legacy, la de
    siempre) y una puramente en memoria (despacho v2, sembrada de
    `payload.offers` — sin base de datos que tocar)."""

    async def get(self) -> list[OfferedSlot]: ...
    async def replace(self, slots: list[OfferedSlot]) -> None: ...
    async def clear(self) -> None: ...


class StoreOfferBook:
    """Adaptador delgado sobre el Store — el camino de siempre (v1/legacy)."""

    def __init__(self, store: Any, conversation_id: int) -> None:
        self._store = store
        self._conversation_id = conversation_id

    async def get(self) -> list[OfferedSlot]:
        return await self._store.get_offered_slots(self._conversation_id)

    async def replace(self, slots: list[OfferedSlot]) -> None:
        await self._store.replace_offered_slots(self._conversation_id, slots)

    async def clear(self) -> None:
        await self._store.clear_offered_slots(self._conversation_id)


class MemoryOfferBook:
    """Catálogo en memoria, vivo solo durante ESTE turno (despacho v2): se
    siembra de `payload.offers` y `propose_slots` lo reemplaza — jamás toca
    el Store (Nea no guarda nada en v2)."""

    def __init__(self, initial: list[OfferedSlot] | None = None) -> None:
        self._slots = list(initial or [])

    async def get(self) -> list[OfferedSlot]:
        return list(self._slots)

    async def replace(self, slots: list[OfferedSlot]) -> None:
        self._slots = list(slots)

    async def clear(self) -> None:
        self._slots = []


@dataclass
class AlreadyBooked:
    """La cita YA agendada de este lead, tal como la trae `context.booking.next`
    del despacho v2 (`{scheduledAtUtc, label, meetingLink}` — el shape real
    del CRM, `server/agencia/bot-perfil.ts:proximaCita`, no incluye
    `linkPending` hoy; se lee igual, por si el CRM lo agrega, y se queda en
    `False` mientras no lo mande). Existe para un caso puntual pero real:
    `create_booking`/`reschedule_booking` respondió 2xx pero el envío de la
    confirmación agotó sus reintentos (v2 no tiene `pending_send` que la
    rescate — ver app/stateless._send) y el turno completo se reintenta. En
    ESE reintento, el catálogo de horarios ofrecidos (`OfferBook`) es nuevo y
    ya NO trae el horario reservado — sin esto, `_book_session` lo rechazaría
    como "no ofrecido" e intentaría reservar una SEGUNDA vez."""

    start_utc: datetime
    label: str
    meeting_url: str | None = None
    link_pending: bool = False


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "update_ficha",
            "description": (
                "Guarda o actualiza la ficha del lead en el CRM (merge: solo los "
                "campos que mandes). Llámala en cuanto descubras un dato nuevo."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "rubro": {"type": "string"},
                    "rol": {
                        "type": "string",
                        "description": "dueno | hijo_del_dueno | empleado | otro",
                    },
                    "tamano_aprox": {"type": "string"},
                    "sistemas": {"type": "string"},
                    "dolor_principal": {"type": "string"},
                    "geo": {"type": "string"},
                    "calificado": {"type": "boolean"},
                    "resultado": {
                        "type": "string",
                        "description": "agendo | dio_diy | handoff | sin_respuesta",
                    },
                    "notas": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_slots",
            "description": (
                "Consulta la disponibilidad real de la agenda del negocio y te "
                "regresa hasta 3 horarios para ofrecer al lead (con etiqueta en "
                "español). SOLO estos horarios serán reservables después."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "fecha": {
                        "type": "string",
                        "description": (
                            "Si el lead pidió un día: la fecha YYYY-MM-DD (calcúlala con "
                            "la fecha de hoy del prompt; «el viernes» = el próximo viernes)"
                        ),
                    },
                    "franja": {
                        "type": "string",
                        "enum": ["mañana", "tarde", "noche"],
                        "description": "Si el lead pidió mañana (antes de 12), tarde (12 a 19) o noche",
                    },
                    "hora": {
                        "type": "string",
                        "description": "Si el lead pidió una hora: HH:MM en 24 h, hora del negocio",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_session",
            "description": (
                "Reserva la cita en uno de los horarios previamente ofrecidos. "
                "start_utc debe ser EXACTAMENTE el start_utc de un slot ofrecido "
                "en esta conversación."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_utc": {
                        "type": "string",
                        "description": "ISO 8601 UTC del slot elegido, tal cual se ofreció",
                    }
                },
                "required": ["start_utc"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reschedule_session",
            "description": (
                "Mueve la cita YA agendada de este lead a otro horario. Úsala "
                "solo cuando el lead pide cambiar una cita que ya tiene. Igual "
                "que book_session, start_utc debe ser de un slot que ofreciste "
                "en esta conversación: llama antes a propose_slots."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_utc": {
                        "type": "string",
                        "description": "ISO 8601 UTC del nuevo slot, tal cual se ofreció",
                    }
                },
                "required": ["start_utc"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "route_out",
            "description": (
                "Marca al lead como no calificado (hoy). Después despídete con "
                "honestidad, compartiendo los recursos alternativos del negocio "
                "si existen, puerta abierta."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "handoff",
            "description": (
                "Pasa la conversación a un humano del negocio y pausa la IA. Tu "
                "mensaje de despedida se envía ANTES de la pausa — salvo en el "
                "handoff por hostilidad, donde cierras sobrio sin anunciarlo."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Motivo breve (p.ej. 'pidió humano', 'duda fuera del conocimiento')",
                    }
                },
            },
        },
    },
]


#: Solo se le ofrece al modelo cuando el negocio subió materiales (ver
#: `tools_for`): sin nada que mandar, una herramienta de más solo invita a
#: inventar un id.
SEND_MATERIAL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "send_material",
        "description": (
            "Manda al lead una imagen o PDF del negocio (de la lista MATERIALES "
            "del perfil), justo DESPUÉS de tu mensaje de texto. Úsala cuando "
            "corresponda según el 'cuándo' de ese material, una sola vez por "
            "conversación."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "material_id": {
                    "type": "string",
                    "description": "El id EXACTO del material, tal cual aparece en la lista",
                }
            },
            "required": ["material_id"],
        },
    },
}


def tools_for(profile: BusinessProfile | None) -> list[dict[str, Any]]:
    """Las herramientas que ve el modelo para este negocio."""
    if profile is not None and profile.materials:
        return [*TOOL_SCHEMAS, SEND_MATERIAL_SCHEMA]
    return TOOL_SCHEMAS


def _iso_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_utc(value: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except (TypeError, ValueError, AttributeError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _slots_from_payload(
    conversation_id: int, raw_slots: list[dict[str, Any]]
) -> list[OfferedSlot]:
    """Convierte slots del CRM ({startUtc,endUtc,label}) a OfferedSlot, tolerante."""
    out: list[OfferedSlot] = []
    for raw in raw_slots[:MAX_CATALOGO]:
        start = _parse_utc(str(raw.get("startUtc") or ""))
        if start is None:
            continue
        end = _parse_utc(str(raw.get("endUtc") or "")) if raw.get("endUtc") else None
        out.append(
            OfferedSlot(
                conversation_id=conversation_id,
                start_utc=start,
                end_utc=end,
                label=str(raw.get("label") or _iso_z(start)),
            )
        )
    return out


def _slots_for_llm(slots: list[OfferedSlot]) -> list[dict[str, str]]:
    return [{"start_utc": _iso_z(s.start_utc), "label": s.label} for s in slots]


_DIAS_SEMANA = {
    "lunes": 0, "martes": 1, "miercoles": 2, "miércoles": 2, "jueves": 3,
    "viernes": 4, "sabado": 5, "sábado": 5, "domingo": 6,
}
_FRANJAS = {"mañana": (0, 12), "manana": (0, 12), "tarde": (12, 19), "noche": (19, 24)}


def _fecha_pedida(valor: str, hoy: date) -> date | None:
    """YYYY-MM-DD, o el nombre de un día («viernes» = el próximo, hoy incluido)."""
    texto = valor.strip().lower()
    if not texto:
        return None
    try:
        return date.fromisoformat(texto[:10])
    except ValueError:
        pass
    for nombre, dia in _DIAS_SEMANA.items():
        if nombre in texto:
            return hoy + timedelta(days=(dia - hoy.weekday()) % 7)
    return None


def _minutos(valor: str) -> int | None:
    partes = valor.strip().replace("h", ":").split(":")
    try:
        h = int(partes[0])
        m = int(partes[1]) if len(partes) > 1 and partes[1] else 0
    except ValueError:
        return None
    return h * 60 + m if 0 <= h < 24 and 0 <= m < 60 else None


def elegir_para_ofrecer(
    catalogo: list[OfferedSlot],
    tz: ZoneInfo,
    *,
    fecha: str | None = None,
    franja: str | None = None,
    hora: str | None = None,
    now: datetime | None = None,
) -> tuple[list[OfferedSlot], str | None]:
    """
    Los (hasta) 3 horarios del catálogo que van con lo que pidió el lead, y una
    nota cuando no hay exactamente eso. PURA.

    El modelo no busca bien en una lista de 48: miraba los primeros y decía
    «no tengo». Aquí se filtra por día, franja y hora, y si no hay nada así se
    ofrece lo más cercano DICIENDO que no es lo pedido, nunca «está lleno» sin
    mirar.
    """
    hoy = (now or datetime.now(timezone.utc)).astimezone(tz).date()
    dia = _fecha_pedida(fecha, hoy) if fecha else None
    rango = _FRANJAS.get((franja or "").strip().lower())
    objetivo = _minutos(hora) if hora else None
    local = [(s, s.start_utc.astimezone(tz)) for s in catalogo]

    def en_franja(t: datetime) -> bool:
        return rango is None or rango[0] <= t.hour < rango[1]

    def cercania(t: datetime) -> int:
        return abs(t.hour * 60 + t.minute - objetivo) if objetivo is not None else 0

    if dia is None and rango is None and objetivo is None:
        return [s for s, _ in local[:MAX_OFFERED]], None

    del_dia = [(s, t) for s, t in local if dia is None or t.date() == dia]
    exactos = [(s, t) for s, t in del_dia if en_franja(t)]
    if exactos:
        exactos.sort(key=lambda st: (cercania(st[1]), st[1]))
        elegidos = sorted(exactos[:MAX_OFFERED], key=lambda st: st[1])
        return [s for s, _ in elegidos], None
    if del_dia:
        # Ese día hay, pero no en esa franja: lo más cercano de ese mismo día.
        centro = (rango[0] + rango[1]) * 30 if rango else (objetivo or 0)
        del_dia.sort(key=lambda st: abs(st[1].hour * 60 + st[1].minute - centro))
        elegidos = sorted(del_dia[:MAX_OFFERED], key=lambda st: st[1])
        return [s for s, _ in elegidos], (
            "ese día no hay horarios en la franja pedida; estos son los más cercanos de ese mismo día"
        )
    # Ese día no hay nada: misma franja en los días siguientes.
    despues = [(s, t) for s, t in local if (dia is None or t.date() > dia) and en_franja(t)]
    resto = despues or local
    elegidos = resto[:MAX_OFFERED]
    return [s for s, _ in elegidos], (
        "ese día no hay horarios; estos son los más cercanos"
        + (" en la misma franja" if despues and rango else "")
    )


class ToolRuntime:
    """Ejecuta las tool-calls de UN turno y acumula sus efectos."""

    def __init__(
        self,
        ctx: AppContext,
        conv: Conversation | None,
        crm_conversation_id: str,
        profile: BusinessProfile | None = None,
        commit: TurnCommit | None = None,
        offers: OfferBook | None = None,
        already_booked: AlreadyBooked | None = None,
        materials_already_sent: frozenset[str] = frozenset(),
    ) -> None:
        self._ctx = ctx
        self._conv = conv
        self._crm_conv_id = crm_conversation_id
        self._profile = profile or BusinessProfile()
        self._commit = commit
        # v1/legacy (offers=None, comportamiento de SIEMPRE): respaldado por
        # el Store, requiere un `conv` real. v2 (despacho sin estado) siempre
        # pasa su propio MemoryOfferBook — `conv` puede venir None.
        conv_id = conv.id if conv is not None else 0
        self._offers: OfferBook = offers or StoreOfferBook(ctx.store, conv_id)
        # Solo para ESTAMPAR OfferedSlot.conversation_id (metadato informativo
        # de _slots_from_payload; las búsquedas reales van por self._offers).
        self._conv_id_for_slots = conv_id
        # None salvo en v2 (ver AlreadyBooked): la cita YA agendada de este
        # lead, para reconocer un book_session/reschedule_session repetido
        # sobre ESE mismo horario como éxito idempotente, no como error.
        self._already_booked = already_booked
        # True mientras `_already_booked` siga siendo el snapshot de
        # `context.booking.next` que llegó ANTES de que este turno corriera
        # una sola tool-call — es decir, mientras el atajo de abajo pueda
        # seguir siendo un reintento LEGÍTIMO del despacho (el mismo turno,
        # repetido porque el envío falló) y no una segunda tool-call sobre
        # algo que ESTE turno acaba de reservar/mover por su cuenta. Se
        # apaga en cuanto una reserva/movida de ESTE turno tiene éxito (ver
        # `_book_session`): a partir de ahí, un tool-call repetido sobre el
        # mismo horario es un error del modelo, no un reintento — y debe
        # caer al camino normal (ofertados), nunca a otro atajo silencioso.
        self._already_booked_is_retry_snapshot = already_booked is not None
        # Efectos observables por turn.py:
        self.handoff_reason: str | None = None  # se ejecuta DESPUÉS de la despedida
        self.booked = False
        self.routed_out = False
        self.proposed = False
        #: Materiales a mandar DESPUÉS del texto del turno, en orden.
        self.materials_to_send: list[Material] = []
        #: Títulos que el historial ya muestra enviados en esta conversación.
        self._materials_already_sent = materials_already_sent

    async def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "update_ficha":
                return await self._update_ficha(args)
            if name == "propose_slots":
                return await self._propose_slots(args)
            if name == "book_session":
                return await self._book_session(args)
            if name == "reschedule_session":
                return await self._book_session(args, mover=True)
            if name == "route_out":
                return await self._route_out()
            if name == "handoff":
                return self._handoff(args)
            if name == "send_material":
                return self._send_material(args)
            logger.warning("tools: herramienta desconocida %r", name)
            return {"ok": False, "error": f"herramienta desconocida: {name}"}
        except CrmError as exc:
            logger.warning("tools: %s falló contra el CRM: %s", name, exc)
            return {
                "ok": False,
                "error": "crm_error",
                "detalle": "no pude completar la acción; continúa la conversación o haz handoff",
            }

    async def _update_ficha(self, args: dict[str, Any]) -> dict[str, Any]:
        # Tolera el drift del LLM: manda lo que haya, el CRM normaliza flojo.
        ficha = {k: v for k, v in args.items() if v is not None}
        if not ficha:
            return {"ok": True, "nota": "sin campos nuevos"}
        await self._ctx.crm.put_ficha(self._crm_conv_id, ficha)
        return {"ok": True}

    def _tz(self) -> ZoneInfo:
        """La misma zona con la que el CRM etiqueta los huecos (ver turn._agent_tz)."""
        for nombre in (
            self._profile.timezone,
            getattr(self._ctx.settings, "agent_timezone", None),
            "America/Mexico_City",
        ):
            try:
                if nombre:
                    return ZoneInfo(nombre.strip())
            except Exception:
                continue
        return ZoneInfo("America/Mexico_City")

    async def _propose_slots(self, args: dict[str, Any] | None = None) -> dict[str, Any]:
        args = args or {}
        try:
            payload = await self._ctx.crm.get_availability(self._crm_conv_id)
        except AgendaUnavailable:
            # El CRM de este cliente no tiene agenda: no es un fallo, es que
            # aquí no se agenda. El agente coordina con un humano.
            return {
                "ok": False,
                "error": "sin_agenda",
                "detalle": "esta instancia no agenda; usa handoff para coordinar directo",
            }
        slots = _slots_from_payload(self._conv_id_for_slots, payload["slots"])
        if not slots:
            return {
                "ok": False,
                "error": "sin_disponibilidad",
                "detalle": "no hay horarios abiertos; ofrece handoff para coordinar directo",
            }
        await self._offers.replace(slots)
        self.proposed = True
        para_ofrecer, nota = elegir_para_ofrecer(
            slots,
            self._tz(),
            fecha=str(args.get("fecha") or "") or None,
            franja=str(args.get("franja") or "") or None,
            hora=str(args.get("hora") or "") or None,
        )
        result: dict[str, Any] = {
            "ok": True,
            # Lo que se le muestra al lead. El catálogo entero (todo lo que el
            # CRM registró como ofrecido) sigue siendo reservable.
            "slots": _slots_for_llm(para_ofrecer),
            "dias_con_agenda": payload["dias_con_agenda"],
            "instrucciones": (
                "ofrece estos slots con su etiqueta tal cual. Si el lead pide otro "
                "día, franja u hora, vuelve a llamar propose_slots con fecha, "
                "franja u hora: no digas que no hay sin haber buscado así. Un día "
                "que no esté en dias_con_agenda, el negocio lo tiene cerrado — "
                "dilo, no lo prometas."
            ),
        }
        if nota:
            result["nota"] = nota + " — dilo así, sin decir que está lleno."
        return result

    async def _book_session(
        self, args: dict[str, Any], *, mover: bool = False
    ) -> dict[str, Any]:
        """
        Reserva (`mover=False`) o mueve (`mover=True`) la cita.

        Es el mismo camino a propósito: las dos operaciones tienen las mismas
        reglas —solo un horario ofrecido, y el hueco tiene que seguir libre— y
        los mismos 409. Duplicarlo sería duplicar también los errores.
        """
        wanted = _parse_utc(str(args.get("start_utc") or ""))
        offered = await self._offers.get()
        if wanted is None:
            return {
                "ok": False,
                "error": "start_utc_invalido",
                "slots_ofrecidos": _slots_for_llm(offered),
            }
        # Validación server-side por epoch exacto: solo lo ofrecido es reservable.
        chosen = next(
            (s for s in offered if int(s.start_utc.timestamp()) == int(wanted.timestamp())),
            None,
        )
        if chosen is None:
            already = self._already_booked
            if (
                self._already_booked_is_retry_snapshot
                and already is not None
                and int(already.start_utc.timestamp()) == int(wanted.timestamp())
            ):
                # Reintento del DESPACHO (no de este turno): la reserva YA
                # existía ANTES de que este turno corriera una sola tool-call
                # (create_booking/reschedule_booking del CRM son idempotentes
                # por conversación+startUtc) y este catálogo — nuevo en este
                # intento — no la re-ofrece porque ya está ocupada. Éxito
                # idempotente, SIN tocar el CRM de nuevo.
                #
                # `_already_booked_is_retry_snapshot` es lo que evita que
                # esto se vuelva un atajo general: en cuanto ESTE turno
                # reserva o mueve algo por su cuenta se apaga (ver el final
                # del método) — una SEGUNDA tool-call sobre ese mismo valor,
                # dentro del MISMO turno, es un error del modelo, no un
                # reintento, y cae al camino normal (ofertados) de abajo.
                logger.info(
                    "tools: %s ya está agendado (context.booking.next, "
                    "reintento del despacho) — éxito idempotente, sin "
                    "reservar de nuevo",
                    args.get("start_utc"),
                )
                self.booked = True
                return {
                    "ok": True,
                    "label": already.label,
                    "meeting_url": already.meeting_url,
                    "link_pendiente": already.link_pending,
                    "movida": mover,
                    "instrucciones": (
                        "confirma día y hora de la cita y menciona lo que el "
                        "negocio pida para llegar preparado. Si hay "
                        "meeting_url, compártelo."
                    ),
                }
            logger.info(
                "tools: book_session rechazado — %s no está entre los ofrecidos",
                args.get("start_utc"),
            )
            return {
                "ok": False,
                "error": "slot_no_ofrecido",
                "detalle": "solo puedes reservar un horario que ya ofreciste",
                "slots_ofrecidos": _slots_for_llm(offered),
            }
        # Marca el commit ANTES del intento, no después de un 201/200: incluso
        # un intento que "falla" de nuestro lado (timeout, red) puede haber
        # llegado al CRM, y reintentar el TURNO completo desde cero podría
        # generar una segunda reserva o un mensaje de confirmación duplicado.
        if self._commit is not None:
            self._commit.mark()
        try:
            result = await (
                self._ctx.crm.reschedule_booking(
                    self._crm_conv_id, _iso_z(chosen.start_utc)
                )
                if mover
                else self._ctx.crm.create_booking(
                    self._crm_conv_id, _iso_z(chosen.start_utc)
                )
            )
        except AgendaUnavailable:
            return {
                "ok": False,
                "error": "sin_agenda",
                "detalle": "esta instancia no agenda; usa handoff para coordinar directo",
            }
        except SlotTaken as exc:
            # Se ocupó entre oferta y elección, o el CRM no reconoce el
            # instante como ofrecido. Misma salida: alternativas frescas del
            # propio CRM, nunca discutir con el lead.
            fresh = _slots_from_payload(self._conv_id_for_slots, exc.slots)
            await self._offers.replace(fresh)
            return {
                "ok": False,
                "error": exc.code,
                "detalle": (
                    "ese horario se acaba de ocupar; discúlpate breve y ofrece estas alternativas"
                    if exc.code == "slot_taken"
                    else "ese horario no está entre los que ofreciste; ofrece estos"
                ),
                "slots": _slots_for_llm(fresh),
            }
        await self._offers.clear()
        self.booked = True
        if not mover:
            try:
                await self._ctx.crm.put_ficha(
                    self._crm_conv_id, {"calificado": True, "resultado": "agendo"}
                )
            except CrmError as exc:  # best-effort: la cita ya existe
                logger.warning("tools: no pude actualizar ficha tras booking: %s", exc)
        label = result.get("label") or chosen.label
        # `meetingLink` es el nombre del CRM desde el motor de agenda
        # universal; `zoomJoinUrl` era del conector único de antes.
        meeting_url = result.get("meetingLink") or result.get("zoomJoinUrl")
        link_pendiente = bool(result.get("linkPending"))
        # Refresca el snapshot con lo que ESTE turno acaba de confirmar, y
        # apaga la bandera de "reintento del despacho" (ver __init__): a
        # partir de aquí, este valor lo puso ESTE turno, no un intento
        # anterior — una tool-call repetida sobre él debe caer al camino
        # normal (ofertados), no a otro atajo silencioso. Sin refrescar el
        # valor mismo, un reschedule T1→T2 seguido de otro T2→T1 en el MISMO
        # turno seguiría comparando contra el T1 viejo — la regresión real
        # que este bloque corrige.
        self._already_booked = AlreadyBooked(
            start_utc=chosen.start_utc,
            label=label,
            meeting_url=meeting_url,
            link_pending=link_pendiente,
        )
        self._already_booked_is_retry_snapshot = False
        return {
            "ok": True,
            "label": label,
            "meeting_url": meeting_url,
            "link_pendiente": link_pendiente,
            "movida": mover,
            "instrucciones": (
                "confirma día y hora de la cita y menciona lo que el negocio "
                "pida para llegar preparado. Si hay meeting_url, compártelo. Si "
                "link_pendiente es true, la cita EXISTE pero el enlace todavía "
                "no: di que se lo mandas en un momento — nunca inventes uno."
            ),
        }

    async def _route_out(self) -> dict[str, Any]:
        # "dio_diy" es el valor del enum `resultado` en el gateway del CRM
        # (006); el nombre de la herramienta es genérico, el cable no cambia.
        await self._ctx.crm.put_ficha(
            self._crm_conv_id, {"calificado": False, "resultado": "dio_diy"}
        )
        self.routed_out = True
        out: dict[str, Any] = {"ok": True}
        if self._profile.resources:
            out["recursos"] = self._profile.resources
            out["instrucciones"] = "comparte estos recursos al despedirte, puerta abierta"
        return out

    def _send_material(self, args: dict[str, Any]) -> dict[str, Any]:
        """No manda nada todavía: lo anota para después del texto (el orden
        en WhatsApp es tu mensaje y luego el archivo). Solo ids del perfil,
        una vez por conversación."""
        wanted = str(args.get("material_id") or "").strip()
        material = next((m for m in self._profile.materials if m.id == wanted), None)
        if material is None:
            return {
                "ok": False,
                "error": "material_desconocido",
                "materiales": [
                    {"material_id": m.id, "titulo": m.title} for m in self._profile.materials
                ],
            }
        if material.title in self._materials_already_sent or any(
            m.id == material.id for m in self.materials_to_send
        ):
            return {
                "ok": False,
                "error": "ya_enviado",
                "detalle": "ya se lo mandaste en esta conversación; no lo repitas, contesta con texto",
            }
        self.materials_to_send.append(material)
        tipo = "la imagen" if material.kind == "image" else "el PDF"
        return {
            "ok": True,
            "nota": (
                f"{tipo} «{material.title}» sale justo después de tu mensaje. En tu "
                "texto puedes decir que se lo mandas; no pegues enlaces ni copies "
                "todo lo que dice el archivo."
            ),
        }

    def _handoff(self, args: dict[str, Any]) -> dict[str, Any]:
        self.handoff_reason = str(args.get("reason") or "lead_request")
        return {
            "ok": True,
            "nota": (
                "el pase a humano se ejecutará después de tu mensaje de despedida"
            ),
        }
