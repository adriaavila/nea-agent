"""Formato de WhatsApp para el texto que sale al lead.

El modelo escribe Markdown (``**Bs 180**``), pero WhatsApp marca la negrita
con UN asterisco y el chat de prueba del CRM enseña los dos tal cual: el
cliente veía «**Bs 180**». Se traduce aquí, en el único punto por donde sale
todo texto (``CrmClient.send_message``).
"""

from __future__ import annotations

import re

_NEGRITA = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", re.DOTALL)
_NEGRITA_GUION = re.compile(r"__(?=\S)(.+?)(?<=\S)__", re.DOTALL)
_TITULO = re.compile(r"^[ \t]*#{1,6}[ \t]+", re.MULTILINE)


def formato_whatsapp(texto: str) -> str:
    texto = _NEGRITA.sub(r"*\1*", texto)
    texto = _NEGRITA_GUION.sub(r"*\1*", texto)
    texto = _TITULO.sub("", texto)
    # Un «**» suelto que quedó sin pareja no significa nada en WhatsApp.
    return texto.replace("**", "")
