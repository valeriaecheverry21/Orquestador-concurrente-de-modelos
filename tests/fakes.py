"""Dobles de prueba compartidos: un chat model guionado que no hace llamadas de red."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ModeloGuionado(BaseChatModel):
    """Chat model falso: devuelve las respuestas en orden y guarda los mensajes que recibió."""

    respuestas: list[AIMessage]
    recibidos: list[list[BaseMessage]] = []
    herramientas_enlazadas: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "guionado"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ModeloGuionado":
        self.herramientas_enlazadas = [t.name for t in tools]
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None,
                  run_manager: CallbackManagerForLLMRun | None = None, **kwargs: Any) -> ChatResult:
        self.recibidos.append(list(messages))
        n = len(self.recibidos)
        guion = self.respuestas[min(n, len(self.respuestas)) - 1]
        # copia con id nuevo: si se repite una respuesta, add_messages la reemplazaría en vez de agregarla
        llamadas = [{**c, "id": f"{c['id']}-{n}"} if guion is self.respuestas[-1] and n > len(self.respuestas) else c
                    for c in guion.tool_calls]
        respuesta = AIMessage(content=guion.content, tool_calls=llamadas)
        return ChatResult(generations=[ChatGeneration(message=respuesta)])

    async def _agenerate(self, messages: list[BaseMessage], stop: Any = None,
                         run_manager: AsyncCallbackManagerForLLMRun | None = None, **kwargs: Any) -> ChatResult:
        return self._generate(messages, stop)


def llamada(nombre: str, args: dict[str, Any], id_: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": nombre, "args": args, "id": id_, "type": "tool_call"}])


def modelo(*respuestas: AIMessage) -> ModeloGuionado:
    return ModeloGuionado(respuestas=list(respuestas), recibidos=[])

