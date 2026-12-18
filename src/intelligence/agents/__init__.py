"""Agentes del orquestador (Pre-entrega 6): supervisor, investigador y analista."""

import warnings

# La consigna pide `create_react_agent` de LangGraph; en LangGraph 1.x sigue funcionando pero avisa que
# se movió a `langchain.agents.create_agent` (paquete que este proyecto no instala).
warnings.filterwarnings("ignore", message="create_react_agent has been moved")

from intelligence.agents.analyst import HERRAMIENTAS_ANALISTA, crear_analista
from intelligence.agents.researcher import crear_investigador, herramientas_investigador
from intelligence.agents.supervisor import MAX_ITERACIONES, MAX_PASOS, crear_supervisor

__all__ = [
    "HERRAMIENTAS_ANALISTA", "MAX_ITERACIONES", "MAX_PASOS",
    "crear_analista", "crear_investigador", "crear_supervisor", "herramientas_investigador",
]
