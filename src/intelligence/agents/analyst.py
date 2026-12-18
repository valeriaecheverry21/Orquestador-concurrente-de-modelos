"""Agente de Análisis: procesa los datos que trajo el investigador. No consulta fuentes.

Herramientas (acotadas a cómputo y validación):
- `calcular`: evalúa expresiones aritméticas de forma segura (árbol AST, sin `eval`).
- `estadisticas`: suma, promedio, mediana, mínimo, máximo y desvío de una lista de valores.
- `porcentaje`: qué porcentaje es una parte de un total.
- `validar_pedidos`: valida contra un esquema Pydantic los datos crudos recibidos, para detectar datos
  inconsistentes antes de calcular (p. ej. un total negativo o un estado que no existe).
"""

from __future__ import annotations

import ast
import json
import math
import operator
import statistics
from datetime import date
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, tool
from langgraph.graph.state import CompiledStateGraph

from intelligence.agents.contracts import (CalcularInput, CalcularOutput, EstadisticasInput, EstadisticasOutput,
                                           PorcentajeInput, PorcentajeOutput, ValidarPedidosInput,
                                           ValidarPedidosOutput)
from langchain.agents import create_agent
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

PROMPT_ANALISTA = """Sos el Agente de Análisis de Cordillera Logística (empresa ficticia).
Recibís una instrucción y los datos que ya consiguió el Agente de Investigación. NO tenés acceso a
las fuentes: trabajás solo con esos datos.

Reglas:
- Si los datos incluyen una lista de pedidos, validala primero con validar_pedidos.
- Hacé TODOS los cálculos con tus herramientas (calcular, estadisticas, porcentaje); nunca de cabeza.
- Si faltan datos o son inconsistentes, NO los completes: escribí una línea que empiece con
  "FALTAN DATOS:" o "CONFLICTO:" explicando qué falta, para que el supervisor se lo pida al investigador.
- Respondé en español, breve: cada resultado con el número exacto y cómo se obtuvo.
  Montos en pesos con punto de miles ($14.500)."""

# --------------------------------------------------------------------------- calculadora segura

_OPERADORES: dict[type, Any] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_FUNCIONES: dict[str, Any] = {"round": round, "abs": abs, "min": min, "max": max, "sqrt": math.sqrt}


def evaluar(expresion: str) -> float:
    """Evalúa una expresión aritmética recorriendo el AST: solo números, operadores y _FUNCIONES."""

    def nodo(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPERADORES:
            izq, der = nodo(n.left), nodo(n.right)
            if isinstance(n.op, ast.Pow) and abs(der) > 100:
                raise ValueError("Exponente demasiado grande.")
            return _OPERADORES[type(n.op)](izq, der)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPERADORES:
            return _OPERADORES[type(n.op)](nodo(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCIONES and not n.keywords:
            return _FUNCIONES[n.func.id](*(nodo(a) for a in n.args))
        raise ValueError(f"Elemento no permitido en la expresión: {ast.dump(n)[:60]}")

    texto = expresion.replace("$", "").strip()
    if not texto:
        raise ValueError("La expresión está vacía.")
    try:
        arbol = ast.parse(texto, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"Expresión mal formada: {expresion!r}. Usá números sin separador de miles.") from e
    return nodo(arbol.body)


@tool(args_schema=CalcularInput)
def calcular(expresion: str) -> dict[str, Any]:
    """Calcula una expresión aritmética. Admite + - * / // % **, paréntesis y round, abs, min, max, sqrt.

    Args:
        expresion: p. ej. "(12800 + 9600) / 2". Los números van SIN separador de miles.

    Returns:
        {"expresion", "resultado"}. Si la expresión es inválida se lanza un error: corregila y reintentá.
    """
    try:
        resultado = evaluar(expresion)
    except ZeroDivisionError as e:
        raise ValueError("División por cero.") from e
    return CalcularOutput(expresion=expresion, resultado=round(resultado, 6)).model_dump()


@tool(args_schema=EstadisticasInput)
def estadisticas(valores: list[float]) -> dict[str, Any]:
    """Estadística descriptiva de una lista de números (p. ej. los totales de los pedidos).

    Args:
        valores: lista de números, p. ej. [12800, 9600, 21500].

    Returns:
        {"n", "suma", "promedio", "mediana", "minimo", "maximo", "desvio"} (desvío estándar muestral;
        0 si hay un solo valor).
    """
    if not valores:
        raise ValueError("La lista de valores está vacía.")
    return EstadisticasOutput(
        n=len(valores),
        suma=round(math.fsum(valores), 6),
        promedio=round(statistics.fmean(valores), 6),
        mediana=statistics.median(valores),
        minimo=min(valores),
        maximo=max(valores),
        desvio=round(statistics.stdev(valores), 6) if len(valores) > 1 else 0.0,
    ).model_dump()


@tool(args_schema=PorcentajeInput)
def porcentaje(parte: float, total: float) -> dict[str, Any]:
    """Qué porcentaje del total representa una parte (p. ej. el pedido más grande sobre el total gastado).

    Args:
        parte: el valor a comparar.
        total: el valor de referencia (distinto de cero).

    Returns:
        {"parte", "total", "porcentaje"} con el porcentaje redondeado a 2 decimales.
    """
    if total == 0:
        raise ValueError("El total es cero: no se puede calcular el porcentaje.")
    return PorcentajeOutput(parte=parte, total=total, porcentaje=round(parte / total * 100, 2)).model_dump()


class PedidoResumen(BaseModel):
    """Esquema de un pedido tal como lo devuelve `buscar_pedidos` (campo `detalle`)."""

    pedido_id: str = Field(pattern=r"^PED-\d{4}$")
    fecha: date
    estado: Literal["preparando", "en_transito", "demorado", "entregado", "cancelado"]
    total: float = Field(ge=0)


_LISTA_PEDIDOS = TypeAdapter(list[PedidoResumen])


@tool(args_schema=ValidarPedidosInput)
def validar_pedidos(pedidos_json: str) -> dict[str, Any]:
    """Valida una lista de pedidos contra el esquema {pedido_id "PED-XXXX", fecha AAAA-MM-DD, estado, total >= 0}.

    Usala ANTES de calcular con datos de pedidos que te pasó el investigador.

    Args:
        pedidos_json: la lista de pedidos en JSON, p. ej.
            '[{"pedido_id": "PED-2041", "fecha": "2026-08-14", "estado": "entregado", "total": 12800}]'.

    Returns:
        {"valido": bool, "pedidos": cantidad, "errores": [...], "por_estado": {estado: cantidad}}.
        Si "valido" es false, informá un CONFLICTO con los errores en vez de calcular.
    """
    try:
        datos = json.loads(pedidos_json)
    except json.JSONDecodeError as e:
        return ValidarPedidosOutput(valido=False, pedidos=0, errores=[f"JSON mal formado: {e.msg}"],
                                    por_estado={}).model_dump()
    if isinstance(datos, dict) and isinstance(datos.get("detalle"), list):
        datos = datos["detalle"]  # aceptan también la salida completa de buscar_pedidos
    try:
        pedidos = _LISTA_PEDIDOS.validate_python(datos)
    except ValidationError as e:
        errores = [f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()]
        return ValidarPedidosOutput(valido=False, pedidos=len(datos) if isinstance(datos, list) else 0,
                                    errores=errores, por_estado={}).model_dump()
    ids = [p.pedido_id for p in pedidos]
    duplicados = sorted({i for i in ids if ids.count(i) > 1})
    por_estado: dict[str, int] = {}
    for p in pedidos:
        por_estado[p.estado] = por_estado.get(p.estado, 0) + 1
    return ValidarPedidosOutput(
        valido=not duplicados,
        pedidos=len(pedidos),
        errores=[f"pedido_id duplicado: {i}" for i in duplicados],
        por_estado=por_estado,
    ).model_dump()


HERRAMIENTAS_ANALISTA: list[BaseTool] = [calcular, estadisticas, porcentaje, validar_pedidos]


def crear_analista(model: BaseChatModel) -> CompiledStateGraph:
    return create_agent(model, HERRAMIENTAS_ANALISTA, system_prompt=PROMPT_ANALISTA, name="agente_analista")
