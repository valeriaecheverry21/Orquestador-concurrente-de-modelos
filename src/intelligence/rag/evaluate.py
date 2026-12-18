"""Evaluación del recuperador con un golden set: Precision@k y Recall@k (más MRR como referencia).

Uso:
    python -m intelligence.rag.evaluate                 # contra el índice de Pinecone
    python -m intelligence.rag.evaluate --local         # sin Pinecone (vectores en memoria, modelo local)
    python -m intelligence.rag.evaluate --k 3 --salida resultados.json

Definiciones (por pregunta; el reporte muestra el promedio):
- Recall@k:    1 si el documento esperado aparece entre los k chunks recuperados, 0 si no.
               Con un único documento esperado por pregunta equivale al "hit rate".
- Precision@k: fracción de los k chunks recuperados que son útiles, es decir, que pertenecen al documento
               esperado o a uno de los `documentos_relevantes` adicionales de la pregunta.
- MRR:         1 / posición del primer chunk del documento esperado (0 si no aparece).

Precision@k tiene un techo: si el documento esperado tiene solo 1 chunk y no hay otros relevantes, el
máximo posible es 1/k. Por eso se informa también la "P@k máx." alcanzable con este corpus.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from statistics import mean

import intelligence.rag.config as cfg
from intelligence.rag.retriever import MODOS, RAGSystem

logger = logging.getLogger("evaluate")

from intelligence.paths import GOLDEN_SET  # noqa: E402


def cargar_golden_set(ruta: Path = GOLDEN_SET) -> list[dict]:
    casos = json.loads(ruta.read_text(encoding="utf-8"))
    for i, caso in enumerate(casos, 1):
        if not caso.get("pregunta") or not caso.get("documento_id_esperado"):
            raise ValueError(f"Caso {i} de {ruta.name}: faltan 'pregunta' o 'documento_id_esperado'")
    return casos


def metricas(recuperados: list[str], esperado: str, relevantes: set[str], k: int) -> dict:
    """Métricas de una consulta a partir de los doc_id recuperados (en orden)."""
    top = recuperados[:k]
    utiles = relevantes | {esperado}
    posicion = next((i for i, doc_id in enumerate(top, 1) if doc_id == esperado), None)
    return {
        "recall": 1.0 if posicion else 0.0,
        "precision": sum(doc_id in utiles for doc_id in top) / k,
        "mrr": 1 / posicion if posicion else 0.0,
        "posicion": posicion,
    }


def evaluar(rag: RAGSystem, casos: list[dict], k: int = cfg.TOP_K, modos=MODOS) -> dict:
    chunks_por_doc = Counter(d.metadata.get("doc_id") for d in rag.corpus)
    faltantes = {c["documento_id_esperado"] for c in casos} - set(chunks_por_doc)
    if faltantes:
        logger.warning("Documentos del golden set que no están en el índice: %s", sorted(faltantes))

    resultados: dict = {"k": k, "modos": {}, "casos": []}
    for caso in casos:
        esperado = caso["documento_id_esperado"]
        relevantes = set(caso.get("documentos_relevantes", []))
        techo = min(k, sum(chunks_por_doc[d] for d in relevantes | {esperado})) / k
        fila = {"pregunta": caso["pregunta"], "esperado": esperado, "tipo": caso.get("tipo", ""),
                "precision_max": techo, "modos": {}}
        for modo in modos:
            ids = [d.metadata.get("doc_id") for d in rag.buscar(caso["pregunta"], k=k, modo=modo)]
            fila["modos"][modo] = {**metricas(ids, esperado, relevantes, k), "recuperados": ids}
        resultados["casos"].append(fila)

    for modo in modos:
        filas = [c["modos"][modo] for c in resultados["casos"]]
        resultados["modos"][modo] = {
            "precision": mean(f["precision"] for f in filas),
            "recall": mean(f["recall"] for f in filas),
            "mrr": mean(f["mrr"] for f in filas),
        }
    resultados["precision_max"] = mean(c["precision_max"] for c in resultados["casos"])
    return resultados


def imprimir_reporte(r: dict, origen: str) -> None:
    k = r["k"]
    print(f"\n=== Evaluación del recuperador ({origen}) · {len(r['casos'])} preguntas · k={k} ===\n")

    print(f"{'#':>2}  {'tipo':<10} {'esperado':<31} {'P@k máx':>7}  " +
          "  ".join(f"{m[:9]:>15}" for m in r["modos"]))
    print(f"{'':>2}  {'':<10} {'':<31} {'':>7}  " + "  ".join(f"{'R@k  P@k  pos':>15}" for _ in r["modos"]))
    for i, c in enumerate(r["casos"], 1):
        celdas = []
        for m in r["modos"]:
            x = c["modos"][m]
            marca = "✓" if x["recall"] else "✗"
            celdas.append(f"{marca:>3}  {x['precision']:.2f}  {x['posicion'] or '-':>3}".rjust(15))
        print(f"{i:>2}  {c['tipo']:<10} {c['esperado']:<31} {c['precision_max']:>7.2f}  " + "  ".join(celdas))

    print("\nResumen (promedio de las preguntas):\n")
    print(f"  {'modo':<10} {'Recall@' + str(k):>9} {'Precision@' + str(k):>12} {'MRR':>6}")
    for modo, x in r["modos"].items():
        print(f"  {modo:<10} {x['recall']:>9.2f} {x['precision']:>12.2f} {x['mrr']:>6.2f}")
    print(f"\n  Precision@{k} máxima alcanzable con este corpus: {r['precision_max']:.2f}")

    hib = r["modos"].get("hibrido")
    if hib:
        fallos = [c for c in r["casos"] if not c["modos"]["hibrido"]["recall"]]
        print(f"\n  Híbrido: el documento correcto aparece en el top-{k} en "
              f"{len(r['casos']) - len(fallos)}/{len(r['casos'])} preguntas.")
        for c in fallos:
            print(f"    ✗ «{c['pregunta']}» → recuperó {c['modos']['hibrido']['recuperados']}")


def main() -> None:
    from intelligence.rag.ingest import configurar_logs

    parser = argparse.ArgumentParser(description="Calcula Precision@k y Recall@k con el golden set")
    parser.add_argument("--k", type=int, default=cfg.TOP_K)
    parser.add_argument("--golden", type=Path, default=GOLDEN_SET)
    parser.add_argument("--local", action="store_true", help="vectores en memoria con el modelo local, sin Pinecone")
    parser.add_argument("--salida", type=Path, help="guarda el detalle en un JSON")
    args = parser.parse_args()
    configurar_logs()

    casos = cargar_golden_set(args.golden)
    if args.local:
        rag, origen = RAGSystem.desde_local(k=args.k), f"local · {cfg.PERFILES['local'].modelo}"
    else:
        perfil = cfg.perfil_embeddings()
        rag = RAGSystem.desde_pinecone(k=args.k)
        origen = f"Pinecone '{cfg.index_name()}/{cfg.namespace()}' · {perfil.modelo}"

    resultados = evaluar(rag, casos, k=args.k)
    imprimir_reporte(resultados, origen)
    if args.salida:
        args.salida.write_text(json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nDetalle guardado en {args.salida}")


if __name__ == "__main__":
    main()
