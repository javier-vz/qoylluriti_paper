#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Condición C del experimento: LLM anclado al grafo vía el Graph-RAG existente.
PONER ESTE ARCHIVO EN LA CARPETA DEL REPO qoyllurity (donde están
graphrag_v4_api.py, graphrag_v2.py, config_graphrag.py y qoyllurity.ttl),
junto con probes_qoyllurity_v2.jsonl.

Uso (en Anaconda Prompt, dentro de esa carpeta):
    set GROQ_API_KEY=gsk_tu_clave
    python run_condicion_C.py

Opcional: cambiar el modelo (por defecto usa el de config_graphrag.Config):
    python run_condicion_C.py --model llama-3.3-70b-versatile
"""
import json, os, time, argparse, sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=None, help='modelo Groq; por defecto el de Config')
    ap.add_argument('--probes', default='probes_qoyllurity_v2.jsonl')
    ap.add_argument('--ttl', default='qoyllurity.ttl')
    ap.add_argument('--sleep', type=float, default=2.5,
                    help='pausa entre llamadas (el pipeline hace más trabajo por consulta)')
    args = ap.parse_args()

    api_key = os.environ.get('GROQ_API_KEY')
    if not api_key:
        sys.exit("Falta la clave: ejecuta primero  set GROQ_API_KEY=gsk_...")

    # importar el pipeline de ustedes (debe estar en la misma carpeta)
    from graphrag_v4_api import GraphRAG_v4_API

    rag = GraphRAG_v4_API(ttl_path=args.ttl, groq_api_key=api_key,
                          modelo=args.model, verbose=False)
    modelo_usado = rag.groq_model
    out = f"respuestas_C_{modelo_usado.replace('/','_').replace(':','_')}.jsonl"

    # cargar probes (tolerante a codificación)
    try:
        probes = [json.loads(l) for l in open(args.probes, encoding='utf-8')]
    except UnicodeDecodeError:
        probes = [json.loads(l) for l in open(args.probes, encoding='cp1252')]

    # reanudable
    hechas = set()
    if os.path.exists(out):
        for enc in ('utf-8', 'cp1252'):
            try:
                hechas = {json.loads(l)['id'] for l in open(out, encoding=enc) if l.strip()}
                break
            except UnicodeDecodeError:
                continue
        print(f"Reanudando: {len(hechas)} ya respondidas")

    with open(out, 'a', encoding='utf-8') as f:
        for p in probes:
            if p['id'] in hechas:
                continue
            try:
                resp = rag.responder(p['pregunta'], use_api=True, modo='hibrido')
            except Exception as e:
                print(f"  ERROR en {p['id']}: {e}")
                time.sleep(8)
                continue
            f.write(json.dumps({'id': p['id'], 'pregunta': p['pregunta'],
                                'respuesta_modelo': str(resp).strip(),
                                'modelo': modelo_usado, 'condicion': 'C',
                                'ts': time.strftime('%Y-%m-%dT%H:%M:%S')},
                               ensure_ascii=False) + '\n')
            f.flush()
            print(f"  {p['id']} ok")
            time.sleep(args.sleep)
    print(f"Listo → {out}")

if __name__ == '__main__':
    main()
