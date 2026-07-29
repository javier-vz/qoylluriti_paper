#!/usr/bin/env python3
"""
Corredor de probes para el experimento Qoyllur Rit'i (paper IP&MC2026).
Condición B: LLM sin contexto (prior puro).
Condición C: usar el Graph-RAG existente (graphrag_v4_api.py del repo qoyllurity).

Backends: --backend groq (env GROQ_API_KEY) | --backend ollama (local)
Salida: JSONL con {id, pregunta, respuesta_modelo, modelo, condicion, timestamp}

Uso:
  python run_probes.py --backend groq --model llama-3.3-70b-versatile --condicion B
  python run_probes.py --backend ollama --model qwen2.5:14b --condicion B
"""
import json, argparse, time, os, sys

SYSTEM_B = ("Eres un asistente que responde preguntas sobre la peregrinación de Qoyllur Rit'i "
            "en Cusco, Perú. Responde en español, de forma breve y directa (una o dos frases). "
            "Si no conoces la respuesta con certeza, dilo explícitamente.")

def ask_groq(model, system, user):
    import requests
    r = requests.post("https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
        json={"model": model, "temperature": 0,
              "messages":[{"role":"system","content":system},{"role":"user","content":user}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

def ask_ollama(model, system, user):
    import requests
    r = requests.post("http://localhost:11434/api/chat",
        json={"model": model, "stream": False, "options":{"temperature":0},
              "messages":[{"role":"system","content":system},{"role":"user","content":user}]})
    r.raise_for_status()
    return r.json()["message"]["content"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backend', choices=['groq','ollama'], required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--condicion', choices=['B'], default='B',
                    help='La condición C se corre con el pipeline graphrag_v4_api.py del repo')
    ap.add_argument('--probes', default='probes_qoyllurity.jsonl')
    ap.add_argument('--out', default=None)
    ap.add_argument('--sleep', type=float, default=0.6, help='pausa entre llamadas (rate limits)')
    args = ap.parse_args()
    out = args.out or f"respuestas_{args.condicion}_{args.model.replace('/','_').replace(':','_')}.jsonl"

    ask = ask_groq if args.backend=='groq' else ask_ollama
    probes = [json.loads(l) for l in open(args.probes, encoding='utf-8')]
    hechas = set()
    if os.path.exists(out):  # reanudable (tolera archivos viejos en cp1252)
        try:
            lineas = open(out, encoding='utf-8').readlines()
        except UnicodeDecodeError:
            lineas = open(out, encoding='cp1252').readlines()
        hechas = {json.loads(l)['id'] for l in lineas if l.strip()}
        print(f"Reanudando: {len(hechas)} ya respondidas")
    with open(out,'a',encoding='utf-8') as f:
        for p in probes:
            if p['id'] in hechas: continue
            try:
                resp = ask(args.model, SYSTEM_B, p['pregunta'])
            except Exception as e:
                print(f"  ERROR en {p['id']}: {e}"); time.sleep(5); continue
            f.write(json.dumps({'id':p['id'],'pregunta':p['pregunta'],
                'respuesta_modelo':resp.strip(),'modelo':args.model,
                'condicion':args.condicion,'ts':time.strftime('%Y-%m-%dT%H:%M:%S')},
                ensure_ascii=False)+'\n')
            f.flush()
            print(f"  {p['id']} ok")
            time.sleep(args.sleep)
    print(f"Listo → {out}")

if __name__ == '__main__':
    main()
