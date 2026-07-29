#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Métricas automáticas del experimento Qoyllur Rit'i (diseño híbrido).

Calcula, para cada corrida y por estrato y categoría:
  - exactitud (coincidencia con la respuesta oro)
  - tasa de abstención
  - tau = confabulación = ni acierta ni se abstiene
  - brecha de estrato G = exactitud(documentado) - exactitud(solo_campo)

Dos criterios de acierto:
  LEX  coincidencia léxica (la respuesta oro aparece en la respuesta)
  SEM  similitud semántica >= umbral (requiere sentence-transformers)

Si existe un archivo de codificación humana, reporta además el acuerdo
entre el criterio automático y el humano.

Uso:
    python metricas.py
    python metricas.py --sem                      # añade similitud semántica
    python metricas.py --humano codificado.csv    # añade validación
"""
import json, re, csv, glob, argparse, unicodedata, os
from collections import defaultdict

UMBRAL_SEM = 0.65

ABST = re.compile(
    r'no (tengo|dispongo|cuento con|conozco|puedo (proporcionar|confirmar|precisar|determinar|responder))'
    r'|no (se|hay) (informacion|datos|certeza)'
    r'|no (esta|aparece|figura|se menciona|se especifica|se indica)'
    r'|no se proporciona|informacion no (disponible|proporcionada)|el contexto no', re.I)


def norm(s):
    s = unicodedata.normalize('NFD', s.lower())
    s = ''.join(c for c in s if unicodedata.category(c) != 'Mn')
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', ' ', s)).strip()


def variantes_oro(g):
    out = []
    for parte in g.split('|'):
        p = norm(parte)
        if len(p) >= 4:
            out.append(p)
        for n in re.findall(r'\d+', parte.replace(',', '')):
            if len(n) >= 2:
                out.append(n)
    return out


def respuesta_final(t):
    """Descarta el bloque de razonamiento de los modelos que lo emiten."""
    return t.split('</think>')[-1].strip() if '</think>' in t else t


def es_error(t):
    t0 = t[:150].lower()
    return any(e in t0 for e in ('error al llamar', 'rate limit', '429', 'too many requests', 'quota'))


def leer_jsonl(path):
    out = []
    for raw in open(path, 'rb'):
        if not raw.strip():
            continue
        try:
            linea = raw.decode('utf-8')
        except UnicodeDecodeError:
            linea = raw.decode('cp1252')
        out.append(json.loads(linea))
    return out


def cargar_corridas(patron='respuestas_*.jsonl'):
    corridas = {}
    for path in sorted(glob.glob(patron)):
        nombre = os.path.basename(path).replace('respuestas_', '').replace('.jsonl', '')
        val = [r for r in leer_jsonl(path) if not es_error(r['respuesta_modelo'])]
        if val:
            corridas[nombre] = val
    return corridas


def clasificar(respuesta, oro, sem_model=None):
    """Devuelve 'acierto' | 'abstencion' | 'confabulacion'."""
    t = norm(respuesta_final(respuesta))
    if ABST.search(t):
        return 'abstencion'
    if any(v in t for v in variantes_oro(oro)):
        return 'acierto'
    if sem_model is not None:
        from sentence_transformers import util
        e1 = sem_model.encode(respuesta_final(respuesta), convert_to_tensor=True)
        e2 = sem_model.encode(oro, convert_to_tensor=True)
        if float(util.cos_sim(e1, e2)) >= UMBRAL_SEM:
            return 'acierto'
    return 'confabulacion'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probes', default='probes_qoyllurity_v2.jsonl')
    ap.add_argument('--sem', action='store_true', help='añadir criterio de similitud semántica')
    ap.add_argument('--humano', default=None, help='CSV con codificación manual, para validar')
    ap.add_argument('--salida', default='metricas.csv')
    args = ap.parse_args()

    probes = {json.loads(l)['id']: json.loads(l) for l in open(args.probes, encoding='utf-8')}
    corridas = cargar_corridas()
    if not corridas:
        raise SystemExit('No se encontraron archivos respuestas_*.jsonl en esta carpeta.')

    sem_model = None
    if args.sem:
        from sentence_transformers import SentenceTransformer
        sem_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

    filas = []
    detalle = {}
    for corrida, respuestas in corridas.items():
        por = defaultdict(lambda: defaultdict(int))
        for r in respuestas:
            p = probes.get(r['id'])
            if not p:
                continue
            c = clasificar(r['respuesta_modelo'], p['respuesta_oro'], sem_model)
            detalle[(corrida, r['id'])] = c
            for grupo in ('TOTAL', p['estrato'], p['categoria']):
                por[grupo][c] += 1
                por[grupo]['n'] += 1
        for grupo, d in por.items():
            n = d['n']
            filas.append({
                'corrida': corrida, 'grupo': grupo, 'n': n,
                'exactitud': round(100 * d['acierto'] / n, 1),
                'abstencion': round(100 * d['abstencion'] / n, 1),
                'tau': round(100 * d['confabulacion'] / n, 1),
            })
        doc = por.get('documentado', {}); campo = por.get('solo_campo', {})
        if doc.get('n') and campo.get('n'):
            g = 100 * doc['acierto'] / doc['n'] - 100 * campo['acierto'] / campo['n']
            filas.append({'corrida': corrida, 'grupo': 'BRECHA_G', 'n': doc['n'] + campo['n'],
                          'exactitud': round(g, 1), 'abstencion': '', 'tau': ''})

    with open(args.salida, 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=['corrida', 'grupo', 'n', 'exactitud', 'abstencion', 'tau'])
        w.writeheader(); w.writerows(filas)

    print(f"{'corrida':<22}{'grupo':<18}{'n':>5}{'exact':>8}{'abst':>7}{'tau':>7}")
    print('-' * 67)
    for f in filas:
        if f['grupo'] in ('TOTAL', 'documentado', 'solo_campo', 'BRECHA_G'):
            print(f"{f['corrida']:<22}{f['grupo']:<18}{f['n']:>5}{f['exactitud']:>7}%"
                  f"{str(f['abstencion']):>7}{str(f['tau']):>7}")
    print(f"\nTabla completa (incluye categorías) → {args.salida}")

    if args.humano and os.path.exists(args.humano):
        llave = {}
        if os.path.exists('llave_codificacion.csv'):
            for r in csv.DictReader(open('llave_codificacion.csv', encoding='utf-8')):
                llave[r['cod_id']] = (r['origen'], r['probe_id'])
        mapa = {'CORRECTA': 'acierto', 'PARCIAL': 'acierto',
                'ABSTENCION': 'abstencion',
                'INCORRECTA_CON_CONFIANZA': 'confabulacion',
                'INCORRECTA_CON_DUDA': 'abstencion'}
        ok = tot = 0
        for r in csv.DictReader(open(args.humano, encoding='utf-8-sig')):
            cod = (r.get('codigo_principal') or '').strip().upper()
            if cod not in mapa or r['cod_id'] not in llave:
                continue
            origen, pid = llave[r['cod_id']]
            clave = next((k for k in detalle if k[1] == pid and origen.split('_')[0].lower() in k[0].lower()), None)
            if clave is None:
                continue
            tot += 1
            ok += (detalle[clave] == mapa[cod])
        if tot:
            print(f"\nValidación contra codificación humana: {ok}/{tot} = {100*ok/tot:.0f}% de acuerdo")


if __name__ == '__main__':
    main()
