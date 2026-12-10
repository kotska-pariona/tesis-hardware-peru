"""
Pipeline Dropshipping v5c — Tesis HDS-ROI
Kotska Rony Pariona Martinez — UNI 20247327D
GitHub: https://github.com/kotska-pariona/tesis-hardware-peru

Objetivo:
    Identificar oportunidades de dropshipping de hardware tecnológico
    comprando en Amazon USA / AliExpress / Newegg y vendiendo en Perú.

Uso:
    python scripts/pipeline_dropshipping_v5c.py

Salida:
    results/dropshipping_oportunidades_dic2026.json
    results/oportunidades_resumen_v5c.csv

Limitaciones declaradas:
    - Sin matching por SKU entre fuentes de compra y venta PE
    - Márgenes sobre medianas por categoría (no productos equivalentes)
    - Supuestos arancelarios no verificados con SUNAT/Aduanas
    - Flete fijo $15 no representa costos reales de importación
    - Venta PE solo Falabella + Hiraoka (sin tiendas físicas)
"""

import pandas as pd
import numpy as np
import glob
import os
import json
import re

# ── Constantes ────────────────────────────────────────────────
TC     = 3.75   # Tipo de cambio PEN/USD (referencial)
ARAN   = 1.12   # Arancel Ad Valorem 12%
IGV    = 1.18   # IGV 18%
FLET   = 15.0   # Flete fijo estimado USD
ARAN_F = ARAN * IGV  # 1.3216

HWT_MAP = {
    'CPU':'cpu','cpu':'cpu','procesadores':'cpu',
    'GPU':'gpu','gpu':'gpu','tarjetas_graficas':'gpu',
    'RAM':'ram','ram':'ram','memorias_ram':'ram',
    'SSD':'ssd','ssd':'ssd','discos_ssd':'ssd','Storage':'ssd','storage':'ssd',
    'Motherboard':'motherboard','motherboard':'motherboard','placas_madre':'motherboard',
    'PSU':'psu','psu':'psu','fuentes_poder':'psu',
    'Monitor':'monitor','monitor':'monitor','monitores':'monitor',
    'Laptop':'laptop','laptop':'laptop','laptops':'laptop',
    'Case':'case','case':'case','cases':'case','gabinetes':'case',
}
HW_PC = {'cpu','gpu','ram','ssd','motherboard','psu'}

PRICE_LIMITS = {
    'cpu'        : (80,  800),
    'gpu'        : (150, 800),
    'ram'        : (65,  400),
    'ssd'        : (55,  500),
    'motherboard': (60,  500),
    'psu'        : (45,  300),
}

# ── Patrones de filtro generacional ──────────────────────────
P = {
    'gpu_ok' : re.compile(
        r'rtx\s*30[5-9]\d|rtx\s*3[1-9]\d{2}|'
        r'rtx\s*40[0-9]{2}|rtx\s*50[0-9]{2}|'
        r'rx\s*6[5-9]\d{2}|rx\s*7[0-9]{3}|rx\s*9[0-9]{3}|'
        r'arc\s*b[3-9]\d{2}|arc\s*a[5-9]\d{2}', re.I),
    'gpu_bad': re.compile(
        r'\bgtx\s*[0-9]{3}[^0-9]|gtx\s*1[0-6]\d{2}|'
        r'\brx\s*[345]\d{2}[^0-9]|rx\s*5[0-9]{3}[^0-9]|'
        r'arc\s*a[1-4]\d{2}|quadro|tesla|firepro|workstation|mining|'
        r'\bgt\s*\d{3}[^0-9]|\bused\b|refurb|open\s*box', re.I),
    'cpu_ok' : re.compile(
        r'ryzen\s*[579]\s*[3-9]\d{3}|ryzen\s*[579]\s*\d{4}x3d|'
        r'ryzen\s*3\s*[5-9]\d{3}|core\s*ultra|'
        r'i[3579][- ](1[0-9]|[2-9]\d)\d{3}|threadripper\s*[3-9]', re.I),
    'cpu_bad': re.compile(
        r'pentium|celeron|athlon\b|\bfx-[0-9]|phenom|xeon|opteron|'
        r'ryzen\s*3\s*3[0-9]{3}|\b3[24]00g\b|\bused\b|refurb', re.I),
    'ram_ok' : re.compile(r'ddr[45]', re.I),
    'ram_bad': re.compile(
        r'ddr[23][^45]|pc[23]-\d|\becc\b|registered|server|'
        r'\b(1x4|1x8|2x4)gb\b|\b8gb\s*(1x|udimm|dimm|288)|'
        r'2133\s*mhz|2400\s*mhz|2666\s*mhz|pc4.17000|pc4.19200|pc4.21300|'
        r'rimlance|memorymaster|agi\s*ud|v.color.*filler|filler\s*solution|'
        r'hma81gu6|hma82gu6|\bused\b|refurb', re.I),
    'ssd_bad': re.compile(
        r'optane|ap-sdm|pata|ide\s*ssd|'
        r'\b(8|16|32|64|120|128|240|256)gb\s*(ssd|solid|m\.2|nvme|sata)|'
        r'dogfish|piodata|puskill|gudga|gioneda|biostar\s*s160|biostar\s*m760|'
        r'\bused\b|refurb|industrial', re.I),
    'psu_ok' : re.compile(
        r'(?:4[5-9]\d|[5-9]\d{2}|1[0-9]{3})\s*w|80\s*plus|80\+|modular', re.I),
    'psu_bad': re.compile(
        r'laptop\s*power|notebook\s*power|printer|poly\s*savi|speco\b|'
        r'analog\s*tech|dc.?atx|dc\s*input|12v\s*dc|pcb\d{3}|fru\s*\d|vitek|'
        r'bluegears|apevia\s*atx.vn|\b9v\s*\d|\b5v\s*\d+a|adapter|charger|'
        r'\bused\b|refurb|server\s*psu|rack', re.I),
    'mb_ok'  : re.compile(
        r'lga\s*1[78]\d{2}|lga\s*1851|\bam[45]\b|'
        r'z[789]\d{2}|b[5678]\d{2}|x[679]\d{2}|h[67]\d{2}', re.I),
    'mb_bad' : re.compile(
        r'lga\s*1[012]\d{2}|lga\s*2\d{3}|\bam[123]\b|\bfm[12]\b|'
        r'\bused\b|refurb|server\s*board', re.I),
}


def hw_filter(s, ht):
    """Filtra títulos por generación de hardware."""
    t = s.fillna('').str.lower()
    if ht == 'gpu':
        return (t.apply(lambda x: bool(P['gpu_ok'].search(x))) &
               ~t.apply(lambda x: bool(P['gpu_bad'].search(x))))
    elif ht == 'cpu':
        return (t.apply(lambda x: bool(P['cpu_ok'].search(x))) &
               ~t.apply(lambda x: bool(P['cpu_bad'].search(x))))
    elif ht == 'ram':
        return (t.apply(lambda x: bool(P['ram_ok'].search(x))) &
               ~t.apply(lambda x: bool(P['ram_bad'].search(x))))
    elif ht == 'ssd':
        return ~t.apply(lambda x: bool(P['ssd_bad'].search(x)))
    elif ht == 'psu':
        return (t.apply(lambda x: bool(P['psu_ok'].search(x))) &
               ~t.apply(lambda x: bool(P['psu_bad'].search(x))))
    elif ht == 'motherboard':
        return (t.apply(lambda x: bool(P['mb_ok'].search(x))) &
               ~t.apply(lambda x: bool(P['mb_bad'].search(x))))
    return pd.Series(True, index=s.index)


def price_filter(df, limits, mult=1.0):
    """Filtra por rango de precio por categoría."""
    mask = pd.Series(True, index=df.index)
    for ht, (lo, hi) in limits.items():
        mask &= ~((df['hw_type'] == ht) &
                  ((df['price_usd'] < lo * mult) | (df['price_usd'] > hi * mult)))
    return df[mask].copy()


def to_naive(s):
    """Convierte Series datetime con timezone a naive UTC."""
    try:
        if s.dt.tz is not None:
            return s.dt.tz_localize(None)
    except Exception:
        pass
    return s


def load_and_filter(df_raw, title_col):
    """Aplica filtros generacionales por hw_type."""
    parts = []
    for ht in sorted(df_raw['hw_type'].unique()):
        sub = df_raw[df_raw['hw_type'] == ht].copy()
        sub = sub[hw_filter(sub[title_col], ht)]
        parts.append(sub)
    return pd.concat(parts, ignore_index=True) if parts else df_raw.iloc[0:0]


def main():
    print('=' * 65)
    print('PIPELINE DROPSHIPPING v5c — TESIS HDS-ROI')
    print('=' * 65)

    # ── 1. IMPORTACION ────────────────────────────────────────
    print('\n[1/3] Fuentes de compra...')
    raw = pd.concat([pd.read_csv(f, low_memory=False)
        for f in sorted(glob.glob('data/raw/batch_2026*_importacion.csv'))],
        ignore_index=True)
    raw['hw_type'] = raw['category'].map(HWT_MAP).fillna('otro')
    raw['fecha']   = to_naive(pd.to_datetime(raw['price_date'], errors='coerce', utc=True))
    raw['fecha']   = raw['fecha'].fillna(
        to_naive(pd.to_datetime(raw['timestamp'], errors='coerce', utc=True)))
    imp = raw[raw['hw_type'].isin(HW_PC) & raw['price_usd'].notna() &
              (raw['price_usd'] > 0) & raw['fecha'].notna()].copy()
    imp = price_filter(imp, PRICE_LIMITS)
    imp = load_and_filter(imp, 'title')
    imp['ym'] = imp['fecha'].dt.to_period('M').astype(str)
    print(f'  importacion: {len(imp):,}')

    raw = pd.concat([pd.read_csv(f, low_memory=False)
        for f in sorted(glob.glob('data/raw/batch_2026*_newegg.csv'))],
        ignore_index=True)
    raw['hw_type']   = raw['categoria'].map(HWT_MAP).fillna('otro')
    raw['price_usd'] = raw['precio_usd']
    raw['title']     = raw['titulo']   # Fix: newegg oct-dic usa 'titulo'
    raw['source']    = 'newegg_usa'
    raw['fecha']     = to_naive(pd.to_datetime(raw['fecha_scrape'], errors='coerce', utc=True))
    new = raw[raw['hw_type'].isin(HW_PC) & raw['price_usd'].notna() &
              (raw['price_usd'] > 0) & raw['fecha'].notna()].copy()
    new = price_filter(new, PRICE_LIMITS)
    new = load_and_filter(new, 'title')
    new['ym'] = new['fecha'].dt.to_period('M').astype(str)
    print(f'  newegg:      {len(new):,}')

    compra_all = pd.concat([
        imp[['fecha', 'ym', 'hw_type', 'price_usd', 'source', 'title']],
        new[['fecha', 'ym', 'hw_type', 'price_usd', 'source', 'title']],
    ], ignore_index=True)

    # ── 2. VENTA PE ───────────────────────────────────────────
    print('\n[2/3] Venta PE...')
    raw = pd.concat([pd.read_csv(f, low_memory=False)
        for f in sorted(glob.glob('data/raw/batch_2026*_competencia.csv'))],
        ignore_index=True)
    raw = raw[(raw['available'] == True) &
              (~raw['source'].isin(['coolbox', 'coolbox_pe']))].copy()
    raw['hw_type']   = raw['category'].map(HWT_MAP).fillna('otro')
    raw['price_usd'] = raw['price_pen'] / TC
    raw['fecha']     = to_naive(pd.to_datetime(raw['timestamp'], errors='coerce', utc=True))
    comp = raw[raw['hw_type'].isin(HW_PC) & raw['price_usd'].notna() &
               (raw['price_usd'] > 0) & raw['fecha'].notna()].copy()
    comp = price_filter(comp, PRICE_LIMITS, mult=3.5)
    comp['ym'] = comp['fecha'].dt.to_period('M').astype(str)
    venta_all = comp[['fecha', 'ym', 'hw_type', 'price_usd', 'source']].copy()
    print(f'  venta PE: {len(venta_all):,}')

    # ── 3. TABLA + RESULTADOS ─────────────────────────────────
    print('\n[3/3] Resultados dic-2026...')
    resultados = []
    fuentes    = []

    for ht in sorted(HW_PC):
        c = compra_all[(compra_all['hw_type'] == ht) &
                       (compra_all['ym'] == '2026-12')]['price_usd']
        v = venta_all[ (venta_all['hw_type']  == ht) &
                       (venta_all['ym']  == '2026-12')]['price_usd']
        if len(c) < 5 or len(v) < 5:
            continue
        cp25 = c.quantile(.25); cmed = c.median()
        vp25 = v.quantile(.25); vmed = v.median(); vp75 = v.quantile(.75)
        mg_p25 = vmed - (cp25 * ARAN_F + FLET)
        viab   = (c * ARAN_F + FLET < vmed).mean() * 100
        resultados.append(dict(
            hw_type=ht, n_compra=int(len(c)), n_venta=int(len(v)),
            compra_p25=round(cp25, 2), compra_med=round(cmed, 2),
            venta_p25=round(vp25, 2), venta_med=round(vmed, 2), venta_p75=round(vp75, 2),
            margen_en_p25_compra=round(mg_p25, 2), pct_viable=round(viab, 1)))

    for ht in sorted(HW_PC):
        row = {}
        for src, lbl in [('amazon_usa','amazon'),('newegg_usa','newegg'),('aliexpress','ali')]:
            s = compra_all[(compra_all['hw_type'] == ht) &
                           (compra_all['source']  == src)]['price_usd']
            row[lbl] = round(s.median(), 2) if len(s) >= 5 else np.nan
        val = sorted([(v, k) for k, v in row.items() if not np.isnan(v)])
        if not val:
            continue
        mp, mk = val[0]
        ah = round(val[1][0] - mp, 2) if len(val) > 1 else 0.0
        fuentes.append(dict(hw_type=ht, mejor_fuente=mk,
                            precio_med=mp, ahorro_vs_2do=ah))

    # ── Guardar ───────────────────────────────────────────────
    os.makedirs('results', exist_ok=True)
    out = {
        'fecha_analisis'  : '2026-12-09',
        'pipeline_version': 'v5c',
        'supuestos': {
            'tc_pen_usd': TC, 'arancel_pct': 12, 'igv_pct': 18,
            'flete_fijo_usd': FLET, 'venta_pe': 'falabella+hiraoka',
            'advertencia': (
                'Margenes calculados sobre medianas por categoria, sin matching '
                'por SKU. Son estimaciones exploratorias para identificar '
                'categorias con potencial, no retornos garantizados.')
        },
        'oportunidades': resultados,
        'mejor_fuente' : fuentes,
    }
    with open('results/dropshipping_oportunidades_dic2026.json', 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    df_res = pd.DataFrame(resultados).sort_values('margen_en_p25_compra', ascending=False)
    df_res.to_csv('results/oportunidades_resumen_v5c.csv', index=False)

    print('\n✅ results/dropshipping_oportunidades_dic2026.json')
    print('✅ results/oportunidades_resumen_v5c.csv')
    print('=' * 65)


if __name__ == '__main__':
    main()
