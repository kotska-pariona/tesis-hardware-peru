"""
05a_extract_brand_series_model.py
Extrae brand / series / model del campo `title` para permitir
predicción de precios de COMPRA y VENTA por serie+marca+modelo.

Estrategia:
  1. Diccionario curado de marcas conocidas (hardware).
  2. Regex por categoría para extraer series (RTX 4060, i5-12400, etc.).
  3. Fallback: TF-IDF + clustering para series desconocidas.
  4. Genera columna `sku_key` = brand|series|model normalizado.

Output:
  data/features_temporal/train_sku.parquet
  data/features_temporal/val_sku.parquet
  data/features_temporal/test_sku.parquet
  results/sku_extraction_report.json
"""

import pandas as pd
import numpy as np
import re
import json
from pathlib import Path
from datetime import datetime

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
FEATURES_DIR = Path("data/features_temporal")
OUT_DIR      = Path("data/features_temporal")
RESULTS_DIR  = Path("results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# DICCIONARIOS CURADOS
# ─────────────────────────────────────────────

BRANDS = {
    # GPU
    "nvidia": "NVIDIA", "geforce": "NVIDIA",
    "amd": "AMD", "radeon": "AMD",
    "msi": "MSI", "asus": "ASUS", "gigabyte": "GIGABYTE",
    "evga": "EVGA", "zotac": "ZOTAC", "sapphire": "SAPPHIRE",
    "powercolor": "POWERCOLOR", "xfx": "XFX", "palit": "PALIT",
    # CPU
    "intel": "Intel", "core": "Intel",
    "ryzen": "AMD", "threadripper": "AMD", "epyc": "AMD",
    "celeron": "Intel", "pentium": "Intel", "xeon": "Intel",
    # RAM
    "kingston": "Kingston", "corsair": "Corsair",
    "crucial": "Crucial", "gskill": "G.Skill", "g.skill": "G.Skill",
    "teamgroup": "TeamGroup", "patriot": "Patriot",
    "hyperx": "Kingston",  # HyperX fue adquirido por Kingston
    "samsung": "Samsung", "sk hynix": "SK Hynix", "hynix": "SK Hynix",
    # SSD/HDD
    "western digital": "WD", "wd": "WD", "seagate": "Seagate",
    "toshiba": "Toshiba", "sandisk": "SanDisk",
    "samsung": "Samsung", "crucial": "Crucial",
    "pny": "PNY", "transcend": "Transcend",
    # Laptop/Monitor
    "lenovo": "Lenovo", "hp": "HP", "dell": "Dell",
    "acer": "Acer", "apple": "Apple", "microsoft": "Microsoft",
    "lg": "LG", "benq": "BenQ", "viewsonic": "ViewSonic",
    "philips": "Philips", "aoc": "AOC",
    # Motherboard/PSU
    "asrock": "ASRock", "biostar": "Biostar",
    "seasonic": "Seasonic", "evga": "EVGA", "be quiet": "be quiet!",
    "cooler master": "Cooler Master", "nzxt": "NZXT",
    "thermaltake": "Thermaltake", "antec": "Antec",
}

# Patrones de series por categoría
SERIES_PATTERNS = {
    "gpu": [
        # NVIDIA
        r'\b(rtx\s*(?:4090|4080|4070\s*(?:ti\s*super|ti|super)?|4060\s*(?:ti)?|3090\s*(?:ti)?|3080\s*(?:ti)?|3070\s*(?:ti)?|3060\s*(?:ti)?|2080\s*(?:ti|super)?|2070\s*(?:super)?|2060\s*(?:super)?|1660\s*(?:ti|super)?|1650\s*(?:super)?))\b',
        r'\b(gtx\s*(?:1080\s*(?:ti)?|1070\s*(?:ti)?|1060|1050\s*(?:ti)?))\b',
        # AMD
        r'\b(rx\s*(?:7900\s*(?:xtx|xt)?|7800\s*xt|7700\s*xt|7600|6900\s*xt|6800\s*(?:xt)?|6700\s*xt|6600\s*(?:xt)?|6500\s*xt|5700\s*(?:xt)?|580|570|560))\b',
        r'\b(arc\s*(?:a770|a750|a580|a380|a310))\b',
    ],
    "cpu": [
        # Intel Core
        r'\b(core\s*(?:ultra\s*)?i[3579]-\d{4,5}[a-z]{0,3}(?:\s*(?:k|f|kf|t|h|hk|hx|u|g[47]|p))?)\b',
        r'\b(core\s*(?:ultra\s*)?(?:3|5|7|9)\s*\d{3,4}[a-z]{0,3})\b',
        r'\b(xeon\s*(?:w|e|gold|silver|platinum)[-\s]\d{4,5}[a-z]?)\b',
        # AMD
        r'\b(ryzen\s*(?:threadripper\s*(?:pro\s*)?)?\d\s*\d{4}[a-z]{0,2}(?:\s*(?:x|xt|g|ge|e|x3d))?)\b',
        r'\b(epyc\s*\d{4}[a-z]{0,2})\b',
    ],
    "ram": [
        r'\b(ddr[45][-\s]?\d{4,5})\b',
        r'\b(lpddr[45][-\s]?\d{4,5})\b',
        r'\b(\d+\s*gb\s*ddr[45])\b',
        r'\b(ddr[45]\s*\d+\s*gb)\b',
    ],
    "ssd": [
        r'\b(nvme\s*(?:gen\s*[345])?)\b',
        r'\b(m\.2\s*\d{4})\b',
        r'\b(sata\s*(?:iii|3|6gb))\b',
        r'\b(\d+\s*(?:gb|tb)\s*(?:ssd|nvme|m\.2))\b',
    ],
    "monitor": [
        r'\b(\d{2,3}(?:\.\d)?\s*(?:"|pulgadas?|inch))\b',
        r'\b(\d{3,4}p(?:\s*\d+hz)?)\b',
        r'\b(\d{2,3}hz)\b',
        r'\b(ips|va|tn|oled|qled|nano\s*ips)\b',
        r'\b(4k|2k|1080p|1440p|uhd|fhd|qhd|wqhd)\b',
    ],
    "laptop": [
        r'\b((?:thinkpad|ideapad|legion|yoga)\s*[a-z]?\d{1,3}[a-z]?(?:\s*gen\s*\d)?)\b',
        r'\b((?:pavilion|envy|spectre|omen|elitebook|probook)\s*[a-z]?\d{1,4}[a-z]?)\b',
        r'\b((?:inspiron|xps|latitude|precision|alienware)\s*\d{1,4}[a-z]?)\b',
        r'\b((?:aspire|nitro|swift|predator|spin)\s*[a-z]?\d{1,4}[a-z]?)\b',
        r'\b(macbook\s*(?:pro|air|mini)(?:\s*m[1-4])?)\b',
    ],
}

# Capacidades/specs que forman parte del "modelo"
CAPACITY_PATTERNS = [
    r'\b(\d+\s*(?:gb|tb|mb))\b',
    r'\b(\d+\s*(?:w|watts?))\b',
    r'\b(\d+\s*(?:mhz|ghz))\b',
    r'\b(\d+\s*(?:cores?|núcleos?))\b',
]

# ─────────────────────────────────────────────
# FUNCIONES DE EXTRACCIÓN
# ─────────────────────────────────────────────

def normalize_text(text: str) -> str:
    """Normaliza texto para matching."""
    if pd.isna(text):
        return ""
    text = str(text).lower().strip()
    text = re.sub(r'[^\w\s\.\-\/]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text


def extract_brand(title_norm: str) -> str:
    """Extrae la marca del título normalizado."""
    # Buscar marcas en orden de longitud (más específicas primero)
    sorted_brands = sorted(BRANDS.keys(), key=len, reverse=True)
    for brand_key in sorted_brands:
        if re.search(r'\b' + re.escape(brand_key) + r'\b', title_norm):
            return BRANDS[brand_key]
    return "Unknown"


def detect_category(title_norm: str, category_col: str = "") -> str:
    """Detecta categoría de hardware."""
    cat = str(category_col).lower() if category_col else ""
    
    gpu_kw  = ["rtx", "gtx", "rx ", "radeon", "geforce", "gpu", "tarjeta de video", "graphics"]
    cpu_kw  = ["core i", "ryzen", "xeon", "celeron", "pentium", "procesador", "cpu", "i3-", "i5-", "i7-", "i9-"]
    ram_kw  = ["ddr4", "ddr5", "lpddr", "ram", "memoria ram", "dimm", "sodimm"]
    ssd_kw  = ["ssd", "nvme", "m.2", "nand", "solid state"]
    hdd_kw  = ["hdd", "disco duro", "hard drive", "seagate", "western digital"]
    mon_kw  = ["monitor", "pantalla", "display", "hz", "ips", "4k", "1080p", "1440p"]
    lap_kw  = ["laptop", "notebook", "thinkpad", "ideapad", "macbook", "pavilion", "inspiron"]
    mb_kw   = ["motherboard", "placa madre", "mainboard", "socket", "lga", "am4", "am5"]
    psu_kw  = ["fuente", "psu", "power supply", "watts", "80 plus", "modular"]
    cool_kw = ["cooler", "disipador", "fan", "ventilador", "aio", "liquid cooling"]
    
    combined = title_norm + " " + cat
    
    for kw in gpu_kw:
        if kw in combined: return "gpu"
    for kw in cpu_kw:
        if kw in combined: return "cpu"
    for kw in ram_kw:
        if kw in combined: return "ram"
    for kw in ssd_kw:
        if kw in combined: return "ssd"
    for kw in hdd_kw:
        if kw in combined: return "hdd"
    for kw in lap_kw:
        if kw in combined: return "laptop"
    for kw in mon_kw:
        if kw in combined: return "monitor"
    for kw in mb_kw:
        if kw in combined: return "motherboard"
    for kw in psu_kw:
        if kw in combined: return "psu"
    for kw in cool_kw:
        if kw in combined: return "cooler"
    return "other"


def extract_series(title_norm: str, hw_category: str) -> str:
    """Extrae la serie del producto (ej: RTX 4060, i5-12400)."""
    patterns = SERIES_PATTERNS.get(hw_category, [])
    
    for pattern in patterns:
        match = re.search(pattern, title_norm, re.IGNORECASE)
        if match:
            series = match.group(1).strip()
            # Normalizar espacios y guiones
            series = re.sub(r'\s+', ' ', series)
            series = series.upper()
            return series
    
    # Fallback: buscar patrones numéricos genéricos
    # Ej: "4060", "12400", "3200MHz"
    fallback = re.search(r'\b([a-z]*\d{3,5}[a-z]*(?:[-\s]\d{1,3}[a-z]*)?)\b', title_norm)
    if fallback:
        return fallback.group(1).upper()
    
    return "UNKNOWN_SERIES"


def extract_model_suffix(title_norm: str, brand: str, series: str) -> str:
    """
    Extrae el sufijo de modelo que diferencia variantes de la misma serie.
    Ej: "Gaming X", "Ventus 2X", "Eagle OC", "Founders Edition"
    """
    # Sufijos de modelo conocidos (GPU)
    gpu_suffixes = [
        "founders edition", "fe",
        "gaming x trio", "gaming x", "gaming z trio", "gaming",
        "suprim x", "suprim liquid x", "suprim",
        "ventus 3x oc", "ventus 3x", "ventus 2x oc", "ventus 2x", "ventus",
        "eagle oc", "eagle",
        "aorus master", "aorus xtreme", "aorus elite", "aorus",
        "rog strix oc", "rog strix", "rog",
        "tuf gaming oc", "tuf gaming", "tuf",
        "twin edge oc", "twin edge",
        "amp extreme airo", "amp extreme", "amp airo", "amp",
        "nitro+ se", "nitro+", "nitro",
        "pulse oc", "pulse",
        "reference", "oc edition", "oc",
        "black edition", "white edition",
        "xc3 ultra", "xc3", "xc ultra", "xc",
        "ftw3 ultra", "ftw3",
        "kingpin",
    ]
    
    # Sufijos de laptop
    laptop_suffixes = [
        "gen 9", "gen 8", "gen 7", "gen 6", "gen 5",
        "pro", "ultra", "plus", "max", "mini",
        "slim", "thin",
    ]
    
    all_suffixes = gpu_suffixes + laptop_suffixes
    
    title_clean = title_norm
    # Remover brand y series del título para buscar sufijo
    if brand.lower() != "unknown":
        title_clean = title_clean.replace(brand.lower(), "")
    if series.lower() != "unknown_series":
        title_clean = title_clean.replace(series.lower(), "")
    
    for suffix in all_suffixes:
        if re.search(r'\b' + re.escape(suffix) + r'\b', title_clean):
            return suffix.upper().replace(" ", "_")
    
    # Extraer capacidad como diferenciador
    cap_match = re.search(r'\b(\d+\s*(?:gb|tb))\b', title_clean)
    if cap_match:
        return cap_match.group(1).upper().replace(" ", "")
    
    return "STD"  # Standard / sin sufijo especial


def build_sku_key(brand: str, series: str, model_suffix: str) -> str:
    """Construye la clave SKU normalizada."""
    brand_clean  = re.sub(r'[^\w]', '_', brand.upper())
    series_clean = re.sub(r'[^\w]', '_', series.upper())
    model_clean  = re.sub(r'[^\w]', '_', model_suffix.upper())
    return f"{brand_clean}|{series_clean}|{model_clean}"


def process_dataframe(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Procesa un DataFrame completo extrayendo brand/series/model."""
    print(f"\n  Procesando {split_name}: {len(df):,} filas...")
    
    # Normalizar título
    titles = df['title'].fillna("").astype(str)
    titles_norm = titles.str.lower().str.strip()
    titles_norm = titles_norm.str.replace(r'[^\w\s\.\-\/]', ' ', regex=True)
    titles_norm = titles_norm.str.replace(r'\s+', ' ', regex=True)
    
    # Columna de categoría existente
    cat_col = ""
    for c in ['hw_type', 'category', 'hw_category']:
        if c in df.columns:
            cat_col = c
            break
    
    print(f"    Extrayendo brands...")
    df = df.copy()
    df['brand_parsed'] = titles_norm.apply(extract_brand)
    
    print(f"    Detectando hw_category...")
    if cat_col:
        df['hw_category_parsed'] = [
            detect_category(t, c) 
            for t, c in zip(titles_norm, df[cat_col].fillna(""))
        ]
    else:
        df['hw_category_parsed'] = titles_norm.apply(
            lambda t: detect_category(t, "")
        )
    
    print(f"    Extrayendo series...")
    df['series_parsed'] = [
        extract_series(t, c) 
        for t, c in zip(titles_norm, df['hw_category_parsed'])
    ]
    
    print(f"    Extrayendo model suffix...")
    df['model_suffix'] = [
        extract_model_suffix(t, b, s)
        for t, b, s in zip(titles_norm, df['brand_parsed'], df['series_parsed'])
    ]
    
    print(f"    Construyendo sku_key...")
    df['sku_key'] = [
        build_sku_key(b, s, m)
        for b, s, m in zip(df['brand_parsed'], df['series_parsed'], df['model_suffix'])
    ]
    
    # Estadísticas
    n_unique_sku  = df['sku_key'].nunique()
    n_known_brand = (df['brand_parsed'] != 'Unknown').sum()
    n_known_series = (df['series_parsed'] != 'UNKNOWN_SERIES').sum()
    
    print(f"    SKUs únicos:       {n_unique_sku:,}")
    print(f"    Brands conocidos:  {n_known_brand:,} ({100*n_known_brand/len(df):.1f}%)")
    print(f"    Series conocidas:  {n_known_series:,} ({100*n_known_series/len(df):.1f}%)")
    
    return df


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("EXTRACCIÓN BRAND/SERIES/MODEL — HDS-ROI")
    print("=" * 60)
    
    report = {
        "timestamp": datetime.now().isoformat(),
        "splits": {}
    }
    
    for split in ["train", "val", "test"]:
        in_path  = FEATURES_DIR / f"{split}_temporal.parquet"
        out_path = OUT_DIR / f"{split}_sku.parquet"
        
        print(f"\n[{split.upper()}] Cargando {in_path}...")
        df = pd.read_parquet(in_path)
        
        df_out = process_dataframe(df, split)
        
        # Guardar
        df_out.to_parquet(out_path, index=False)
        print(f"  ✅ Guardado: {out_path} ({len(df_out):,} filas)")
        
        # Reporte
        report["splits"][split] = {
            "n_rows": len(df_out),
            "n_sku_unique": int(df_out['sku_key'].nunique()),
            "brand_coverage_pct": float(
                100 * (df_out['brand_parsed'] != 'Unknown').mean()
            ),
            "series_coverage_pct": float(
                100 * (df_out['series_parsed'] != 'UNKNOWN_SERIES').mean()
            ),
            "top_10_skus": df_out['sku_key'].value_counts().head(10).to_dict(),
            "top_10_brands": df_out['brand_parsed'].value_counts().head(10).to_dict(),
            "hw_category_dist": df_out['hw_category_parsed'].value_counts().to_dict(),
        }
    
    # Guardar reporte
    rpt_path = RESULTS_DIR / "sku_extraction_report.json"
    with open(rpt_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Reporte: {rpt_path}")
    
    print("\n🎯 PRÓXIMO PASO: ejecutar 05b_train_lgbm_v29_sku.py")
    print("=" * 60)


if __name__ == "__main__":
    main()