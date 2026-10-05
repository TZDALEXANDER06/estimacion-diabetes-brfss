"""M2 — Separa y SELLA las particiones antes de cualquier exploracion.

Uso:  python -m src.data.split

- desarrollo (85 %) y prueba (15 %), estratificadas por diabetes_declarada
- prediabetes: grupo de validacion, nunca se usa para entrenar
El hash se guarda en configs/particiones.sha256 (se versiona en Git). Si ya existe y no coincide,
el script se detiene: las particiones no se cambian en silencio.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import experimento, ruta, semilla
from src.utils import guardar_tabla, sha256_texto


def hash_particiones(part: pd.DataFrame) -> str:
    texto = part.sort_index().reset_index()[["fila_id", "conjunto"]].to_csv(index=False)
    return sha256_texto(texto)


def particionar(cohorte: pd.DataFrame) -> pd.DataFrame:
    modelo = cohorte[cohorte["grupo"] == "modelo"]
    ids_des, ids_pru = train_test_split(
        modelo.index.to_numpy(), test_size=experimento()["proporcion_prueba"],
        stratify=modelo["diabetes_declarada"].to_numpy(), random_state=semilla())
    part = pd.Series("prediabetes", index=cohorte.index, name="conjunto")
    part.loc[ids_des] = "desarrollo"
    part.loc[ids_pru] = "prueba"
    return part.to_frame()


def main() -> None:
    cohorte = pd.read_parquet(ruta("cohorte"))
    part = particionar(cohorte)
    h = hash_particiones(part)
    archivo_hash = ruta("hash_particiones")
    if archivo_hash.exists():
        if archivo_hash.read_text().strip() != h:
            raise SystemExit("ERROR: las particiones no coinciden con el hash sellado. No se sobrescribe nada.")
        print("Particiones verificadas contra el hash sellado.")
    else:
        archivo_hash.write_text(h + "\n")
        print(f"Particiones selladas: {h}")
    part.to_parquet(ruta("particiones"))
    resumen = (part.join(cohorte[["diabetes_declarada"]]).groupby("conjunto")
               .agg(personas=("conjunto", "size"), positivos=("diabetes_declarada", "sum"),
                    prevalencia=("diabetes_declarada", "mean")).reset_index())
    guardar_tabla(resumen, "particiones_resumen")
    print(resumen.to_string(index=False))


if __name__ == "__main__":
    main()
