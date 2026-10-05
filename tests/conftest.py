import pytest

from src.config import ruta


def requiere(clave: str):
    """Omite la prueba si el archivo de datos aun no se ha generado."""
    falta = not ruta(clave).exists()
    return pytest.mark.skipif(falta, reason="falta " + ruta(clave).name + ": ejecute el paso correspondiente")
