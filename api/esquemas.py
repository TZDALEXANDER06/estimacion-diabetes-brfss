"""Esquemas de entrada y salida. Las respuestas usan palabras, no los codigos del BRFSS;
la conversion a codigos vive en api/conversion.py."""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Sexo(str, Enum):
    hombre = "hombre"
    mujer = "mujer"


class SiNo(str, Enum):
    si = "si"
    no = "no"


class SiNoNoSe(str, Enum):
    si = "si"
    no = "no"
    no_se = "no_se"


class Colesterol(str, Enum):
    si = "si"
    no = "no"
    nunca_medido = "nunca_medido"
    no_se = "no_se"


class Tabaquismo(str, Enum):
    diario = "diario"
    algunos_dias = "algunos_dias"
    exfumador = "exfumador"
    nunca = "nunca"


class Educacion(str, Enum):
    sin_colegio = "sin_colegio"
    colegio = "colegio"
    superior_incompleta = "superior_incompleta"
    universidad = "universidad"


class Entrada(BaseModel):
    """Las 13 preguntas del formulario."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "edad": 52, "sexo": "mujer", "estatura_cm": 160, "peso_kg": 78, "hipertension": "si",
        "colesterol_alto": "no", "actividad_fisica": "si", "tabaquismo": "nunca", "alcohol_elevado": "no",
        "frutas_diarias": "si", "verduras_diarias": "si", "acv": "no", "cardiopatia": "no",
        "educacion": "colegio"}})

    edad: int = Field(ge=18, le=120, description="Edad en años cumplidos")
    sexo: Sexo
    estatura_cm: float = Field(ge=100, le=250, description="Estatura en centímetros")
    peso_kg: float = Field(ge=25, le=350, description="Peso en kilogramos")
    hipertension: SiNoNoSe = Field(description="¿Un profesional le dijo que tiene la presión arterial alta?")
    colesterol_alto: Colesterol = Field(description="¿Un profesional le dijo que tiene el colesterol alto?")
    actividad_fisica: SiNo = Field(description="En el último mes, aparte del trabajo, ¿hizo actividad física?")
    tabaquismo: Tabaquismo
    alcohol_elevado: SiNo = Field(description="Más de 14 tragos por semana (hombres) o más de 7 (mujeres)")
    frutas_diarias: SiNo
    verduras_diarias: SiNo
    acv: SiNoNoSe = Field(description="¿Le dijeron que tuvo un accidente cerebrovascular (derrame cerebral)?")
    cardiopatia: SiNoNoSe = Field(description="¿Le dijeron que tuvo un infarto o una enfermedad coronaria?")
    educacion: Educacion

    @model_validator(mode="after")
    def _imc_plausible(self):
        imc = self.peso_kg / (self.estatura_cm / 100) ** 2
        if not 10 <= imc <= 100:
            raise ValueError(f"La combinación de estatura y peso da un IMC de {imc:.1f}, que no es plausible.")
        return self


class Factor(BaseModel):
    variable: str
    etiqueta: str
    respuesta: str
    contribucion: float = Field(description="Aporte al cálculo en escala logit (positivo = aumenta)")


class Factores(BaseModel):
    aumentan: list[Factor]
    disminuyen: list[Factor]
    nota: str


class Intervalo(BaseModel):
    """Rango de la probabilidad entre los dos calibradores (Platt y el intervalo de Venn-Abers)."""
    inferior: float
    superior: float


class Resultado(BaseModel):
    nivel: Literal["bajo", "no_concluyente", "elevado"]
    titulo: str
    probabilidad: float
    porcentaje: int
    intervalo: Intervalo
    frecuencia_natural: str
    mensaje: str
    imc: float
    factores: Factores
    advertencias: list[str]
    aviso: str
    poblacion_referencia: str
