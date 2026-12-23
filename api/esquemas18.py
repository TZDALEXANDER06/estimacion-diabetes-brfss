"""Esquema de entrada de la version 2 (modelo de 18 preguntas). La salida usa el mismo esquema Resultado de la v1."""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from api.esquemas import Sexo, SiNoNoSe


class Idioma(str, Enum):
    es = "es"
    en = "en"


class Raza(str, Enum):
    blanca = "blanca"
    negra = "negra"
    asiatica = "asiatica"
    indigena = "indigena"
    otra = "otra"
    multirracial = "multirracial"
    mestiza = "mestiza"            # mezcla indigena y europea: en _RACEGR3 cuenta como multirracial
    no_se = "no_se"


class PresionAlta(str, Enum):
    si = "si"
    embarazo = "embarazo"          # solo durante el embarazo
    no = "no"
    limite = "limite"              # en el limite o prehipertension
    no_se = "no_se"


class ColesterolAlto(str, Enum):
    si = "si"
    no = "no"
    nunca_medido = "nunca_medido"
    no_se = "no_se"


class UltimaMedicion(str, Enum):
    menos_1 = "menos_1"
    de_1_a_2 = "de_1_a_2"
    de_2_a_5 = "de_2_a_5"
    mas_5 = "mas_5"
    no_se = "no_se"


class SaludGeneral(str, Enum):
    excelente = "excelente"
    muy_buena = "muy_buena"
    buena = "buena"
    regular = "regular"
    mala = "mala"


class SituacionLaboral(str, Enum):
    empleado = "empleado"
    independiente = "independiente"
    sin_trabajo_mas_1 = "sin_trabajo_mas_1"
    sin_trabajo_menos_1 = "sin_trabajo_menos_1"
    hogar = "hogar"
    estudiante = "estudiante"
    jubilado = "jubilado"
    no_puede_trabajar = "no_puede_trabajar"


class Tragos(str, Enum):
    ninguno = "ninguno"
    de_1_a_7 = "1_7"
    de_8_a_14 = "8_14"
    mas_14 = "15_mas"


class Entrada18(BaseModel):
    """Las 18 preguntas del formulario de la version 2. Dos se omiten segun las respuestas previas:
    'medicamento_presion' solo si 'presion_alta' es 'si', y 'ultima_medicion_colesterol' si nunca se midio."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "edad": 55, "sexo": "mujer", "hispano": "no", "raza": "blanca", "estatura_cm": 160, "peso_kg": 80,
        "presion_alta": "si", "medicamento_presion": "si", "colesterol_alto": "no",
        "ultima_medicion_colesterol": "menos_1", "infarto": "no", "enfermedad_coronaria": "no",
        "enfermedad_renal": "no", "salud_general": "buena", "dificultad_caminar": "no",
        "situacion_laboral": "empleado", "vacuna_neumonia": "no", "tragos_semana": "ninguno"}})

    edad: int = Field(ge=18, le=120)
    sexo: Sexo
    hispano: SiNoNoSe
    raza: Raza
    estatura_cm: float = Field(ge=100, le=250)
    peso_kg: float = Field(ge=25, le=350)
    presion_alta: PresionAlta
    medicamento_presion: SiNoNoSe | None = None
    colesterol_alto: ColesterolAlto
    ultima_medicion_colesterol: UltimaMedicion | None = None
    infarto: SiNoNoSe
    enfermedad_coronaria: SiNoNoSe
    enfermedad_renal: SiNoNoSe
    salud_general: SaludGeneral
    dificultad_caminar: SiNoNoSe
    situacion_laboral: SituacionLaboral
    vacuna_neumonia: SiNoNoSe
    tragos_semana: Tragos

    @model_validator(mode="after")
    def _imc_plausible(self):
        imc = self.peso_kg / (self.estatura_cm / 100) ** 2
        if not 10 <= imc <= 100:
            raise ValueError(f"La combinación de estatura y peso da un IMC de {imc:.1f}, que no es plausible.")
        return self
