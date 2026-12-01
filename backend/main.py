from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()
client = genai.Client()
app = FastAPI(title="API Tutor de Gramática Francesa")

# Permiso CORS para que tu teléfono o navegador pueda conectarse
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# PRIMER POST: GENERAR EJERCICIOS DE GRAMÁTICA
# ==========================================

# 1. Molde de lo que envía tu teléfono
class SolicitudEjercicio(BaseModel):
    nivel: str = Field(default="A1", description="Nivel: A1, A2 o B1")
    tema: str = Field(default="Entrevistas de Trabajo TI", description="Tema gramatical o práctico a practicar")
    idioma_base: str = Field(default="es", description="Idioma base para traducciones y explicaciones: 'es' o 'en'")

# 2. Molde exacto que Gemini debe devolver
class EjercicioGramatica(BaseModel):
    oracion_incompleta: str = Field(description="Oración en francés con '___' donde falta la palabra")
    traduccion_espanol: str = Field(description="Traducción completa al idioma base (español o inglés) para dar contexto")
    opciones: list[str] = Field(description="Lista de 4 opciones posibles en francés")
    respuesta_correcta: str = Field(description="La opción exacta que completa la oración")
    explicacion_regla: str = Field(description="Explicación clara en el idioma base de por qué esa es la respuesta correcta")

# 3. Creación del endpoint POST /generar-ejercicio
@app.post("/generar-ejercicio", response_model=EjercicioGramatica)
async def generar_ejercicio(solicitud: SolicitudEjercicio):
    lang_name = "inglés (English)" if solicitud.idioma_base.lower() == "en" else "español"
    prompt = f"""Crea un ejercicio de gramática o vocabulario francés para completar espacios en blanco.
    Perfil del estudiante: alguien que planea vivir o trabajar en un país francófono (por ejemplo, en tecnología/TI, trámites diarios o conversaciones reales con nativos).
    Nivel del estudiante: {solicitud.nivel}.
    Categoría / tema: {solicitud.tema}.
    Idioma base para la traducción y la explicación: {lang_name}.
    Asegúrate de que:
    - La oración en francés sea 100% natural, útil y realista para la vida cotidiana o laboral en un país francófono.
    - Tenga un único espacio en blanco marcado exactamente con '___'.
    - Las 4 opciones sean plausibles pero solo una sea gramaticalmente y contextualmente correcta.
    - Tanto 'traduccion_espanol' (la traducción) como 'explicacion_regla' estén redactadas en {lang_name}."""

    try:
        response = await client.aio.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=f"Eres un profesor nativo de francés experto en preparar profesionales y residentes para vivir y trabajar en países francófonos. Responde las traducciones y explicaciones exclusivamente en {lang_name}.",
                temperature=0.7,  # Un poco de creatividad para que no repita siempre las mismas frases
                response_mime_type="application/json",
                response_schema=EjercicioGramatica,
            ),
        )
        return response.parsed
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==========================================
# SEGUNDO POST: EVALUAR UNA ORACIÓN ESCRITA POR TI
# ==========================================

# 1. Molde de entrada
class OracionUsuario(BaseModel):
    frase_frances: str = Field(..., min_length=2, description="Oración escrita por el estudiante")
    nivel: str = Field(default="A1")
    idioma_base: str = Field(default="es", description="Idioma base para traducciones y explicaciones: 'es' o 'en'")

# 2. Molde de salida
class EvaluacionGramatical(BaseModel):
    es_correcta: bool = Field(description="True si la frase está gramaticalmente bien, False si tiene errores")
    frase_corregida: str = Field(description="La frase escrita de forma natural y correcta en francés")
    traduccion: str = Field(description="Traducción al idioma base de lo que el usuario quiso decir")
    explicacion_errores: str = Field(description="Explicación detallada en el idioma base de los errores (o felicitación si está perfecta)")

# 3. Creación del endpoint POST /evaluar-oracion
@app.post("/evaluar-oracion", response_model=EvaluacionGramatical)
async def evaluar_oracion(datos: OracionUsuario):
    lang_name = "inglés (English)" if datos.idioma_base.lower() == "en" else "español"
    prompt = f"""Evalúa esta oración escrita por un estudiante de francés nivel {datos.nivel} que se prepara para vivir o trabajar en un país francófono: '{datos.frase_frances}'.
    Idioma base para la traducción y explicación: {lang_name}.
    Redacta tanto 'traduccion' como 'explicacion_errores' en {lang_name}."""

    try:
        response = await client.aio.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=f"Eres un profesor de francés paciente y preciso, enfocado en francés natural para la vida diaria y laboral en países francófonos. Revisa ortografía, tildes (accents), género, número y conjugación. Responde las traducciones y explicaciones exclusivamente en {lang_name}.",
                temperature=0.2,
                response_mime_type="application/json",
                response_schema=EvaluacionGramatical,
            ),
        )
        return response.parsed
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
