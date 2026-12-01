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
    historial_reciente: list[str] = Field(default_factory=list, description="Oraciones recientes para evitar repeticiones")

# 2. Molde exacto que Gemini debe devolver
class EjercicioGramatica(BaseModel):
    oracion_incompleta: str = Field(description="Oración en francés con '___' donde falta la palabra")
    traduccion_espanol: str = Field(description="Traducción completa al idioma base (español o inglés) para dar contexto")
    opciones: list[str] = Field(description="Lista de 4 opciones posibles en francés")
    respuesta_correcta: str = Field(description="La opción exacta que completa la oración")
    explicacion_regla: str = Field(description="Explicación clara en el idioma base de por qué esa es la respuesta correcta")

TOPIC_GUIDANCE = {
    "Entrevistas de Trabajo TI": (
        "Situaciones reales de entrevistas técnicas, reuniones de equipo, experiencia en desarrollo de software, "
        "trabajo remoto, proyectos, habilidades técnicas o negociación laboral en una empresa francófona."
    ),
    "Vida Diaria y Trámites": (
        "Situaciones cotidianas y trámites administrativos reales: alquilar un apartamento, ir al banco, "
        "la préfecture, el médico/farmacia, transporte público, supermercado o correo. "
        "NO uses vocabulario de tecnología ni entrevistas de trabajo."
    ),
    "Passé Composé vs Imparfait": (
        "Contraste natural entre acciones puntuales/completadas (passé composé) y descripciones, hábitos o "
        "acciones en progreso en el pasado (imparfait), usando contextos variados (viajes, anécdotas, mudanza, infancia, fin de semana). "
        "NO uses vocabulario de tecnología ni entrevistas de trabajo."
    ),
    "Preposiciones y Artículos": (
        "Uso preciso de preposiciones de lugar, tiempo y verbos (à, de, en, chez, dans, pour, par) y artículos "
        "(définis, indéfinis, partitifs: du, de la, des, au, aux) en escenas variadas de la vida cotidiana. "
        "NO uses vocabulario de tecnología ni entrevistas de trabajo."
    ),
    "Expresiones Nativas": (
        "Modismos, conectores coloquiales y expresiones idiomáticas frecuentes que usan los hablantes nativos "
        "en conversaciones informales con amigos, colegas o vecinos (ej. avoir la pêche, du coup, ça marche, laisser tomber, etc.). "
        "NO uses vocabulario de tecnología ni entrevistas de trabajo."
    ),
    "Conjugación de Verbos": (
        "Ejercicios cortos centrados en verbos irregulares frecuentes en francés (être, avoir, aller, faire, pouvoir, "
        "vouloir, devoir, prendre, venir, voir, savoir, dire, mettre, etc.). "
        "OBLIGATORIO: muestra el verbo en infinitivo y el tiempo verbal entre paréntesis inmediatamente después de '___' "
        "(ejemplo: 'Hier, nous ___ (aller - passé composé) au cinéma.' o 'Demain, tu ___ (faire - futur simple) le rapport.'). "
        "El campo 'respuesta_correcta' y las 4 opciones deben contener únicamente el verbo conjugado (sin el paréntesis)."
    ),
}

# 3. Creación del endpoint POST /generar-ejercicio
@app.post("/generar-ejercicio", response_model=EjercicioGramatica)
async def generar_ejercicio(solicitud: SolicitudEjercicio):
    is_english = solicitud.idioma_base.strip().lower() == "en"
    tema_limpio = solicitud.tema.strip()
    guia_tema = TOPIC_GUIDANCE.get(
        tema_limpio,
        f"Enfócate estricta y exclusivamente en el tema '{tema_limpio}' con situaciones cotidianas variadas.",
    )

    if is_english:
        system_instruction = (
            f"You are a native French teacher. Adapt every exercise strictly to the topic '{tema_limpio}'. "
            "CRITICAL: Write ALL translations ('traduccion_espanol') and grammar explanations ('explicacion_regla') "
            "exclusively in natural ENGLISH, never in Spanish."
        )
        prompt = f"""Create a unique, varied French fill-in-the-blank exercise.
Student level: {solicitud.nivel}.
Selected topic (MANDATORY): {tema_limpio}.
Topic focus (in Spanish for reference): {guia_tema}
Target language for translation and explanation: ENGLISH.
Strict rules:
- The French sentence must be strictly about '{tema_limpio}'.
- Vary subjects (je, tu, il/elle, nous, vous, ils/elles, proper names), verbs, and everyday situations so exercises feel fresh.
- FORBIDDEN to repeat or use similar structures to these recent sentences: {solicitud.historial_reciente}
- The French sentence must be 100% natural and have exactly one blank marked '___'.
- All 4 options must be plausible, with only one grammatically and contextually correct.
- IMPORTANT: Even though the JSON field is named 'traduccion_espanol', its value MUST be written in ENGLISH (not Spanish). 'explicacion_regla' MUST also be in ENGLISH."""
    else:
        system_instruction = (
            f"Eres un profesor nativo de francés. Adapta cada ejercicio estrictamente al tema '{tema_limpio}' "
            "que pidió el estudiante, sin desviarte a otros temas. Responde las traducciones y explicaciones exclusivamente en español."
        )
        prompt = f"""Crea un ejercicio único y variado de francés para completar espacios en blanco.
Nivel del estudiante: {solicitud.nivel}.
Tema seleccionado (OBLIGATORIO): {tema_limpio}.
Enfoque del tema: {guia_tema}
Idioma base para la traducción y la explicación: español.
Reglas estrictas:
- La oración en francés debe tratar EXCLUSIVAMENTE sobre el tema '{tema_limpio}'.
- Varía los sujetos (je, tu, il/elle, nous, vous, ils/elles, nombres propios), verbos y situaciones cotidianas.
- PROHIBIDO repetir o usar estructuras similares a estas oraciones recientes: {solicitud.historial_reciente}
- La oración debe ser 100% natural, usada en países francófonos, y tener un único espacio en blanco marcado exactamente con '___'.
- Las 4 opciones deben ser plausibles pero solo una debe ser correcta gramatical y contextualmente.
- Tanto 'traduccion_espanol' como 'explicacion_regla' deben estar redactadas en español."""

    try:
        response = await client.aio.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.95,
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
    is_english = datos.idioma_base.strip().lower() == "en"
    if is_english:
        system_instruction = (
            "You are a patient, accurate French teacher focused on natural French for daily life and work in French-speaking countries. "
            "Check spelling, accents, gender, number, and verb conjugation. "
            "CRITICAL: Write 'traduccion' and 'explicacion_errores' exclusively in ENGLISH, never in Spanish."
        )
        prompt = f"""Evaluate this French sentence written by a {datos.nivel} student: '{datos.frase_frances}'.
Write both 'traduccion' (English translation) and 'explicacion_errores' (detailed explanation in English) exclusively in ENGLISH."""
    else:
        system_instruction = (
            "Eres un profesor de francés paciente y preciso, enfocado en francés natural para la vida diaria y laboral en países francófonos. "
            "Revisa ortografía, tildes (accents), género, número y conjugación. Responde las traducciones y explicaciones exclusivamente en español."
        )
        prompt = f"""Evalúa esta oración escrita por un estudiante de francés nivel {datos.nivel}: '{datos.frase_frances}'.
Redacta tanto 'traduccion' como 'explicacion_errores' exclusivamente en español."""

    try:
        response = await client.aio.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.2,
                response_mime_type="application/json",
                response_schema=EvaluacionGramatical,
            ),
        )
        return response.parsed
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
