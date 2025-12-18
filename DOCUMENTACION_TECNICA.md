# 📚 DocuChat AI - Documentación Técnica

## Expediente Técnico del Prototipo

**Proyecto:** Sistema RAG (Retrieval-Augmented Generation) para Chat con PDFs Académicos  
**Versión:** 1.0.0  
**Grupo:** 5 - Inteligencia Artificial  
**Fecha:** Diciembre 2024

---

## 📋 Índice

1. [Descripción General](#descripción-general)
2. [Arquitectura del Sistema](#arquitectura-del-sistema)
3. [Requisitos del Sistema](#requisitos-del-sistema)
4. [Dependencias y Tecnologías](#dependencias-y-tecnologías)
5. [Instalación y Configuración](#instalación-y-configuración)
6. [Funcionamiento del Prototipo](#funcionamiento-del-prototipo)
7. [Flujo de Datos](#flujo-de-datos)
8. [Componentes Principales](#componentes-principales)
9. [API y Servicios Externos](#api-y-servicios-externos)
10. [Interfaz de Usuario](#interfaz-de-usuario)
11. [Limitaciones y Consideraciones](#limitaciones-y-consideraciones)
12. [Troubleshooting](#troubleshooting)

---

## 📖 Descripción General

### ¿Qué es DocuChat AI?

DocuChat AI es una aplicación web interactiva que permite a los usuarios **chatear con documentos PDF** utilizando inteligencia artificial. El sistema emplea la técnica **RAG (Retrieval-Augmented Generation)** para proporcionar respuestas precisas y contextualizadas basadas únicamente en el contenido del documento cargado.

### Objetivo del Proyecto

Desarrollar un prototipo funcional que demuestre la aplicación práctica de:
- Procesamiento de Lenguaje Natural (NLP)
- Embeddings y búsqueda semántica
- Modelos de lenguaje grandes (LLMs)
- Sistemas de recuperación de información

### Casos de Uso

| Caso de Uso | Descripción |
|-------------|-------------|
| Estudio académico | Estudiantes pueden hacer preguntas sobre papers y libros |
| Investigación | Búsqueda rápida de información en documentos extensos |
| Análisis de documentos | Extracción de información clave de reportes |
| Aprendizaje | Comprensión de textos complejos mediante preguntas |

---

## 🏗️ Arquitectura del Sistema

### Diagrama de Arquitectura

```
┌─────────────────────────────────────────────────────────────────┐
│                        FRONTEND                                  │
│                    (Streamlit Web App)                          │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐             │
│  │  Upload PDF │  │  Chat UI    │  │  Sidebar    │             │
│  └─────────────┘  └─────────────┘  └─────────────┘             │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    PROCESAMIENTO                                 │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐             │
│  │  PyPDF2     │  │  Text       │  │  HuggingFace│             │
│  │  (Lectura)  │  │  Splitter   │  │  Embeddings │             │
│  └─────────────┘  └─────────────┘  └─────────────┘             │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    ALMACENAMIENTO                                │
│              ┌─────────────────────┐                            │
│              │    FAISS Vector     │                            │
│              │    Store (RAM)      │                            │
│              └─────────────────────┘                            │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    GENERACIÓN                                    │
│              ┌─────────────────────┐                            │
│              │   Groq API          │                            │
│              │   (Llama 3.3 70B)   │                            │
│              └─────────────────────┘                            │
└─────────────────────────────────────────────────────────────────┘
```

### Patrón RAG (Retrieval-Augmented Generation)

```
Usuario pregunta ──► Búsqueda semántica ──► Recupera fragmentos relevantes
                                                      │
                                                      ▼
Respuesta ◄── LLM genera respuesta ◄── Contexto + Pregunta
```

---

## 💻 Requisitos del Sistema

### Hardware Mínimo

| Componente | Requisito Mínimo | Recomendado |
|------------|------------------|-------------|
| CPU | 2 cores | 4+ cores |
| RAM | 4 GB | 8+ GB |
| Almacenamiento | 2 GB libres | 5+ GB libres |
| Internet | Requerido | Banda ancha |

### Software

| Software | Versión |
|----------|---------|
| Python | 3.9 - 3.12 |
| Sistema Operativo | Windows 10/11, macOS, Linux |
| Navegador | Chrome, Firefox, Edge (actualizado) |

---

## 📦 Dependencias y Tecnologías

### Archivo requirements.txt

```txt
streamlit>=1.28.0
langchain>=0.1.0
langchain-community>=0.0.20
langchain-core>=0.1.0
langchain-groq>=0.1.0
langchain-text-splitters>=0.0.1
faiss-cpu>=1.7.4
pypdf>=3.17.0
sentence-transformers>=2.2.2
PyPDF2>=3.0.0
```

### Descripción de Dependencias

| Librería | Propósito | Versión |
|----------|-----------|---------|
| **Streamlit** | Framework web para la interfaz de usuario | >=1.28.0 |
| **LangChain** | Orquestación de componentes de IA | >=0.1.0 |
| **LangChain-Groq** | Integración con API de Groq | >=0.1.0 |
| **FAISS-CPU** | Base de datos vectorial para búsqueda semántica | >=1.7.4 |
| **PyPDF2** | Extracción de texto de archivos PDF | >=3.0.0 |
| **Sentence-Transformers** | Generación de embeddings de texto | >=2.2.2 |

### Tecnologías Utilizadas

| Categoría | Tecnología |
|-----------|------------|
| **Frontend** | Streamlit + HTML/CSS personalizado |
| **Backend** | Python |
| **IA/ML** | LangChain, HuggingFace Transformers |
| **Vector DB** | FAISS (Facebook AI Similarity Search) |
| **LLM** | Llama 3.3 70B (vía Groq API) |
| **Embeddings** | all-MiniLM-L6-v2 |

---

## 🚀 Instalación y Configuración

### Paso 1: Clonar/Descargar el Proyecto

```bash
git clone <url-del-repositorio>
cd Proyecto_IA_grupo_5
```

### Paso 2: Crear Entorno Virtual (Recomendado)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Paso 3: Instalar Dependencias

```bash
pip install -r requirements.txt
```

### Paso 4: Obtener API Key de Groq

1. Visitar [console.groq.com](https://console.groq.com/)
2. Crear una cuenta gratuita
3. Generar una API Key
4. Guardar la API Key de forma segura

### Paso 5: Ejecutar la Aplicación

```bash
python -m streamlit run app.py
```

La aplicación estará disponible en: `http://localhost:8501`

---

## ⚙️ Funcionamiento del Prototipo

### Proceso Completo

```
┌──────────────────────────────────────────────────────────────────┐
│ 1. CARGA DEL DOCUMENTO                                           │
│    Usuario sube PDF ──► PyPDF2 extrae texto                     │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ 2. PROCESAMIENTO (Chunking)                                      │
│    Texto completo ──► Dividir en fragmentos de 1000 caracteres  │
│                       con 200 de solapamiento                    │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ 3. VECTORIZACIÓN (Embeddings)                                    │
│    Fragmentos ──► Modelo all-MiniLM-L6-v2 ──► Vectores 384D     │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ 4. ALMACENAMIENTO                                                │
│    Vectores ──► FAISS Index (en memoria RAM)                    │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ 5. CONSULTA (Query)                                              │
│    Pregunta usuario ──► Embedding ──► Búsqueda en FAISS         │
│                                       (4 fragmentos más similares)│
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ 6. GENERACIÓN DE RESPUESTA                                       │
│    Contexto + Pregunta ──► Llama 3.3 70B ──► Respuesta          │
└──────────────────────────────────────────────────────────────────┘
```

### Parámetros de Configuración

| Parámetro | Valor | Descripción |
|-----------|-------|-------------|
| `chunk_size` | 1000 | Tamaño de cada fragmento de texto |
| `chunk_overlap` | 200 | Solapamiento entre fragmentos |
| `k` | 4 | Número de fragmentos a recuperar |
| `temperature` | 0 | Determinismo del LLM (0 = más preciso) |
| `model_name` | llama-3.3-70b-versatile | Modelo de Groq utilizado |
| `embedding_model` | all-MiniLM-L6-v2 | Modelo para embeddings |

---

## 🔄 Flujo de Datos

### Diagrama de Secuencia

```
Usuario          Streamlit       PyPDF2        FAISS         Groq API
   │                │               │            │               │
   │── Sube PDF ───►│               │            │               │
   │                │── Extrae ────►│            │               │
   │                │◄── Texto ────│            │               │
   │                │               │            │               │
   │                │── Crea embeddings ────────►│               │
   │                │◄── Index creado ──────────│               │
   │                │               │            │               │
   │── Pregunta ───►│               │            │               │
   │                │── Busca similares ────────►│               │
   │                │◄── 4 fragmentos ──────────│               │
   │                │               │            │               │
   │                │── Contexto + Pregunta ───────────────────►│
   │                │◄── Respuesta generada ───────────────────│
   │◄── Respuesta ──│               │            │               │
   │                │               │            │               │
```

---

## 🧩 Componentes Principales

### 1. Extractor de PDF (`process_pdf`)

```python
def process_pdf(pdf_file):
    # Lee el PDF página por página
    pdf_reader = PdfReader(pdf_file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    
    # Divide en chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_text(text)
    
    # Crea embeddings y vector store
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vector_store = FAISS.from_texts(chunks, embeddings)
    
    return vector_store
```

### 2. Sistema de Chat

```python
# Búsqueda de documentos relevantes
docs = vector_store.similarity_search(user_input, k=4)
context = "\n\n".join([doc.page_content for doc in docs])

# Generación de respuesta
prompt = f"""Contexto: {context}
Pregunta: {user_input}
Responde basándote en el contexto."""

response = llm.invoke(prompt).content
```

### 3. Gestión de Estado (Streamlit Session State)

```python
# Variables de sesión persistentes
st.session_state.vector_store  # Almacena el índice FAISS
st.session_state.pdf_processed # Estado de procesamiento
st.session_state.messages      # Historial del chat
st.session_state.pdf_name      # Nombre del archivo
```

---

## 🌐 API y Servicios Externos

### Groq API

| Aspecto | Detalle |
|---------|---------|
| **Endpoint** | api.groq.com |
| **Modelo** | llama-3.3-70b-versatile |
| **Autenticación** | API Key (Bearer Token) |
| **Límite gratuito** | ~14,400 tokens/minuto |
| **Latencia** | ~100-500ms |

### Obtener API Key

1. Ir a [console.groq.com](https://console.groq.com/)
2. Registrarse con email o Google
3. Navegar a "API Keys"
4. Crear nueva key
5. Copiar y guardar de forma segura

### HuggingFace (Embeddings)

| Aspecto | Detalle |
|---------|---------|
| **Modelo** | sentence-transformers/all-MiniLM-L6-v2 |
| **Dimensión** | 384 |
| **Ejecución** | Local (CPU) |
| **Tamaño** | ~90 MB |

---

## 🎨 Interfaz de Usuario

### Estructura de la UI

```
┌─────────────────────────────────────────────────────────────────┐
│                         HEADER                                   │
│                    🤖 DocuChat AI                                │
│         "Chatea con tus documentos PDF usando IA"               │
├─────────────┬───────────────────────────────────────────────────┤
│   SIDEBAR   │                 ÁREA PRINCIPAL                     │
│             │                                                    │
│ 🔑 API Key  │  ┌─────────────────────────────────────────────┐  │
│             │  │         CHAT CONTAINER                      │  │
│ 📋 Pasos    │  │                                             │  │
│  1. Config  │  │  👤 Usuario: [mensaje]                      │  │
│  2. Sube    │  │                                             │  │
│  3. Procesa │  │  🤖 Asistente: [respuesta]                  │  │
│  4. Chatea  │  │                                             │  │
│             │  └─────────────────────────────────────────────┘  │
│             │                                                    │
│             │  ┌──────────────────────────────┐ ┌──────────┐    │
│             │  │  Escribe tu pregunta...      │ │ Enviar ➤ │    │
│             │  └──────────────────────────────┘ └──────────┘    │
├─────────────┴───────────────────────────────────────────────────┤
│                         FOOTER                                   │
│              "Hecho con 💜 por Grupo 5 | Proyecto IA"           │
└─────────────────────────────────────────────────────────────────┘
```

### Paleta de Colores

| Elemento | Color | Código Hex |
|----------|-------|------------|
| Fondo principal | Negro/Azul oscuro | #0d0d0d → #1a1a2e |
| Acento primario | Púrpura | #667eea |
| Acento secundario | Violeta | #764ba2 |
| Éxito | Verde | #00d4aa |
| Advertencia | Naranja | #ffa502 |
| Texto principal | Blanco | #ffffff |
| Texto secundario | Gris | #888888 |

---

## ⚠️ Limitaciones y Consideraciones

### Limitaciones Técnicas

| Limitación | Descripción |
|------------|-------------|
| **PDFs escaneados** | No funciona con imágenes de texto (requiere OCR) |
| **Tamaño de archivo** | Recomendado < 50 MB |
| **Idioma** | Optimizado para español e inglés |
| **Conexión** | Requiere internet para Groq API |
| **Persistencia** | Vector store se pierde al cerrar la app |

### Consideraciones de Seguridad

- La API Key se almacena solo en sesión (no persistente)
- Los documentos se procesan localmente
- No se almacenan datos en servidores externos
- El contexto enviado a Groq incluye fragmentos del documento

### Rendimiento

| Operación | Tiempo Aproximado |
|-----------|-------------------|
| Procesamiento PDF (10 páginas) | 5-15 segundos |
| Generación de embeddings | 2-10 segundos |
| Búsqueda semántica | < 100ms |
| Generación de respuesta | 1-3 segundos |

---

## 🔧 Troubleshooting

### Problemas Comunes

#### Error: "API Key inválida"
```
Solución: Verificar que la API Key de Groq sea correcta y esté activa
```

#### Error: "No se pudo extraer texto del PDF"
```
Causa: PDF escaneado o protegido
Solución: Usar un PDF con texto seleccionable
```

#### Error: "ModuleNotFoundError"
```
Solución: pip install -r requirements.txt
```

#### La aplicación es lenta
```
Causa: Primera carga de modelos de embeddings
Solución: Esperar la primera carga (descarga ~90MB)
```

#### El cursor no aparece en los inputs
```
Solución: Ya corregido con caret-color en CSS
```

### Comandos Útiles

```bash
# Verificar instalación
pip list | grep -E "streamlit|langchain|faiss"

# Reinstalar dependencias
pip install --upgrade -r requirements.txt

# Ejecutar en modo debug
streamlit run app.py --logger.level=debug

# Limpiar caché de Streamlit
streamlit cache clear
```

---

## 📊 Métricas y Evaluación

### KPIs del Sistema

| Métrica | Valor Objetivo |
|---------|----------------|
| Tiempo de respuesta | < 5 segundos |
| Precisión de búsqueda | > 80% relevancia |
| Disponibilidad | 99% (depende de Groq) |
| Satisfacción usuario | > 4/5 |

---

## 📁 Estructura del Proyecto

```
Proyecto_IA_grupo_5/
│
├── app.py                      # Aplicación principal
├── requirements.txt            # Dependencias del proyecto
├── DOCUMENTACION_TECNICA.md    # Este documento
├── README.md                   # Instrucciones básicas
└── ChatPDF.zip                 # Backup del proyecto
```

---

## 👥 Créditos

**Desarrollado por:** Grupo 5 - Inteligencia Artificial

### Tecnologías de Terceros

- [Streamlit](https://streamlit.io/) - Framework de aplicaciones web
- [LangChain](https://langchain.com/) - Framework de aplicaciones LLM
- [Groq](https://groq.com/) - Inferencia de LLMs ultrarrápida
- [FAISS](https://github.com/facebookresearch/faiss) - Búsqueda de similitud
- [HuggingFace](https://huggingface.co/) - Modelos de ML

---

## 📝 Historial de Versiones

| Versión | Fecha | Cambios |
|---------|-------|---------|
| 1.0.0 | Dic 2024 | Versión inicial con interfaz moderna |

---

## 📄 Licencia

Este proyecto fue desarrollado con fines educativos para el curso de Inteligencia Artificial.

---

*Documento generado el: Diciembre 2024*

