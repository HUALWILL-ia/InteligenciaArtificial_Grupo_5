import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

# Configuración de la página
st.set_page_config(
    page_title="DocuChat AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS para tema oscuro y chat estilo IA
st.markdown("""
<style>
    /* Importar fuente moderna */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Fondo oscuro global */
    .stApp {
        background: linear-gradient(180deg, #0d0d0d 0%, #1a1a2e 50%, #16213e 100%);
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar oscuro */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f1a 0%, #1a1a2e 100%);
        border-right: 1px solid #2d2d44;
    }
    
    [data-testid="stSidebar"] * {
        color: #e0e0e0 !important;
    }
    
    /* Header del chat */
    .chat-header {
        text-align: center;
        padding: 1.5rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 20px;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
    }
    
    .chat-header h1 {
        color: white;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 0 2px 10px rgba(0,0,0,0.3);
    }
    
    .chat-header p {
        color: rgba(255,255,255,0.85);
        font-size: 1rem;
        margin: 0.5rem 0 0 0;
    }
    
    /* Contenedor del chat */
    .chat-container {
        background: rgba(26, 26, 46, 0.6);
        border: 1px solid #2d2d44;
        border-radius: 20px;
        padding: 1.5rem;
        margin: 1rem 0;
        backdrop-filter: blur(10px);
        min-height: 400px;
        max-height: 500px;
        overflow-y: auto;
    }
    
    /* Mensaje del usuario */
    .user-msg {
        display: flex;
        justify-content: flex-end;
        margin: 1rem 0;
        animation: slideInRight 0.3s ease;
    }
    
    .user-bubble {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem 1.25rem;
        border-radius: 20px 20px 5px 20px;
        max-width: 75%;
        font-size: 0.95rem;
        line-height: 1.5;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    
    .user-avatar {
        width: 36px;
        height: 36px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-left: 10px;
        font-size: 1rem;
        flex-shrink: 0;
    }
    
    /* Mensaje del asistente */
    .assistant-msg {
        display: flex;
        justify-content: flex-start;
        margin: 1rem 0;
        animation: slideInLeft 0.3s ease;
    }
    
    .assistant-bubble {
        background: rgba(45, 45, 68, 0.8);
        border: 1px solid #3d3d5c;
        color: #e8e8e8;
        padding: 1rem 1.25rem;
        border-radius: 20px 20px 20px 5px;
        max-width: 75%;
        font-size: 0.95rem;
        line-height: 1.6;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }
    
    .assistant-avatar {
        width: 36px;
        height: 36px;
        background: linear-gradient(135deg, #00d4aa 0%, #00b894 100%);
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-right: 10px;
        font-size: 1rem;
        flex-shrink: 0;
    }
    
    /* Animaciones */
    @keyframes slideInRight {
        from { opacity: 0; transform: translateX(20px); }
        to { opacity: 1; transform: translateX(0); }
    }
    
    @keyframes slideInLeft {
        from { opacity: 0; transform: translateX(-20px); }
        to { opacity: 1; transform: translateX(0); }
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
    
    @keyframes bounce {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-5px); }
    }
    
    /* Input área */
    .input-area {
        background: rgba(26, 26, 46, 0.8);
        border: 1px solid #2d2d44;
        border-radius: 16px;
        padding: 1rem;
        margin-top: 1rem;
    }
    
    /* Estilizar inputs de Streamlit */
    .stTextInput > div > div > input {
        background: rgba(45, 45, 68, 0.9) !important;
        border: 2px solid #3d3d5c !important;
        border-radius: 12px !important;
        color: #ffffff !important;
        caret-color: #ffffff !important;
        padding: 0.875rem 1rem !important;
        font-size: 1rem !important;
        transition: all 0.3s ease !important;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #667eea !important;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.25) !important;
        caret-color: #667eea !important;
    }
    
    .stTextInput > div > div > input::placeholder {
        color: #888 !important;
    }
    
    /* Fix para inputs de contraseña */
    .stTextInput input[type="password"] {
        caret-color: #ffffff !important;
    }
    
    /* Asegurar visibilidad del cursor en todos los inputs */
    input, textarea {
        caret-color: #667eea !important;
    }
    
    /* Fix para el sidebar inputs */
    [data-testid="stSidebar"] .stTextInput > div > div > input {
        background: rgba(45, 45, 68, 0.9) !important;
        border: 2px solid #3d3d5c !important;
        color: #ffffff !important;
        caret-color: #ffffff !important;
    }
    
    [data-testid="stSidebar"] .stTextInput > div > div > input:focus {
        border-color: #667eea !important;
        caret-color: #667eea !important;
    }
    
    /* Botones */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.75rem 1.5rem !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3) !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 25px rgba(102, 126, 234, 0.4) !important;
    }
    
    /* File uploader */
    [data-testid="stFileUploader"] {
        background: rgba(45, 45, 68, 0.4);
        border: 2px dashed #667eea;
        border-radius: 16px;
        padding: 1.5rem;
        transition: all 0.3s ease;
    }
    
    [data-testid="stFileUploader"]:hover {
        border-color: #764ba2;
        background: rgba(45, 45, 68, 0.6);
    }
    
    [data-testid="stFileUploader"] * {
        color: #e0e0e0 !important;
    }
    
    /* Status cards */
    .status-card {
        background: rgba(45, 45, 68, 0.6);
        border: 1px solid #3d3d5c;
        border-radius: 12px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    .status-success {
        border-left: 4px solid #00d4aa;
    }
    
    .status-warning {
        border-left: 4px solid #ffa502;
    }
    
    .status-info {
        border-left: 4px solid #667eea;
    }
    
    /* Welcome screen */
    .welcome-container {
        text-align: center;
        padding: 3rem 2rem;
        background: rgba(26, 26, 46, 0.6);
        border: 1px solid #2d2d44;
        border-radius: 20px;
        margin: 2rem 0;
    }
    
    .welcome-icon {
        font-size: 4rem;
        margin-bottom: 1rem;
        animation: bounce 2s infinite;
    }
    
    .welcome-title {
        font-size: 1.5rem;
        font-weight: 600;
        color: #e8e8e8;
        margin-bottom: 0.5rem;
    }
    
    .welcome-text {
        color: #a0a0a0;
        font-size: 1rem;
    }
    
    /* Typing indicator */
    .typing-indicator {
        display: flex;
        gap: 4px;
        padding: 0.5rem;
    }
    
    .typing-dot {
        width: 8px;
        height: 8px;
        background: #667eea;
        border-radius: 50%;
        animation: pulse 1.5s infinite;
    }
    
    .typing-dot:nth-child(2) { animation-delay: 0.2s; }
    .typing-dot:nth-child(3) { animation-delay: 0.4s; }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background: rgba(45, 45, 68, 0.6) !important;
        border: 1px solid #3d3d5c !important;
        border-radius: 10px !important;
        color: #e0e0e0 !important;
    }
    
    .streamlit-expanderContent {
        background: rgba(30, 30, 50, 0.8) !important;
        border: 1px solid #3d3d5c !important;
        border-top: none !important;
        color: #c0c0c0 !important;
    }
    
    /* Sidebar steps */
    .step-box {
        background: rgba(102, 126, 234, 0.1);
        border: 1px solid rgba(102, 126, 234, 0.3);
        border-radius: 10px;
        padding: 0.75rem;
        margin: 0.5rem 0;
        transition: all 0.3s ease;
    }
    
    .step-box:hover {
        background: rgba(102, 126, 234, 0.2);
        transform: translateX(5px);
    }
    
    .step-number {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 24px;
        height: 24px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 50%;
        color: white;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 8px;
    }
    
    /* Hide Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Scrollbar styling */
    ::-webkit-scrollbar {
        width: 6px;
        height: 6px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(45, 45, 68, 0.3);
        border-radius: 3px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: #667eea;
        border-radius: 3px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: #764ba2;
    }
    
    /* Source document */
    .source-doc {
        background: rgba(102, 126, 234, 0.1);
        border: 1px solid rgba(102, 126, 234, 0.2);
        border-radius: 8px;
        padding: 0.75rem;
        margin: 0.5rem 0;
        font-size: 0.85rem;
        color: #b0b0b0;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 1rem 0;">
        <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🤖</div>
        <div style="font-size: 1.3rem; font-weight: 700; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">DocuChat AI</div>
        <div style="font-size: 0.85rem; color: #888; margin-top: 0.3rem;">Tu asistente de documentos</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # API Key
    st.markdown("#### 🔑 API Key")
    groq_api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_xxxxxxx...",
        label_visibility="collapsed"
    )
    
    if groq_api_key:
        st.markdown("""
        <div class="status-card status-success">
            <span style="color: #00d4aa;">✓</span> API Key configurada
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="status-card status-warning">
            <span style="color: #ffa502;">!</span> Ingresa tu API Key
        </div>
        """, unsafe_allow_html=True)
        st.markdown("[Obtener API Key gratis →](https://console.groq.com/)", unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Pasos
    st.markdown("#### 📋 Pasos")
    steps = [
        ("Configura API", "Ingresa tu key de Groq"),
        ("Sube PDF", "Arrastra tu documento"),
        ("Procesa", "Analiza el contenido"),
        ("¡Chatea!", "Pregunta lo que quieras")
    ]
    
    for i, (title, desc) in enumerate(steps, 1):
        st.markdown(f"""
        <div class="step-box">
            <span class="step-number">{i}</span>
            <strong>{title}</strong>
            <div style="font-size: 0.8rem; color: #888; margin-left: 32px;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("""
    <div style="text-align: center; font-size: 0.75rem; color: #666; padding: 1rem 0;">
        Powered by Llama 3.3 🦙<br>
        Grupo 5 - IA
    </div>
    """, unsafe_allow_html=True)

# Variables de sesión
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = ""

# Función para procesar PDF
def process_pdf(pdf_file):
    try:
        pdf_reader = PdfReader(pdf_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        
        if not text.strip():
            return None, "No se pudo extraer texto"
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = text_splitter.split_text(text)
        
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        vector_store = FAISS.from_texts(chunks, embeddings)
        return vector_store, f"{len(chunks)} fragmentos procesados"
    
    except Exception as e:
        return None, str(e)

# Header
st.markdown("""
<div class="chat-header">
    <h1>🤖 DocuChat AI</h1>
    <p>Chatea con tus documentos PDF usando inteligencia artificial</p>
</div>
""", unsafe_allow_html=True)

# Área de carga si no hay PDF procesado
if not st.session_state.pdf_processed:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("#### 📄 Sube tu documento")
        uploaded_file = st.file_uploader(
            "PDF",
            type=["pdf"],
            label_visibility="collapsed"
        )
        
        if uploaded_file:
            st.markdown(f"""
            <div class="status-card status-info">
                📎 <strong>{uploaded_file.name}</strong>
                <div style="font-size: 0.8rem; color: #888;">{uploaded_file.size / 1024:.1f} KB</div>
            </div>
            """, unsafe_allow_html=True)
            
            if st.button("🚀 Procesar documento", use_container_width=True):
                with st.spinner("Procesando..."):
                    vector_store, msg = process_pdf(uploaded_file)
                    if vector_store:
                        st.session_state.vector_store = vector_store
                        st.session_state.pdf_processed = True
                        st.session_state.pdf_name = uploaded_file.name
                        st.session_state.messages = []
                        st.balloons()
                        st.rerun()
                    else:
                        st.error(f"Error: {msg}")
        else:
            st.markdown("""
            <div class="welcome-container">
                <div class="welcome-icon">📚</div>
                <div class="welcome-title">¡Bienvenido a DocuChat AI!</div>
                <div class="welcome-text">Sube un PDF para comenzar a chatear con tu documento</div>
            </div>
            """, unsafe_allow_html=True)

# Chat interface
else:
    # Info del documento
    st.markdown(f"""
    <div class="status-card status-success">
        📄 <strong>{st.session_state.pdf_name}</strong> - Listo para chatear
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([6, 1])
    with col2:
        if st.button("📤 Nuevo"):
            st.session_state.vector_store = None
            st.session_state.pdf_processed = False
            st.session_state.messages = []
            st.rerun()
    
    # Verificar API Key
    if not groq_api_key:
        st.markdown("""
        <div class="status-card status-warning">
            ⚠️ <strong>API Key necesaria</strong><br>
            <span style="font-size: 0.9rem;">Ingresa tu Groq API Key en la barra lateral para chatear</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Contenedor del chat
        st.markdown('<div class="chat-container">', unsafe_allow_html=True)
        
        # Mostrar mensajes
        if not st.session_state.messages:
            st.markdown("""
            <div style="text-align: center; padding: 2rem; color: #888;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">💬</div>
                <div>¡Hola! Pregúntame algo sobre tu documento</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            for msg in st.session_state.messages:
                if msg["role"] == "user":
                    st.markdown(f"""
                    <div class="user-msg">
                        <div class="user-bubble">{msg["content"]}</div>
                        <div class="user-avatar">👤</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="assistant-msg">
                        <div class="assistant-avatar">🤖</div>
                        <div class="assistant-bubble">{msg["content"]}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Mostrar fuentes si existen
                    if "sources" in msg and msg["sources"]:
                        with st.expander("📚 Ver fuentes"):
                            for i, src in enumerate(msg["sources"], 1):
                                st.markdown(f"""
                                <div class="source-doc">
                                    <strong>Fragmento {i}:</strong><br>
                                    {src[:250]}{"..." if len(src) > 250 else ""}
                                </div>
                                """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Input del chat
        st.markdown("---")
        
        col1, col2 = st.columns([5, 1])
        
        with col1:
            user_input = st.text_input(
                "Mensaje",
                placeholder="Escribe tu pregunta aquí...",
                label_visibility="collapsed",
                key="user_input"
            )
        
        with col2:
            send_btn = st.button("Enviar ➤", use_container_width=True)
        
        # Procesar mensaje
        if send_btn and user_input:
            # Agregar mensaje del usuario
            st.session_state.messages.append({
                "role": "user",
                "content": user_input
            })
            
            try:
                llm = ChatGroq(
                    model_name="llama-3.3-70b-versatile",
                    temperature=0,
                    api_key=groq_api_key
                )
                
                # Buscar documentos relevantes
                docs = st.session_state.vector_store.similarity_search(user_input, k=4)
                context = "\n\n".join([doc.page_content for doc in docs])
                
                prompt = f"""Eres un asistente amigable y experto. Responde basándote en el contexto proporcionado.

Contexto:
{context}

Pregunta: {user_input}

Responde de forma clara y conversacional. Si no encuentras la información, dilo amablemente."""

                response = llm.invoke(prompt).content
                
                # Agregar respuesta
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "sources": [doc.page_content for doc in docs]
                })
                
                st.rerun()
                
            except Exception as e:
                st.error(f"Error: {str(e)}")

# Footer
st.markdown("""
<div style="text-align: center; padding: 1.5rem 0; color: #555; font-size: 0.8rem; margin-top: 2rem;">
    Hecho con 💜 por Grupo 5 | Proyecto de Inteligencia Artificial
</div>
""", unsafe_allow_html=True)
