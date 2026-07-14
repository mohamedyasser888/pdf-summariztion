import streamlit as st
from rag_pipeline import RAGPipeline
import os
from dotenv import load_dotenv

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Chat with PDF - RAG Application",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'rag_pipeline' not in st.session_state:
    st.session_state.rag_pipeline = RAGPipeline()

if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'documents' not in st.session_state:
    st.session_state.documents = []

# Custom CSS
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .main-container {
        background-color: white;
        border-radius: 1rem;
        padding: 2rem;
        margin: 1rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    .chat-message {
        padding: 1.25rem;
        border-radius: 0.75rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
    }
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        margin-left: 2rem;
    }
    .ai-message {
        background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
        color: #1f2937;
        margin-right: 2rem;
        border: 1px solid #e5e7eb;
    }
    .source-card {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        padding: 1rem;
        border-radius: 0.5rem;
        margin-top: 0.75rem;
        border-left: 4px solid #f59e0b;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
    }
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 0.5rem;
        padding: 0.5rem 1rem;
        font-weight: 500;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.2);
    }
    .stTextInput>div>div>input {
        border-radius: 0.5rem;
        border: 2px solid #e5e7eb;
        padding: 0.75rem;
    }
    .stTextInput>div>div>input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    </style>
""", unsafe_allow_html=True)

# Header with gradient background
st.markdown("""
<div class='main-container'>
    <h1 style='text-align: center; color: #1f2937; margin-bottom: 0.5rem;'>📄 Chat with PDF</h1>
    <p style='text-align: center; color: #6b7280; margin-top: 0;'>Upload PDF documents and ask questions about their content using RAG with Groq</p>
</div>
""", unsafe_allow_html=True)

# Sidebar for document management
with st.sidebar:
    st.markdown("### 📁 Document Management")
    st.markdown("---")
    
    # File upload with better styling
    uploaded_files = st.file_uploader(
        "📤 Upload PDF files",
        type="pdf",
        accept_multiple_files=True,
        help="Upload one or more PDF files to analyze",
        label_visibility="visible"
    )
    
    # Process uploaded files
    if uploaded_files:
        with st.spinner("Processing PDFs..."):
            for file in uploaded_files:
                try:
                    # Save file temporarily
                    temp_path = f"temp_{file.name}"
                    with open(temp_path, "wb") as f:
                        f.write(file.getbuffer())
                    
                    # Process with RAG pipeline
                    doc_id = st.session_state.rag_pipeline.process_pdf(temp_path)
                    
                    # Add to documents list
                    st.session_state.documents.append({
                        "filename": file.name,
                        "doc_id": doc_id
                    })
                    
                    # Clean up temp file
                    os.remove(temp_path)
                    
                    st.success(f"✅ {file.name} processed successfully")
                except Exception as e:
                    st.error(f"❌ Error processing {file.name}: {str(e)}")
    
    # Display uploaded documents with better styling
    if st.session_state.documents:
        st.markdown("### 📚 Uploaded Documents")
        st.markdown("---")
        for idx, doc in enumerate(st.session_state.documents, 1):
            st.markdown(f"**{idx}.** 📄 {doc['filename']}")
        st.markdown(f"**Total:** {len(st.session_state.documents)} document(s)")
    
    # Clear all button with warning
    st.markdown("---")
    if st.button("🗑️ Clear All Documents", use_container_width=True, type="secondary"):
        st.session_state.rag_pipeline.clear()
        st.session_state.documents = []
        st.session_state.messages = []
        st.success("All documents cleared successfully!")
        st.rerun()
    
    # Add stats
    st.markdown("---")
    st.markdown("### 📊 Session Stats")
    if st.session_state.messages:
        st.metric("Messages", len(st.session_state.messages))
    else:
        st.metric("Messages", 0)

# Main chat interface
st.markdown("<div class='main-container'>", unsafe_allow_html=True)
st.markdown("### 💬 Chat")
st.markdown("---")

# Display chat messages with better styling
if st.session_state.messages:
    for message in st.session_state.messages:
        with st.container():
            if message["role"] == "user":
                st.markdown(f"""
                    <div class="chat-message user-message">
                        <div style='display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem;'>
                            <span>👤</span>
                            <strong>You</strong>
                        </div>
                        <div style='white-space: pre-wrap;'>{message["content"]}</div>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class="chat-message ai-message">
                        <div style='display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem;'>
                            <span>🤖</span>
                            <strong>Assistant</strong>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                st.markdown(message["content"])
                
                # Display sources if available with better styling
                if "sources" in message and message["sources"]:
                    with st.expander(f"📚 View {len(message['sources'])} Source(s)", expanded=False):
                        for idx, source in enumerate(message["sources"], 1):
                            st.markdown(f"""
                                <div class="source-card">
                                    <strong>📄 Source {idx}: {source['source']} - Page {source['page']}</strong><br>
                                    <small style='color: #6b7280;'>{source['content']}</small>
                                </div>
                            """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div style='text-align: center; padding: 3rem; color: #9ca3af;'>
        <h3>👋 Welcome!</h3>
        <p>Upload a PDF document from the sidebar and start asking questions.</p>
    </div>
    """, unsafe_allow_html=True)

# Chat input with better styling
st.markdown("---")
if prompt := st.chat_input("💬 Ask a question about your documents...", key="chat_input"):
    # Check if documents are loaded
    if not st.session_state.rag_pipeline.has_documents():
        st.error("⚠️ Please upload a PDF document first before asking questions.")
    else:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message immediately
        with st.container():
            st.markdown(f"""
                <div class="chat-message user-message">
                    <div style='display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem;'>
                        <span>👤</span>
                        <strong>You</strong>
                    </div>
                    <div style='white-space: pre-wrap;'>{prompt}</div>
                </div>
            """, unsafe_allow_html=True)
        
        # Get AI response with loading spinner
        with st.spinner("🤔 Thinking..."):
            try:
                result = st.session_state.rag_pipeline.query(
                    prompt,
                    st.session_state.get("session_id")
                )
                
                # Update session ID
                st.session_state.session_id = result["session_id"]
                
                # Add AI response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"]
                })
                
                # Display AI response
                with st.container():
                    st.markdown(f"""
                        <div class="chat-message ai-message">
                            <div style='display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem;'>
                                <span>🤖</span>
                                <strong>Assistant</strong>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    st.markdown(result["answer"])
                    
                    # Display sources with expander
                    if result["sources"]:
                        with st.expander(f"📚 View {len(result['sources'])} Source(s)", expanded=False):
                            for idx, source in enumerate(result["sources"], 1):
                                st.markdown(f"""
                                    <div class="source-card">
                                        <strong>📄 Source {idx}: {source['source']} - Page {source['page']}</strong><br>
                                        <small style='color: #6b7280;'>{source['content']}</small>
                                    </div>
                                """, unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"Error: {str(e)}"
                })

# Footer
st.markdown("</div>", unsafe_allow_html=True)
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #6b7280; padding: 1rem;'>
    <small>⚡ Built with Streamlit, LangChain, FAISS, and Groq API</small>
    <br>
    <small style='color: #9ca3af;'>🚀 Powered by Llama 3.3 70B</small>
</div>
""", unsafe_allow_html=True)
