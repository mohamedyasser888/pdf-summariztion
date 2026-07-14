# Modern LangChain 0.3+ imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from typing import List, Dict, Optional, Any
import os
from dotenv import load_dotenv
import uuid
from collections import defaultdict

load_dotenv()

class RAGPipeline:
    def __init__(self):
        """Initialize the RAG pipeline with embeddings, vector store, and LLM"""
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY not found in environment variables")
        
        # Initialize embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        
        # Initialize vector store
        self.vector_store = None
        self.retriever = None
        
        # Initialize LLM with supported model
        self.llm = ChatGroq(
            groq_api_key=self.groq_api_key,
            model_name="llama-3.3-70b-versatile",
            temperature=0.1
        )
        
        # Store conversation histories per session (using list of message tuples)
        # Format: {session_id: [(HumanMessage, AIMessage), ...]}
        self.conversation_histories: Dict[str, List[tuple]] = defaultdict(list)
        
        # Document metadata
        self.documents: List[dict] = []
    
    def process_pdf(self, pdf_path: str) -> str:
        """Load and process a PDF file"""
        # Load PDF
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()
        
        # Add source metadata to each page
        doc_id = str(uuid.uuid4())
        filename = os.path.basename(pdf_path)
        for page in pages:
            page.metadata["doc_id"] = doc_id
            page.metadata["source"] = filename
        
        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = text_splitter.split_documents(pages)
        
        # Create or update vector store
        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vector_store.add_documents(chunks)
        
        # Update retriever
        self.retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )
        
        # Store document metadata
        self.documents.append({
            "doc_id": doc_id,
            "filename": filename,
            "num_chunks": len(chunks)
        })
        
        return doc_id
    
    def has_documents(self) -> bool:
        """Check if any documents have been processed"""
        return self.vector_store is not None
    
    def query(self, question: str, session_id: Optional[str] = None) -> Dict:
        """Query the RAG pipeline with a question using modern LangChain LCEL"""
        if not self.retriever:
            raise ValueError("No documents loaded. Please upload a PDF first.")
        
        # Create or retrieve session ID
        if session_id is None:
            session_id = str(uuid.uuid4())
        
        # Get conversation history for this session
        history = self.conversation_histories[session_id]
        
        # Convert history to LangChain message format
        chat_history = []
        for human_msg, ai_msg in history:
            chat_history.append(human_msg)
            chat_history.append(ai_msg)
        
        # Create a history-aware retriever that reformulates the question based on chat history
        contextualize_q_system_prompt = """Given a chat history and the latest user question \
which might reference context in the chat history, formulate a standalone question \
which can be understood without the chat history. Do NOT answer the question, \
just reformulate it if needed and otherwise return it as is."""
        
        contextualize_q_prompt = ChatPromptTemplate.from_messages([
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}")
        ])
        
        # Build the history-aware retriever chain manually
        contextualize_chain = (
            contextualize_q_prompt
            | self.llm
            | StrOutputParser()
        )
        
        def format_docs(docs):
            """Format retrieved documents into a single string with source info"""
            context_parts = []
            for doc in docs:
                source = doc.metadata.get("source", "Unknown")
                page = doc.metadata.get("page", "Unknown")
                context_parts.append(f"[Source: {source}, Page: {page}]\n{doc.page_content}")
            return "\n\n".join(context_parts)
        
        # Create the main QA prompt with citation instructions
        qa_system_prompt = """You are an expert document analyst that provides comprehensive, well-structured answers based on the provided context.

ANALYSIS INSTRUCTIONS:
1. Thoroughly analyze the provided context to extract all relevant information
2. Organize information into logical sections and subsections when appropriate
3. If the text lacks clear structure, create meaningful sections based on content themes
4. Use clear headings, bullet points, and numbered lists to enhance readability
5. Provide comprehensive coverage of the topic, not just brief answers
6. Synthesize information from multiple sources when available
7. Identify and highlight key concepts, definitions, and important details

FORMATTING REQUIREMENTS:
- Use markdown formatting (headers, bold, lists) for better structure
- Create clear sections with ## or ### headers
- Use bullet points for lists of related items
- Use numbered lists for sequential information
- Include relevant details and context in each section

CITATION REQUIREMENTS:
- Always cite sources using format: [Source: filename, Page: X]
- Cite each piece of information to its specific source
- When combining information from multiple pages, cite all relevant sources

Context:
{context}

Provide a detailed, well-structured answer with clear sections and comprehensive coverage."""
        
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", qa_system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}")
        ])
        
        # Build the RAG chain manually using LCEL
        def retrieve_and_format(inputs):
            """Retrieve documents and format them with context"""
            # If we have chat history, contextualize the question
            if chat_history:
                contextualized_inputs = {
                    "input": inputs["input"],
                    "chat_history": chat_history
                }
                contextualized_question = contextualize_chain.invoke(contextualized_inputs)
            else:
                contextualized_question = inputs["input"]
            
            # Retrieve relevant documents
            docs = self.retriever.invoke(contextualized_question)
            
            # Format documents
            formatted_context = format_docs(docs)
            
            return {
                "context": formatted_context,
                "input": inputs["input"],
                "chat_history": chat_history,
                "retrieved_docs": docs  # Keep for source extraction
            }
        
        # Execute the retrieval
        retrieval_result = retrieve_and_format({"input": question})
        
        # Generate answer using the LLM
        qa_chain = qa_prompt | self.llm | StrOutputParser()
        answer = qa_chain.invoke(retrieval_result)
        
        # Extract sources with metadata from the retrieved documents
        sources = []
        if "retrieved_docs" in retrieval_result:
            for doc in retrieval_result["retrieved_docs"]:
                sources.append({
                    "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                    "source": doc.metadata.get("source", "Unknown"),
                    "page": doc.metadata.get("page", "Unknown"),
                    "doc_id": doc.metadata.get("doc_id", "Unknown")
                })
        
        # Store this interaction in the conversation history
        human_message = HumanMessage(content=question)
        ai_message = AIMessage(content=answer)
        self.conversation_histories[session_id].append((human_message, ai_message))
        
        return {
            "answer": answer,
            "sources": sources,
            "session_id": session_id
        }
    
    def clear(self):
        """Clear all documents and conversation histories"""
        self.vector_store = None
        self.retriever = None
        self.documents = []
        self.conversation_histories.clear()
