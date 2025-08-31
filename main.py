import streamlit as st
from PyPDF2 import PdfReader
from services import pdf_loader, llm_chain
import os
from dotenv import load_dotenv
import random

# Load .env file
load_dotenv()

def main():
    st.title("AI PDF Reader with LangChain by Basit Channa")
    st.write("Upload a PDF and ask questions about it!")

    # ---------------------------
    # Initialize session state
    # ---------------------------
    if "chain" not in st.session_state:
        st.session_state.chain = None
    if "session_id" not in st.session_state:
        st.session_state.session_id = None
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # ---------------------------
    # PDF Upload
    # ---------------------------
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    if uploaded_file is not None:
        # Read PDF
        pdf_reader = PdfReader(uploaded_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"

        cleaned_text = pdf_loader.clean_pdf_text(text)
        
        # with st.expander("View PDF Content"):
        #     st.text_area("PDF Content", value=cleaned_text, height=300)

        # Create LLM conversation chain and session ID if not already created
        if st.session_state.chain is None:
            session_id = random.randint(1, 100000)
            st.session_state.session_id = session_id
            st.session_state.chain = llm_chain.create_pdf_conversation_chain(cleaned_text, session_id)
            
            # Add initial AI greeting
            if not st.session_state.messages:
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": "Hello! I've processed your PDF. How can I help you with questions about this document?"
                })

    # ---------------------------
    # Display chat messages
    # ---------------------------
    if st.session_state.chain:
        st.subheader("Chat")
        
        # Create a container for chat messages
        chat_container = st.container()
        
        with chat_container:
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.write(message["content"])

        # ---------------------------
        # User input at bottom
        # ---------------------------
        user_question = st.chat_input("Ask a question about the PDF...")
        
        if user_question:
            # Add user message to chat immediately
            st.session_state.messages.append({
                "role": "user", 
                "content": user_question
            })
            
            # Add loading message for AI
            st.session_state.messages.append({
                "role": "assistant", 
                "content": "🤔 Thinking..."
            })
            
            # Rerun to show user message and loading immediately
            st.rerun()

    # ---------------------------
    # Process AI response if there's a pending question
    # ---------------------------
    if (st.session_state.chain and 
        len(st.session_state.messages) > 0 and 
        st.session_state.messages[-1]["role"] == "assistant" and 
        st.session_state.messages[-1]["content"] == "🤔 Thinking..."):
        
        # Get the user question (second to last message)
        user_question = st.session_state.messages[-2]["content"]
        
        # Show loading spinner while processing
        with st.spinner("AI is processing your question..."):
            answer = llm_chain.ask_pdf_question(
                st.session_state.chain,
                user_question,
                st.session_state.session_id
            )
        
        # Replace loading message with actual response
        if answer:
            st.session_state.messages[-1]["content"] = answer
        else:
            st.session_state.messages[-1]["content"] = "Sorry, I couldn't process your question. Please try again."
        
        # Rerun to show the final response
        st.rerun()

if __name__ == "__main__":
    main()