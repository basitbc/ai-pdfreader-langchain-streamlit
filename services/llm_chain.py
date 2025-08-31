from langchain_openai import ChatOpenAI  # Updated import
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import os

# Load OpenAI API key from environment
openai_api_key = os.environ.get("OPENAI_API_KEY")

# Store per-session memory
store = {}

def create_llm():
    """
    Initialize the ChatOpenAI LLM.
    """
    return ChatOpenAI(
        model="gpt-4o",
        temperature=0,
        max_tokens=None,
        timeout=None,
        max_retries=2,
        api_key=openai_api_key
    )

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    """
    Retrieve or create an in-memory chat history for a session.
    """
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

def create_pdf_conversation_chain(pdf_text: str, session_id: str):
    """
    Create a conversation chain with the PDF content as system prompt.
    """
    llm = create_llm()
    
    # Create a prompt template that includes the PDF content and conversation history
    prompt = ChatPromptTemplate.from_messages([
        ("system", f"""You are an AI assistant. Answer questions strictly based on the following PDF content:

{pdf_text}

Do not use any external knowledge. If the answer cannot be found in the PDF content, say "I cannot find that information in the provided PDF content."
"""),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ])
    
    # Create the chain: prompt -> llm -> output parser
    chain = prompt | llm | StrOutputParser()
    
    # Wrap with message history
    chain_with_history = RunnableWithMessageHistory(
        runnable=chain,
        get_session_history=get_session_history,
        input_messages_key="input",
        history_messages_key="history"
    )
    
    return chain_with_history

def ask_pdf_question(chain: RunnableWithMessageHistory, question: str, session_id: str):
    """
    Ask a question to the chain with session-based memory.
    """
    try:
        response = chain.invoke(
            {"input": question},
            config={"configurable": {"session_id": session_id}}
        )
        return response
    except Exception as e:
        return f"Error processing question: {str(e)}"