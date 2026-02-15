import streamlit as st
import pandas as pd
from mistralai.client import MistralClient
from mistralai.models.chat_message import ChatMessage

# Page config
st.set_page_config(page_title="HBDB Banking Bot", layout="wide")

# Initialize Mistral client
client = MistralClient(api_key="Z5xYkZ8kJjNfJCJVOJDLwXO27OJfaZi5")

# Load FAQ data
@st.cache_data
def load_faqs():
    df = pd.read_csv("hbdb_banking_faqs (2) (1).csv")
    return df

# Create FAQ context
@st.cache_data
def create_faq_context():
    df = load_faqs()
    faq_text = "Banking FAQs:\n\n"
    for idx, row in df.iterrows():
        faq_text += f"Q: {row['Question']}\nA: {row['Answer']}\n\n"
    return faq_text

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# UI
st.title("🏦 HBDB Banking Bot")
st.markdown("*Powered by Mistral Large AI*")
st.divider()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
user_input = st.chat_input("Ask me about HBDB banking services...")

if user_input:
    # Add user message to chat
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
    
    # Generate bot response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Get FAQ context
                faq_context = create_faq_context()
                
                # Create system prompt
                system_prompt = f"""You are a helpful HBDB banking assistant. 
Use the provided banking FAQs to answer customer questions accurately. 
If a question is not answerable from the FAQs, politely let the customer know and suggest contacting customer service.

{faq_context}"""
                
                # Call Mistral API
                messages = [
                    ChatMessage(role="system", content=system_prompt),
                    *[ChatMessage(role=m["role"], content=m["content"]) for m in st.session_state.messages]
                ]
                
                response = client.chat(
                    model="mistral-large-latest",
                    messages=messages,
                    temperature=0.7,
                    max_tokens=500
                )
                
                bot_response = response.choices[0].message.content
                st.markdown(bot_response)
                
                # Add bot response to chat
                st.session_state.messages.append({"role": "assistant", "content": bot_response})
                
            except Exception as e:
                st.error(f"Error: {str(e)}")

# Sidebar
with st.sidebar:
    st.header("📋 About")
    st.markdown("""
    This banking bot uses HBDB's comprehensive FAQ database and the 
    **Mistral Large** language model to provide accurate banking assistance.
    
    **Features:**
    - 🤖 AI-powered responses
    - 📚 FAQ-based knowledge
    - 💬 Chat history
    - 🏪 Customer support
    """)
    
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()
