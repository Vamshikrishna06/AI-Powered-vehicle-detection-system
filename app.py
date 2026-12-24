
import streamlit as st

from src.chatbot.assistant import respond

st.set_page_config(
    page_title="Vehicle Intelligence Assistant",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Vehicle Intelligence System")
st.subheader("Conversational Traffic Analytics")

st.caption(
    "Ask questions about vehicle detection, tracking, "
    "counting, entry/exit, parking and model evaluation."
)

with st.sidebar:
    st.header("Analytics Modules")

    st.markdown("""
    - Vehicle Detection
    - Vehicle Tracking
    - Vehicle Counting
    - Entry / Exit Monitoring
    - Parking Occupancy
    - Model Evaluation
    """)

    st.divider()

    st.markdown("**Dataset:** UA-DETRAC")
    st.markdown("**Sequences:** 6")
    st.markdown("**Frames:** 4,421")

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()


if "messages" not in st.session_state:
    st.session_state.messages = []


suggestions = [
    "How many vehicles were counted?",
    "Show tracking statistics.",
    "Which sequence had the highest vehicle count?",
    "What are the entry and exit statistics?",
    "Compare car and bus detection performance.",
    "What is the overall mAP?"
]

with st.expander("Example questions", expanded=True):
    for question in suggestions:
        if st.button(question, key=question, use_container_width=True):
            st.session_state.pending_question = question


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


prompt = st.chat_input("Ask a traffic analytics question...")

if "pending_question" in st.session_state:
    prompt = st.session_state.pop("pending_question")

if prompt:
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing traffic data..."):
            answer = respond(prompt)

        st.markdown(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
