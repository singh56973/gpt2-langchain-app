import streamlit as st
import os
import time
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
import torch

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="TinyLlama AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .main-title {
        font-family: 'Space Mono', monospace;
        font-size: 2.4rem;
        font-weight: 700;
        color: #0f172a;
        letter-spacing: -1px;
        margin-bottom: 0;
    }

    .subtitle {
        font-size: 1rem;
        color: #64748b;
        margin-top: 4px;
        margin-bottom: 2rem;
    }

    .section-header {
        font-family: 'Space Mono', monospace;
        font-size: 0.85rem;
        font-weight: 700;
        color: #334155;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 6px;
        margin-bottom: 16px;
    }

    .response-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #6366f1;
        border-radius: 8px;
        padding: 16px 20px;
        font-size: 0.97rem;
        line-height: 1.7;
        color: #1e293b;
        white-space: pre-wrap;
        margin-top: 12px;
    }

    .chat-user {
        background: #ede9fe;
        border-radius: 12px 12px 4px 12px;
        padding: 10px 16px;
        margin: 6px 0;
        font-size: 0.95rem;
        color: #3730a3;
        text-align: right;
    }

    .chat-bot {
        background: #f1f5f9;
        border-radius: 12px 12px 12px 4px;
        padding: 10px 16px;
        margin: 6px 0;
        font-size: 0.95rem;
        color: #1e293b;
    }

    .temp-card {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 12px;
        font-size: 0.92rem;
    }

    .temp-label {
        font-family: 'Space Mono', monospace;
        font-size: 0.78rem;
        font-weight: 700;
        margin-bottom: 6px;
    }

    .metric-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 12px 16px;
        text-align: center;
    }

    .stButton > button {
        background: #6366f1;
        color: white;
        border: none;
        border-radius: 8px;
        font-family: 'DM Sans', sans-serif;
        font-weight: 600;
        padding: 8px 24px;
        transition: background 0.2s;
    }

    .stButton > button:hover {
        background: #4f46e5;
        color: white;
    }

    .stTabs [data-baseweb="tab"] {
        font-family: 'DM Sans', sans-serif;
        font-weight: 500;
    }

    div[data-testid="stSidebar"] {
        background: #0f172a;
    }

    div[data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }

    div[data-testid="stSidebar"] .stSlider label,
    div[data-testid="stSidebar"] .stSelectbox label,
    div[data-testid="stSidebar"] .stRadio label {
        color: #94a3b8 !important;
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Load Model (cached so it only loads once)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    hf_token = os.environ.get("HF_TOKEN", "")
    if hf_token:
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

    MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        temperature=0.7,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    return HuggingFacePipeline(pipeline=pipe), tokenizer, model


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🤖 TinyLlama Assistant")
    st.markdown("---")

    st.markdown("**MODEL**")
    st.markdown("`TinyLlama-1.1B-Chat-v1.0` — 1.1B parameters")
    st.markdown("TinyLlama (2024) via HuggingFace")
    st.markdown("---")

    hf_token_input = st.text_input("HuggingFace Token (optional)", type="password",
                                    help="Required for private models. TinyLlama works without it.")
    if hf_token_input:
        os.environ["HF_TOKEN"] = hf_token_input

    st.markdown("---")
    st.markdown("**ABOUT**")
    st.caption("Built with LangChain + HuggingFace Transformers. Demonstrates LLM inference, RAG, memory chains, and temperature tuning.")


# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown('<div class="main-title">TinyLlama AI Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">LangChain · HuggingFace Transformers · Built with TinyLlama-1.1B</div>', unsafe_allow_html=True)

# Load model
with st.spinner("Loading TinyLlama model... (first load may take ~1 minute)"):
    llm, tokenizer, model = load_model()

st.success("Model loaded and ready!", icon="✅")

# ─────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "💬  Direct Q&A",
    "📄  Context-based Q&A (RAG)",
    "🧠  Conversation Memory",
    "🌡️  Temperature Explorer",
])


# ──────────────────────────────
# TAB 1 — Direct Q&A
# ──────────────────────────────
with tab1:
    st.markdown('<div class="section-header">Ask TinyLlama Anything</div>', unsafe_allow_html=True)
    st.caption("Type a question and TinyLlama will generate a response directly.")

    question = st.text_input("Your question", placeholder="e.g. What is machine learning?", key="tab1_q")
    temperature_1 = st.slider("Temperature", 0.1, 1.0, 0.7, 0.05, key="temp1",
                               help="Higher = more creative. Lower = more predictable.")

    if st.button("Generate Answer", key="btn1"):
        if question.strip():
            with st.spinner("Generating..."):
                start = time.time()

                # TinyLlama uses a chat format for best results
                formatted = f"<|system|>You are a helpful AI assistant.</s><|user|>{question}</s><|assistant|>"

                pipe_temp = pipeline(
                    "text-generation", model=model, tokenizer=tokenizer,
                    max_new_tokens=256, temperature=temperature_1,
                    do_sample=True, pad_token_id=tokenizer.eos_token_id
                )
                temp_llm = HuggingFacePipeline(pipeline=pipe_temp)
                raw = temp_llm.invoke(formatted)

                # Extract only the assistant reply
                if "<|assistant|>" in raw:
                    response = raw.split("<|assistant|>")[-1].strip()
                else:
                    response = raw.strip()

                elapsed = time.time() - start

            col1, col2 = st.columns([3, 1])
            with col2:
                st.markdown(f'<div class="metric-box">⏱️ <b>{elapsed:.2f}s</b><br><small>generation time</small></div>', unsafe_allow_html=True)

            st.markdown(f'<div class="response-box">{response}</div>', unsafe_allow_html=True)
        else:
            st.warning("Please enter a question.")


# ──────────────────────────────
# TAB 2 — RAG
# ──────────────────────────────
with tab2:
    st.markdown('<div class="section-header">Context-Based Question Answering (RAG)</div>', unsafe_allow_html=True)
    st.caption("Paste any text as context, then ask a question about it. The model will answer based only on what you provide.")

    default_context = """Gradient descent is an optimization algorithm used in machine learning.
It works by iteratively adjusting model parameters to minimize a loss function.
The learning rate controls how big each step is during the update.
A small learning rate means slow but stable convergence.
A large learning rate can cause the model to overshoot the minimum."""

    context = st.text_area("Context (paste any text here)", value=default_context, height=160, key="rag_ctx")
    rag_question = st.text_input("Question about the context", placeholder="e.g. What does the learning rate control?", key="rag_q")

    if st.button("Ask", key="btn2"):
        if context.strip() and rag_question.strip():
            with st.spinner("Processing..."):
                start = time.time()

                prompt = PromptTemplate(
                    input_variables=["context", "question"],
                    template="""Use only the following context to answer the question. Be concise.

Context: {context}

Question: {question}

Answer:"""
                )
                chain = prompt | llm
                result = chain.invoke({"context": context, "question": rag_question})
                elapsed = time.time() - start

            st.markdown(f"**Response** *(generated in {elapsed:.2f}s)*")
            st.markdown(f'<div class="response-box">{result}</div>', unsafe_allow_html=True)
        else:
            st.warning("Please provide both context and a question.")


# ──────────────────────────────
# TAB 3 — Conversation Memory
# ──────────────────────────────
with tab3:
    st.markdown('<div class="section-header">Conversational Memory</div>', unsafe_allow_html=True)
    st.caption("The model remembers your previous messages within this session.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Render chat history
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-user">👤 {msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-bot">🤖 {msg["content"]}</div>', unsafe_allow_html=True)

    user_input = st.text_input("Your message", placeholder="Continue the conversation...", key="mem_input")
    col_send, col_clear = st.columns([4, 1])

    with col_send:
        if st.button("Send", key="btn3"):
            if user_input.strip():
                with st.spinner("Thinking..."):
                    # Build TinyLlama chat format with history
                    history_text = "<|system|>You are a helpful AI assistant.</s>"
                    for msg in st.session_state.chat_history[-6:]:
                        if msg["role"] == "user":
                            history_text += f"<|user|>{msg['content']}</s>"
                        else:
                            history_text += f"<|assistant|>{msg['content']}</s>"
                    history_text += f"<|user|>{user_input}</s><|assistant|>"

                    response = llm.invoke(history_text)

                    # Extract only the new reply
                    if "<|assistant|>" in response:
                        reply = response.split("<|assistant|>")[-1].strip()
                    else:
                        reply = response.strip()

                st.session_state.chat_history.append({"role": "user", "content": user_input})
                st.session_state.chat_history.append({"role": "bot", "content": reply})
                st.rerun()

    with col_clear:
        if st.button("Clear", key="clear_mem"):
            st.session_state.chat_history = []
            st.rerun()


# ──────────────────────────────
# TAB 4 — Temperature Explorer
# ──────────────────────────────
with tab4:
    st.markdown('<div class="section-header">Temperature Explorer</div>', unsafe_allow_html=True)
    st.caption("Run the same question at three temperature levels and compare how creativity changes the output.")

    temp_q = st.text_input("Question to compare", value="What is overfitting in machine learning?", key="temp_q")
    temp_values = st.multiselect("Temperature values to test", [0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
                                  default=[0.1, 0.5, 0.9])

    color_map = {0.1: "#3b82f6", 0.3: "#06b6d4", 0.5: "#10b981", 0.7: "#f59e0b", 0.9: "#ef4444", 1.0: "#8b5cf6"}
    label_map = {0.1: "Very predictable", 0.3: "Mostly safe", 0.5: "Balanced",
                  0.7: "Creative", 0.9: "Very creative", 1.0: "Maximum chaos"}

    if st.button("Run Comparison", key="btn4"):
        if temp_q.strip() and temp_values:
            cols = st.columns(len(temp_values))
            for i, temp in enumerate(sorted(temp_values)):
                with cols[i]:
                    with st.spinner(f"temp={temp}..."):
                        formatted_q = f"<|system|>You are a helpful AI assistant.</s><|user|>{temp_q}</s><|assistant|>"
                        p = pipeline("text-generation", model=model, tokenizer=tokenizer,
                                     max_new_tokens=80, temperature=temp,
                                     do_sample=True, pad_token_id=tokenizer.eos_token_id)
                        raw = p(formatted_q)[0]["generated_text"]
                        if "<|assistant|>" in raw:
                            result = raw.split("<|assistant|>")[-1].strip()
                        else:
                            result = raw.strip()

                    color = color_map.get(temp, "#6366f1")
                    label = label_map.get(temp, "")
                    st.markdown(f"""
                    <div class="temp-card" style="border-top: 4px solid {color}">
                        <div class="temp-label" style="color:{color}">🌡️ Temp = {temp} — {label}</div>
                        <div style="font-size:0.88rem;color:#475569;line-height:1.6">{result}</div>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.warning("Please enter a question and select at least one temperature.")
