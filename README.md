# GPT-2 AI Assistant — LangChain + HuggingFace

A Streamlit web application that demonstrates four key LLM concepts using GPT-2,
LangChain, and HuggingFace Transformers.
Access for the App:-
https://gpt2-langchain-app-dcgrkearafh4hmhjxyzzjv.streamlit.app/
---

## Features

| Tab | What it demonstrates |
|-----|----------------------|
| 💬 Direct Q&A | Basic LLM inference with adjustable temperature |
| 📄 Context-based Q&A | Retrieval-Augmented Generation (RAG) using PromptTemplate |
| 🧠 Conversation Memory | Multi-turn chat with ConversationBufferMemory |
| 🌡️ Temperature Explorer | Side-by-side comparison of how temperature changes output |

---

## Project Structure

```
gpt2_langchain_app/
├── app.py               ← Main Streamlit application
├── requirements.txt     ← Python dependencies
├── .env.example         ← Template for environment variables
├── .gitignore
└── README.md
```

---

## Running Locally

### 1. Clone or download this folder

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Set your HuggingFace token
GPT-2 is public and works without a token.
For private models, copy `.env.example` to `.env` and add your token:
```
HF_TOKEN=hf_your_token_here
```

### 4. Run the app
```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`

---

## Deploying to Streamlit Cloud (Free)

1. Push this folder to a GitHub repository
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud)
3. Click **New app** → connect your GitHub repo
4. Set main file path to `app.py`
5. Under **Advanced settings → Secrets**, add:
   ```
   HF_TOKEN = "hf_your_token_here"
   ```
6. Click **Deploy** — your app gets a public URL in ~2 minutes

---

## Tech Stack

- **GPT-2** — 124M parameter language model by OpenAI (via HuggingFace)
- **LangChain** — LLM orchestration framework (chains, memory, prompts)
- **HuggingFace Transformers** — model loading and inference
- **Streamlit** — web app framework

---

## Concepts Covered

- **Tokenization**: Converting text → numbers the model understands
- **Text generation pipeline**: Wrapping a model for easy inference
- **Prompt templates**: Structured inputs with variable slots
- **LangChain chains**: `prompt | llm` composition pattern
- **RAG**: Grounding model answers in provided context
- **Conversation memory**: Stateful multi-turn dialogue
- **Temperature**: Controlling creativity vs. determinism in generation
