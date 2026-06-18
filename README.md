# Play with LangChain (v1+) & Groq Integration

This repository contains exploration, notes, and implementations for building applications with **LangChain (v1+)** and **Groq** APIs. It covers setting up the development environment, model integration, custom tool definitions, agent building, and streaming outputs.

---

## 🛠️ Project Setup & Dependencies

The project is structured with Python (>= 3.14) and uses `pyproject.toml` and `requirements.txt` to manage dependencies.

### Dependencies Overview
* **`langchain` (v1+)**: Core orchestration framework for LLM-powered applications.
* **`langchain-community`**: Community-led integrations (e.g., chat models, vector stores).
* **`langchain-groq`**: Optimized integration for high-performance inference with Groq.
* **`langchain-openai` & `langchain-google-genai`**: SDK integrations for OpenAI and Google Gemini models.
* **`python-dotenv`**: Managing local environment variables securely.
* **`ipykernel`**: Running and executing interactive Jupyter Notebooks (`.ipynb`).

---

## 📓 Notebook Walkthroughs

The core exploration is documented in the notebooks within the `updatedLangChain/` directory:

### 1. `1-langchainIntro.ipynb` — LangChain Agents & Tools
This notebook focuses on the new unified LangChain agentic workflow:
* **Environment Verification**: Verifies that the `.env` file loads successfully and validates the `GROQ_API_KEY`.
* **Tool Definition**:
  Demonstrates how to define custom tools using LangChain's `@tool` decorator. For example, a `get_weather` tool:
  ```python
  from langchain_core.tools import tool

  @tool
  def get_weather(city: str) -> str:
      """Get the weather of a city"""
      return f"The weather in {city} is sunny"
  ```
* **Agent Creation & Invocation**:
  Uses the new agent-builder API (`create_agent` from `langchain.agents`) to create an autonomous agent with the specified model (`llama-3.3-70b-versatile`) and tools, then invokes it with:
  ```python
  from langchain.agents import create_agent
  from langchain_groq import ChatGroq

  llm = ChatGroq(model="llama-3.3-70b-versatile")
  agent = create_agent(
      model=llm,
      tools=[get_weather],
      system_prompt="You are a helpful agent"
  )

  response = agent.invoke({"messages": [{"role": "user", "content": "What is the weather in Delhi?"}]})
  ```
  This creates a LangGraph-compiled state graph under the hood to handle tool-calling loops automatically.

---

### 2. `2-modelIntegration.ipynb` — Groq Models & Advanced Features
This notebook demonstrates different ways to interface with Groq LLMs and handle streaming responses:
* **Direct Groq client**: Lists available models via the raw Python `groq` SDK:
  ```python
  from groq import Groq
  client = Groq()
  models = client.models.list()
  for model in models.data:
      print(model.id)
  ```
* **LangChain Integration (`ChatGroq`)**: Initializing and invoking a ChatGroq model directly.
* **Dynamic Chat Model Initialization (`init_chat_model`)**:
  Demonstrates using LangChain's unified initialization interface to dynamically load models without explicitly importing the provider's class:
  ```python
  from langchain.chat_models import init_chat_model
  model = init_chat_model("groq:qwen/qwen3-32b")
  ```
* **Output Streaming**:
  Demonstrates token streaming to handle real-time rendering of generated content, which is useful for longer responses:
  ```python
  for chunk in model.stream("Write me a 200 word para on AI"):
      print(chunk.text, end="", flush=True)
  ```

---

## 🚀 Getting Started

1. **Clone the workspace** and navigate to the project directory.
2. **Create and activate a virtual environment**:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Configure environment variables**:
   Create a `.env` file in the root directory and add your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```
5. **Run the notebooks**: Launch Jupyter Lab/Notebook or use VS Code's interactive window to execute the notebooks inside `updatedLangChain/`.
