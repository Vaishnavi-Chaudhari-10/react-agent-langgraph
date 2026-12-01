
# ReAct Agent with LangGraph

A conversational AI agent built with **LangGraph**, **Groq**, and **Streamlit**. It answers user questions and can use a calculator tool to solve arithmetic expressions.

## Features
- ReAct (Reasoning and Acting) agent workflow
- Calculator tool for arithmetic operations
- Groq-powered language model
- Interactive Streamlit chat interface
- Option to view tool calls and results

## How It Works
The agent receives a user query and decides whether to answer directly or call the calculator. LangGraph manages the workflow between the chatbot and tool until a final response is generated.

## Setup

Clone the repository and install the dependencies:

```bash
git clone https://github.com/Vaishnavi-Chaudhari-10/react-agent-langgraph.git
cd react-agent-langgraph
pip install -r requirements.txt
```

Create a `.env` file and add your Groq API key:

```env
GROQ_API_KEY=your_api_key_here
```

## Run the App

```bash
streamlit run app.py
```


