"""
ReAct-style agent with tool binding and conditional routing
LangGraph + Groq (Llama 3.1) + Streamlit


"""

import ast
import operator
import os
from typing import Annotated, TypedDict

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# Read GROQ_API_KEY from the .env file (if it exists)
load_dotenv()


MODEL_NAME = "openai/gpt-oss-20b"  # Groq-hosted Llama 3.1

SYSTEM_PROMPT = (
    "You are a helpful assistant. "
    "For ANY arithmetic, always use the calculator tool instead of "
    "calculating in your head. For normal chat, answer directly."
)


# ---------------------------------------------------------------------------
# 1. TOOL: calculator
# ---------------------------------------------------------------------------
# We evaluate math safely with Python's `ast` module instead of eval(),
# because eval() on model-written text can run dangerous code.

ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node):
    """Recursively evaluate a parsed math expression."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_OPERATORS:
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return ALLOWED_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_OPERATORS:
        return ALLOWED_OPERATORS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported expression")


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression and return the result.
    Supports + - * / // % ** and parentheses.
    Example input: '(25 * 4) + 10 / 2'
    """
    try:
        tree = ast.parse(expression, mode="eval")
        return str(_safe_eval(tree.body))
    except Exception as e:
        return f"Error: {e}"


tools = [calculator]


# ---------------------------------------------------------------------------
# 2. STATE: keeps the whole message history
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    # add_messages = "append new messages to the list" (don't overwrite)
    messages: Annotated[list[BaseMessage], add_messages]


# ---------------------------------------------------------------------------
# 3. GRAPH: chatbot node, tool node, conditional routing
# ---------------------------------------------------------------------------
def build_graph(api_key: str):
    llm = ChatGroq(model=MODEL_NAME, api_key=api_key, temperature=0)

    # TOOL BINDING: tells the model which tools it is allowed to call
    llm_with_tools = llm.bind_tools(tools)

    # Node 1: the LLM "thinks" and either answers or asks for a tool
    def chatbot(state: AgentState):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    # Node 2: runs the tool the LLM asked for (prebuilt by LangGraph)
    tool_node = ToolNode(tools)

    # CONDITIONAL EDGE: decides where to go after the chatbot node
    def should_continue(state: AgentState):
        last_message = state["messages"][-1]
        if last_message.tool_calls:  # the LLM wants a tool
            return "tools"
        return END  # the LLM gave a final answer

    graph = StateGraph(AgentState)
    graph.add_node("chatbot", chatbot)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "chatbot")
    graph.add_conditional_edges("chatbot", should_continue, ["tools", END])
    graph.add_edge("tools", "chatbot")  # the ReAct loop: tools -> chatbot

    return graph.compile()


@st.cache_resource
def get_graph(api_key: str):
    # cached so the graph is not rebuilt on every Streamlit rerun
    return build_graph(api_key)


# ---------------------------------------------------------------------------
# 4. STREAMLIT UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="ReAct Agent", page_icon="🤖")
st.title("🤖 ReAct Agent (LangGraph + Groq)")
st.caption("Ask normal questions or math problems. The agent decides when to use the calculator.")

# Sidebar: API key
with st.sidebar:
    st.header("Settings")
    api_key = os.getenv("GROQ_API_KEY") or st.text_input(
        "Groq API key", type="password"
    )
    st.write(f"Model: `{MODEL_NAME}`")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

if not api_key:
    st.info("Add your Groq API key in the sidebar (or in the .env file) to start.")
    st.stop()

# Keep the conversation across Streamlit reruns
if "messages" not in st.session_state:
    st.session_state.messages = []


def show_messages(messages):
    """Draw every message on screen."""
    for msg in messages:
        if isinstance(msg, HumanMessage):
            with st.chat_message("user"):
                st.write(msg.content)

        elif isinstance(msg, AIMessage):
            # The AI asked for a tool -> show the tool call
            for call in msg.tool_calls:
                with st.chat_message("assistant"):
                    st.markdown(f"🔧 **Tool call:** `{call['name']}({call['args']})`")
            # The AI gave text -> show it
            if msg.content:
                with st.chat_message("assistant"):
                    st.write(msg.content)

        elif isinstance(msg, ToolMessage):
            with st.chat_message("assistant"):
                st.markdown(f"📥 **Tool result:** `{msg.content}`")


show_messages(st.session_state.messages)

user_input = st.chat_input("Ask something, e.g. What is (125 * 8) + 342 / 6 ?")

if user_input:
    # 1. add the user's message to history
    st.session_state.messages.append(HumanMessage(content=user_input))
    with st.chat_message("user"):
        st.write(user_input)

    # 2. run the graph with the full history
    try:
        graph = get_graph(api_key)
        with st.spinner("Thinking..."):
            result = graph.invoke({"messages": st.session_state.messages})

        # 3. the result contains old + new messages; show only the new ones
        old_count = len(st.session_state.messages)
        new_messages = result["messages"][old_count:]
        st.session_state.messages = result["messages"]
        show_messages(new_messages)

    except Exception as e:
        st.error(f"Something went wrong: {e}")
