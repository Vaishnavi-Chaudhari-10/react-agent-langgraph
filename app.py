"""
ReAct Agent Dashboard
LangGraph + Groq + Streamlit

Run with:  python -m streamlit run app.py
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

load_dotenv()

MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]

SYSTEM_PROMPT = (
    "You are a helpful assistant. "
    "For ANY arithmetic, always use the calculator tool instead of "
    "calculating in your head. For normal chat, answer directly."
)

EXAMPLES = [
    "What is (125 * 8) + 342 / 6?",
    "What is 15% of 2480, then add 99?",
    "Calculate 2 ** 10 - 24",
    "Who are you and what can you do?",
]


# ---------------------------------------------------------------------------
# 1. TOOL: calculator (safe, no eval)
# ---------------------------------------------------------------------------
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
# 2. STATE
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ---------------------------------------------------------------------------
# 3. GRAPH
# ---------------------------------------------------------------------------
def build_graph(api_key: str, model_name: str, temperature: float):
    llm = ChatGroq(model=model_name, api_key=api_key, temperature=temperature)
    llm_with_tools = llm.bind_tools(tools)  # tool binding

    def chatbot(state: AgentState):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        return {"messages": [llm_with_tools.invoke(messages)]}

    def should_continue(state: AgentState):
        last_message = state["messages"][-1]
        if last_message.tool_calls:
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("chatbot", chatbot)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "chatbot")
    graph.add_conditional_edges("chatbot", should_continue, ["tools", END])
    graph.add_edge("tools", "chatbot")  # the ReAct loop
    return graph.compile()


# cached per (key, model, temperature) so changing settings rebuilds the graph
@st.cache_resource
def get_graph(api_key: str, model_name: str, temperature: float):
    return build_graph(api_key, model_name, temperature)


# ---------------------------------------------------------------------------
# 4. HELPER FUNCTIONS FOR THE UI
# ---------------------------------------------------------------------------
def queue_prompt(text: str):
    """Called when an example button is clicked."""
    st.session_state.queued = text


def count_tool_calls(messages):
    return sum(len(m.tool_calls) for m in messages if isinstance(m, AIMessage))


def chat_as_text(messages):
    """Turn the chat into plain text for the download button."""
    lines = []
    for m in messages:
        if isinstance(m, HumanMessage):
            lines.append(f"You: {m.content}")
        elif isinstance(m, AIMessage):
            for call in m.tool_calls:
                lines.append(f"[Tool call] {call['name']} {call['args']}")
            if m.content:
                lines.append(f"Agent: {m.content}")
        elif isinstance(m, ToolMessage):
            lines.append(f"[Tool result] {m.content}")
    return "\n".join(lines)


def show_messages(messages, show_steps: bool):
    # map each tool call id to its result so we can show them together
    results = {
        m.tool_call_id: m.content for m in messages if isinstance(m, ToolMessage)
    }
    for msg in messages:
        if isinstance(msg, HumanMessage):
            with st.chat_message("user", avatar="🧑‍💻"):
                st.write(msg.content)

        elif isinstance(msg, AIMessage):
            has_steps = show_steps and len(msg.tool_calls) > 0
            if not msg.content and not has_steps:
                continue  # nothing to draw
            with st.chat_message("assistant", avatar="🤖"):
                if has_steps:
                    for call in msg.tool_calls:
                        with st.expander(f"🔧 Tool used: {call['name']}"):
                            st.caption("Input the model sent to the tool:")
                            st.code(call["args"].get("expression", str(call["args"])))
                            st.caption("Result returned by the tool:")
                            st.code(results.get(call["id"], "(no result)"))
                if msg.content:
                    st.write(msg.content)


GRAPH_DOT = """
digraph G {
    rankdir=LR;
    node [fontname="Helvetica", fontsize=12];
    START [shape=circle, style=filled, fillcolor="#bbf7d0"];
    chatbot [shape=box, style="rounded,filled", fillcolor="#bfdbfe", label="chatbot\\n(LLM + bound tools)"];
    tools [shape=box, style="rounded,filled", fillcolor="#fde68a", label="tools\\n(calculator)"];
    END [shape=doublecircle, style=filled, fillcolor="#fecaca"];
    START -> chatbot;
    chatbot -> tools [label=" has tool_calls "];
    tools -> chatbot [label=" result "];
    chatbot -> END [label=" final answer "];
}
"""


# ---------------------------------------------------------------------------
# 5. PAGE SETUP + SIDEBAR
# ---------------------------------------------------------------------------
st.set_page_config(page_title="ReAct Agent Dashboard", page_icon="🤖", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "queued" not in st.session_state:
    st.session_state.queued = None
if "error" not in st.session_state:
    st.session_state.error = None

with st.sidebar:
    st.title("⚙️ Settings")
    api_key = os.getenv("GROQ_API_KEY") or st.text_input(
        "Groq API key", type="password"
    )
    model_name = st.selectbox("Model", MODELS)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)
    show_steps = st.toggle("Show tool steps", value=True)
    st.divider()

st.title("🤖 ReAct Agent Dashboard")
st.caption("LangGraph agent with a calculator tool. The model decides when to call it.")

if not api_key:
    st.info("👈 Add your Groq API key in the sidebar (or in the .env file) to start.")
    st.stop()

# ---------------------------------------------------------------------------
# 6. RUN THE AGENT (before drawing, so the screen shows the newest messages)
# ---------------------------------------------------------------------------
typed = st.chat_input("Ask something, e.g. What is (125 * 8) + 342 / 6 ?")
prompt = st.session_state.queued or typed
st.session_state.queued = None

if prompt:
    st.session_state.error = None
    history = st.session_state.messages + [HumanMessage(content=prompt)]
    try:
        graph = get_graph(api_key, model_name, temperature)
        with st.spinner("Agent is thinking..."):
            result = graph.invoke({"messages": history})
        st.session_state.messages = result["messages"]
    except Exception as e:
        st.session_state.error = str(e)

messages = st.session_state.messages

# ---------------------------------------------------------------------------
# 7. SIDEBAR STATS (drawn after the agent ran, so numbers are fresh)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.subheader("📊 Session stats")
    c1, c2 = st.columns(2)
    c1.metric("Messages", len(messages))
    c2.metric("Tool calls", count_tool_calls(messages))

    if messages:
        st.download_button(
            "⬇️ Download chat",
            data=chat_as_text(messages),
            file_name="chat.txt",
            use_container_width=True,
        )
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.error = None
        st.rerun()

# ---------------------------------------------------------------------------
# 8. MAIN AREA: THREE TABS
# ---------------------------------------------------------------------------
tab_chat, tab_how, tab_tool = st.tabs(["💬 Chat", "🧠 How it works", "🧮 Try the tool"])

with tab_chat:
    if not messages:
        st.markdown("#### 👋 Try one of these:")
        cols = st.columns(2)
        for i, example in enumerate(EXAMPLES):
            cols[i % 2].button(
                example,
                key=f"example_{i}",
                on_click=queue_prompt,
                args=(example,),
                use_container_width=True,
            )
    show_messages(messages, show_steps)
    if st.session_state.error:
        st.error(f"Something went wrong: {st.session_state.error}")

with tab_how:
    st.subheader("The ReAct loop")
    st.graphviz_chart(GRAPH_DOT)
    st.markdown(
        """
1. **chatbot** - the LLM reads the conversation and either answers or asks for a tool.
2. **should_continue** - a conditional edge checks the last message:
   if it has `tool_calls` go to **tools**, otherwise go to **END**.
3. **tools** - runs the calculator and adds the result to the message history.
4. The result goes back to **chatbot**, and the loop repeats until the model gives a final answer.

**AgentState** stores the whole message list, and `add_messages` appends new
messages instead of overwriting the old ones.
        """
    )

with tab_tool:
    st.subheader("Test the calculator directly")
    st.caption("This calls the tool without any LLM, which is useful to check that the tool itself works.")
    expr = st.text_input("Expression", value="(25 * 4) + 10 / 2")
    if st.button("Calculate"):
        st.success(f"Result: {calculator.invoke({'expression': expr})}")
