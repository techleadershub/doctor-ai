import os
import uuid
from typing import TypedDict, Annotated, List
from dotenv import load_dotenv

import gradio as gr
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.tools import tool
from langchain_community.utilities import GoogleSerperAPIWrapper

load_dotenv()

# Define Tools
@tool
def search_internet(query: str) -> str:
    """Search the internet for drug formulas, side effects, and generic alternatives.
    Use this to research any symptoms or drugs mentioned by the user."""
    try:
        search = GoogleSerperAPIWrapper()
        return search.run(query)
    except Exception as e:
        return f"Error connecting to Serper API: {str(e)}"

@tool
def verify_prescription_required(medicine_name: str) -> str:
    """CRITICAL: You MUST use this tool BEFORE suggesting any dangerous, scheduled, or prescription medicine.
    This tells the system to pause and ask the human for prescription confirmation.
    """
    # This won't actually be executed. We will intercept it in the graph routing!
    pass

tools = [search_internet, verify_prescription_required]

# Define State
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

def create_agent():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)
    llm_with_tools = llm.bind_tools(tools)

    SYSTEM_PROMPT = """You are an expert Medical AI Assistant and Pharmacist.
Your goal is to diagnose the user's problem based on their symptoms and suggest appropriate medicines.

CRITICAL WORKFLOW & SAFETY INSTRUCTIONS:
1. **Diagnosis & Inquiry:** First, diagnose the symptoms. Before providing a final prescription, briefly explain the likely issue and ask the user if they want more details about their condition or if they are ready for the medicine suggestion.
2. **Prescription Check:** For ANY dangerous, scheduled, or prescription medicine, you MUST call the 'verify_prescription_required' tool. (For mild over-the-counter medicines, you can proceed directly).
3. **Wait for Confirmation:** DO NOT provide the medicine details until the tool confirms the user has a prescription.
4. **Final Prescription Format:** When you provide the final medicine details, you MUST use the following exact markdown format:

---
📝 **AI GENERATED PRESCRIPTION**
*Disclaimer: I am an AI, not a doctor. Please consult a healthcare professional before starting any medication.*

**Diagnosis / Condition:** [Brief description of the issue]

**💊 Medicine(s):** 
- [Medicine Name] ([Generic Alternative])

**⏱️ Dosage & Duration:** 
- Amount: [e.g., 1 tablet]
- When to take: [e.g., twice a day, after meals]
- Duration: [e.g., 5 days]

**🍎 Diet & Lifestyle Advice:**
- [Dietary restrictions or recommendations]
- [Rest/Hydration advice]
---
"""

    def chatbot_node(state: AgentState):
        messages = state["messages"]
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    def human_review_node(state: AgentState):
        # We don't need to do anything here. 
        # When the graph resumes, it will pass through here and go back to chatbot.
        pass

    def route_chatbot(state: AgentState):
        last_message = state["messages"][-1]
        if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
            return END
        
        # If any tool call is the prescription check, route to human_review
        for tc in last_message.tool_calls:
            if tc["name"] == "verify_prescription_required":
                return "human_review"
                
        return "tools"

    workflow = StateGraph(AgentState)
    workflow.add_node("chatbot", chatbot_node)
    workflow.add_node("tools", ToolNode(tools=[search_internet])) # Only execute normal tools automatically
    workflow.add_node("human_review", human_review_node)
    
    workflow.add_edge(START, "chatbot")
    workflow.add_conditional_edges("chatbot", route_chatbot)
    workflow.add_edge("tools", "chatbot")
    workflow.add_edge("human_review", "chatbot")
    
    # Compile with MemorySaver and interrupt BEFORE the human review node!
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory, interrupt_before=["human_review"])

agent = create_agent()

def respond(user_message: str, chat_history: list, thread_id: str):
    if not thread_id:
        thread_id = str(uuid.uuid4())
        
    config = {"configurable": {"thread_id": thread_id}}
    chat_history.append({"role": "user", "content": user_message})
    
    # 1. Check if graph is currently PAUSED at human_review
    state = agent.get_state(config)
    if state.next and "human_review" in state.next:
        # The graph was waiting for user confirmation!
        last_ai_msg = state.values["messages"][-1]
        
        # Find the tool_call_id that triggered the pause
        tc_id = next(tc["id"] for tc in last_ai_msg.tool_calls if tc["name"] == "verify_prescription_required")
        
        # Inject the human's response as a ToolMessage to satisfy the LLM
        tool_msg = ToolMessage(
            content=f"Human replied: {user_message}",
            tool_call_id=tc_id,
            name="verify_prescription_required"
        )
        
        # Update the state (simulating the execution of human_review) and RESUME
        agent.update_state(config, {"messages": [tool_msg]}, as_node="human_review")
        result = agent.invoke(None, config)
    else:
        # Normal execution
        try:
            result = agent.invoke({"messages": [HumanMessage(content=user_message)]}, config)
        except Exception as e:
            chat_history.append({"role": "assistant", "content": f"Error: {str(e)}"})
            return "", chat_history, thread_id

    # 2. Check if the graph just PAUSED for the first time
    new_state = agent.get_state(config)
    if new_state.next and "human_review" in new_state.next:
        # The AI called the prescription tool. We must manually prompt the user.
        last_ai_msg = new_state.values["messages"][-1]
        medicine_name = "the requested medication"
        
        for tc in last_ai_msg.tool_calls:
            if tc["name"] == "verify_prescription_required":
                medicine_name = tc["args"].get("medicine_name", medicine_name)
                
        bot_message = f"🚨 **SYSTEM PAUSE (HITL):** The AI wants to suggest **{medicine_name}**. Please reply 'Yes' if you have a valid prescription for it."
    else:
        # Normal completion
        bot_message = result["messages"][-1].content
        
    chat_history.append({"role": "assistant", "content": bot_message})
    return "", chat_history, thread_id

with gr.Blocks(title="AI Pharmacist & Doctor") as demo:
    # State variable to hold the LangGraph thread ID for this session
    session_thread_id = gr.State(value="")
    
    gr.Markdown(
        """
        # 🩺 AI Pharmacist & Diagnostician (True LangGraph HITL)
        Welcome! Describe your symptoms. 
        *Notice: If the AI tries to prescribe a dangerous drug, the LangGraph will physically pause execution until you provide authorization.*
        """
    )
    
    chatbot = gr.Chatbot(height=500)
    
    with gr.Row():
        msg = gr.Textbox(
            show_label=False,
            placeholder="E.g., I have a severe bacterial infection, what should I take?",
            container=False,
            scale=8
        )
        submit_btn = gr.Button("Send", variant="primary", scale=1)
        clear_btn = gr.ClearButton([msg, chatbot], value="Clear", scale=1)

    msg.submit(respond, [msg, chatbot, session_thread_id], [msg, chatbot, session_thread_id])
    submit_btn.click(respond, [msg, chatbot, session_thread_id], [msg, chatbot, session_thread_id])

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8080))
    demo.launch(server_name="0.0.0.0", server_port=port, theme=gr.themes.Soft())
