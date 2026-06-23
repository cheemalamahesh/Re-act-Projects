import os
import json
import streamlit as st
import requests
from dotenv import load_dotenv
from openai import OpenAI

# -----------------------------------------------------------------------------
# 1. Page Configuration & Setup
# -----------------------------------------------------------------------------
st.set_page_config(page_title="ReAct Multi-Task Agent", page_icon="🤖", layout="centered")
st.title("🤖 ReAct Multi-Task Agent")
st.caption("An interactive agent leveraging the Start, Plan, Action, Observe loop.")

load_dotenv()

# Initialize OpenAI client pointing to Groq
if "client" not in st.session_state:
    st.session_state.client = OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1"
    )

# -----------------------------------------------------------------------------
# 2. Tool Definitions
# -----------------------------------------------------------------------------
def get_weather(city: str):
    url = f"https://wttr.in/{city}?format=%C+%t"
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            return f"The weather in {city} is {response.text.strip()}."
    except Exception:
        pass
    return "Something went wrong fetching the weather."

def run_command(cmd: str):
    # Safe fallback if you don't want to run hazardous terminal commands on your local PC
    # return os.system(cmd)
    return "Command execution simulated or blocked for security."

def get_stock_price(ticker: str):
    try:
        api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
        url = "https://www.alphavantage.co/query"
        params = {
            "function": "GLOBAL_QUOTE",
            "symbol": ticker.upper(),
            "apikey": api_key
        }
        response = requests.get(url, params=params, timeout=10)
        data = response.json()
        quote = data.get("Global Quote", {})

        if not quote:
            return f"Could not fetch price for {ticker.upper()}. Check the ticker symbol or API key configuration."

        price = float(quote.get("05. price", 0))
        change = quote.get("09. change", "0")
        change_pct = quote.get("10. change percent", "0%")

        return f"The current price of {ticker.upper()} is ${price:.2f} | Change: {change} ({change_pct})"

    except requests.exceptions.ConnectTimeout:
        return "Stock service timed out. Check your internet connection."
    except Exception as e:
        return f"Error fetching stock data: {str(e)}"

available_tools = {
    "get_weather": get_weather,
    "run_command": run_command,
    "get_stock_price": get_stock_price,
}

SYSTEM_PROMPT = """
    You are a helpful AI Assistant who is specialized in resolving user queries.
    You work on start, plan, action, observe mode.

    For the given user query and available tools, plan the step by step execution, based on the planning,
    select the relevant tool from the available tools. Based on the tool selection you perform an action to call the tool.

    Wait for the observation and based on the observation from the tool call resolve the user query.

    Rules:
    - Follow the Output JSON Format.
    - Always perform one step at a time and wait for next input
    - Carefully analyse the user query
    - Don't do all steps at once, go one by one, step by step

    Output JSON Format:
    {
        "step": "string",
        "content": "string",
        "function": "The name of function if the step is action",
        "input": "The input parameter for the function"
    }

    Available Tools:
    - "get_weather": Takes a city name as input and returns the current weather for the city
    - "run_command": Takes a Linux command as a string, executes it, and returns the output
    - "get_stock_price": Takes a stock ticker symbol (e.g. AAPL, TSLA, INFY.NS) and returns the current price

    Example:
    User Query: What is the stock price of Apple?
    Output: { "step": "plan", "content": "The user wants the current stock price of Apple" }
    Output: { "step": "plan", "content": "I should call get_stock_price with ticker AAPL" }
    Output: { "step": "action", "function": "get_stock_price", "input": "AAPL" }
    Output: { "step": "observe", "output": "The current price of AAPL is 189.34 USD" }
    Output: { "step": "output", "content": "Apple (AAPL) is currently trading at $189.34." }
"""

# -----------------------------------------------------------------------------
# 3. Session State & Chat History Management
# -----------------------------------------------------------------------------
# UI-facing visual history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Raw data history fed back into the LLM context
if "llm_messages" not in st.session_state:
    st.session_state.llm_messages = [{"role": "system", "content": SYSTEM_PROMPT}]

# Display past messages
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# -----------------------------------------------------------------------------
# 4. Agent Execution Loop
# -----------------------------------------------------------------------------
if user_query := st.chat_input("Ask me about the weather or stock prices..."):
    
    # Render user message
    st.chat_message("user").markdown(user_query)
    st.session_state.chat_history.append({"role": "user", "content": user_query})
    st.session_state.llm_messages.append({"role": "user", "content": user_query})

    # Start the ReAct internal loop
    with st.chat_message("assistant"):
        # Setup containers to dynamically update thoughts and status live
        status_placeholder = st.status("🧠 Agent is thinking...", expanded=True)
        
        while True:
            response = st.session_state.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                response_format={"type": "json_object"},
                messages=st.session_state.llm_messages
            )

            response_content = response.choices[0].message.content
            st.session_state.llm_messages.append({"role": "assistant", "content": response_content})
            
            try:
                parsed_response = json.loads(response_content)
            except json.JSONDecodeError:
                status_placeholder.update(label="💥 JSON Error encountered", state="error")
                st.error("Agent failed to respond in standard JSON format.")
                break

            step = parsed_response.get("step")

            if step == "plan":
                # Display the agent's thought process inside the status container
                status_placeholder.write(f"💭 **Thought:** {parsed_response.get('content')}")
                continue

            elif step == "action":
                tool_name = parsed_response.get("function")
                tool_input = parsed_response.get("input")
                status_placeholder.write(f"🛠️ **Calling Tool:** `{tool_name}` with input `{tool_input}`")

                if tool_name in available_tools:
                    tool_output = available_tools[tool_name](tool_input)
                    status_placeholder.write(f"📊 **Observation:** {tool_output}")
                    
                    # Feed the observation back into the LLM loop
                    observation_payload = {"step": "observe", "output": tool_output}
                    st.session_state.llm_messages.append({
                        "role": "user", 
                        "content": json.dumps(observation_payload)
                    })
                    continue
                else:
                    status_placeholder.write(f"❌ **Tool `{tool_name}` not found.**")
                    break

            elif step == "output":
                # Close/complete the status container smoothly
                status_placeholder.update(label="✅ Tasks completed!", state="complete", expanded=False)
                
                # Render final response to the user
                final_output = parsed_response.get("content")
                st.markdown(final_output)
                
                # Save to visual history
                st.session_state.chat_history.append({"role": "assistant", "content": final_output})
                break