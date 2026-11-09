import json
import os

import streamlit as st

st.title("Texas Bird Explorer")
st.markdown("#### Ask your own question")

# vis_agent stops with an error at import time when the key is missing, so check first.
if not os.environ.get("GOOGLE_API_KEY"):
    st.error("The question agent is not available: the GOOGLE_API_KEY environment variable is not set.")
    st.stop()

from vis_agent import VisAgent
from data_commons import load_prepare_datasets


def show_message(message):
    '''
    Show one message of the agent's conversation in the page.
    VisAgent calls this function every time a message is added to the
    conversation, instead of printing it to the terminal.
    '''
    role = message["role"]

    if role == "system":
        st.markdown("**System prompt**")
        st.code(message["content"], language=None, wrap_lines=True, height=150)

    elif role == "user":
        st.markdown(f"**User:** {message['content']}")

    elif role == "assistant":
        if message.get("content"):
            st.markdown(f"**Model:** {message['content']}")
        for call in message.get("tool_calls", []):
            name = call["function"]["name"]
            arguments = json.loads(call["function"]["arguments"] or "{}")
            st.markdown(f"🔧 **Model calls** `{name}`")
            if "chart_code" in arguments:
                st.code(arguments["chart_code"], language="python")   # code is easier to read than JSON
            elif arguments:
                st.json(arguments)

    elif role == "tool":
        st.markdown("↩️ **Tool result**")
        st.json(message["content"], expanded=1)   # show the top level only: some results are long


# Basic instructions to help the user write a good question.
with st.container(border=True):
    st.markdown("**How to ask a good question**")
    st.markdown(
        "An AI agent picks one of the project's datasets, writes a chart that answers your "
        "question, and checks it with a reviewer. The data covers **eBird bird sightings in Texas "
        "from January, May, and October 2024 only**, joined with ZIP code population data. "
        "It can answer questions about:\n"
        "- **Species diversity and population density** by map grid cell\n"
        "- **Species by county**: which birds are more common in a county than statewide\n"
        "- **Timing and area type**: sightings by month (Jan, May, Oct) in rural, suburban, and urban areas\n"
        "- **Geographic spread**: how widely each species is found across Texas\n\n"
        "Ask one question at a time and name birds by their common name. For example:\n"
        "- *Which counties have Blue Jays more often than the rest of Texas?*\n"
        "- *Which birds are found in the most places in Texas?*"
    )
    st.caption("Questions about other states, other years, or topics outside these datasets will be declined.")

# The chat box is pinned to the bottom of the window, so point to it and give it a bold border.
st.info("👇 **Type your question in the box at the bottom of the page** and press Enter.")
st.markdown(
    """
    <style>
    [data-testid="stChatInput"] {
        border: 2px solid #2F6F4E;
        border-radius: 0.75rem;
        background-color: #FFFFFF;
        box-shadow: 0 2px 10px rgba(47, 111, 78, 0.25);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

user_question = st.chat_input("Explored the visualizations and still have questions? Ask them here, one question at a time.")

if user_question:
    st.markdown(f"#### **Question:** {user_question}")

    # Everything the agent logs while it works goes inside this status box.
    with st.status("Working on your question...", expanded=True) as status:
        va = VisAgent(log=show_message)
        resp = va.run(user_question)
        status.update(label="Done. Expand to see how the model used its tools.", state="complete", expanded=False)

    st.space()

    if resp["status"] == "success":
        st.markdown(f"**Dataset used:** `{resp['dataset']}`")

        st.altair_chart(resp["chart_obj"])
        st.space()

        st.markdown(resp["chart_desc"])
        st.space()

        st.markdown("**Code behind this visualization**")
        st.code(resp["chart_code"], language="python")

        with st.expander("View the underlying data"):
            datasets = load_prepare_datasets()
            df = datasets[resp["dataset"]]
            st.dataframe(df, width="stretch")

        caption_text = "Source: This visualization, description, and code were AI generated with Gemini 3.1 Flash Lite."
        st.caption(caption_text)

    else:
        # The agent could not answer: show its explanation where the chart would be.
        st.warning(resp["message"])
