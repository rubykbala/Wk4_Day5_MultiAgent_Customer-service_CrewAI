import os

import requests
import streamlit as st
from dotenv import load_dotenv


load_dotenv()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Northstar Customer Support",
    page_icon="💬",
)

st.title("Northstar Cloud Support")
st.caption("Customer support demo powered by a three-agent CrewAI workflow.")

with st.sidebar:
    st.subheader("Customer")
    customer_name = st.text_input("Your name", value="Guest")

    st.markdown(
        """
        **How the support crew works**
        1. Searches the company policy.
        2. Uses web information only if policy evidence is missing.
        3. Logs the interaction.
        """
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        details = message.get("details")
        if details:
            with st.expander("Agent run details"):
                st.write("**Policy agent**")
                st.write(details.get("policy_answer", ""))
                st.write("**Logging agent**")
                st.write(details.get("log_status", ""))

question = st.chat_input("Ask a question about Northstar Cloud")

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("The support agents are working…"):
            try:
                response = requests.post(
                    f"{API_URL}/api/support",
                    json={
                        "customer_name": customer_name.strip() or "Guest",
                        "question": question,
                    },
                    timeout=300,
                )
                response.raise_for_status()
                data = response.json()

                answer = data["answer"]
                st.markdown(answer)

                with st.expander("Agent run details"):
                    st.write("**Policy agent**")
                    st.write(data.get("policy_answer", ""))
                    st.write("**Logging agent**")
                    st.write(data.get("log_status", ""))

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "details": data,
                    }
                )

            except requests.RequestException as error:
                error_message = (
                    f"Could not reach the FastAPI backend at `{API_URL}`. "
                    "Check that its terminal is still running."
                )
                st.error(error_message)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_message}
                )