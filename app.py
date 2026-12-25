import streamlit as st
from groq import Groq

import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# --- Title for the Web page ---
st.set_page_config(page_title="My First AI App", page_icon="🤖")
st.title("🤖 Mukul's First LLM App")
st.write("This is my first step into building AI applications.")


user_prompt = st.text_input("Ask the AI anything:")


if st.button("Generate Response"):
    if user_prompt:
        with st.spinner("AI is thinking..."):
            # --- Calling the LLM (using the fast openai/gpt-oss model)
            response = client.chat.completions.create(
                messages=[{"role": "user", "content": user_prompt}],
               model="openai/gpt-oss-120b",
            )
            # --- Displaying Result ---
            st.success(response.choices[0].message.content)
    else:
        st.warning("Please type a question first!")