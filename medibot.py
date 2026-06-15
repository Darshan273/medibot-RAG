import os
import streamlit as st

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

DB_FAISS_PATH = "vectorstore/db_faiss"

@st.cache_resource
def get_vectorstore():
    embedding_model = HuggingFaceEmbeddings(
        model_name='sentence-transformers/all-MiniLM-L6-v2'
    )
    db = FAISS.load_local(
        DB_FAISS_PATH,
        embedding_model,
        allow_dangerous_deserialization=True
    )
    return db


def set_custom_prompt(custom_prompt_template):
    return PromptTemplate(
        template=custom_prompt_template,
        input_variables=["context", "question"]
    )


@st.cache_resource
def get_llm():
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY is missing from the environment.")

    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.0,
        groq_api_key=groq_api_key,
    )


def generate_answer(user_question):
    custom_prompt_template = """Use the pieces of information provided in the context to answer the user's question.
If the context is not enough, give a fast and practical answer based on your general knowledge.

Context:
{context}

Question:
{question}

Start the answer directly. No small talk.
"""
    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    documents = retriever.invoke(user_question)

    context = "\n\n".join(doc.page_content for doc in documents)
    prompt = set_custom_prompt(custom_prompt_template).format(
        context=context,
        question=user_question,
    )
    response = get_llm().invoke(prompt)
    return response.content if hasattr(response, "content") else str(response)


def main():
    st.title("MediBot!")
    st.subheader("Your Personal Medical Assistant")

    if 'messages' not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        st.chat_message(message['role']).markdown(message['content'])

    prompt = st.chat_input("Pass your prompt here")

    if prompt:
        st.chat_message('user').markdown(prompt)
        st.session_state.messages.append({'role': 'user', 'content': prompt})

        try:
            result = generate_answer(prompt)
            st.chat_message('assistant').markdown(result)
            st.session_state.messages.append({'role': 'assistant', 'content': result})

        except Exception as e:
            st.error(f"Error: {str(e)}")


if __name__ == "__main__":
    main()
