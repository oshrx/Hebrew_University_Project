import os
from bidi.algorithm import get_display
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def rtl(text):
    return get_display(text)

def load_system_prompt():
    path = os.path.join('01_Data', 'prompt_assets', 'system_prompt.txt')
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()

def format_docs(docs):
    return "\n".join(doc.page_content for doc in docs)

def run_chat():
    embeddings = OllamaEmbeddings(model="mxbai-embed-large")
    print(rtl("טוען זיכרונות..."))
    vector_db = FAISS.load_local("brain/index", embeddings, allow_dangerous_deserialization=True)
    retriever = vector_db.as_retriever(search_kwargs={"k": 5})

    llm = ChatOllama(model="llama3", temperature=0.7)

    system_message = load_system_prompt()
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_message + "\n\nהנה כמה זיכרונות מהשיחות שלכם בעבר שיעזרו לך לענות:\n{context}"),
        ("human", "{question}"),
    ])

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print(rtl("\n--- הבוט מוכן! (כתוב 'exit' כדי לצאת) ---"))
    while True:
        user_input = input(rtl("אושר: "))
        if user_input.lower() == "exit":
            break
        response = chain.invoke(user_input)
        print(rtl(f"אורי: {response}"))

if __name__ == "__main__":
    run_chat()
