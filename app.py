from flask import Flask, render_template, request, jsonify
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage, HumanMessage
import os

app = Flask(__name__)

embeddings = OllamaEmbeddings(model="mxbai-embed-large")
vector_db = FAISS.load_local("brain/index", embeddings, allow_dangerous_deserialization=True)
retriever = vector_db.as_retriever(search_kwargs={"k": 3})
llm = ChatOllama(model="ori-gpt", temperature=0.65, stop=["אושר:", "\nאושר", "<|eot_id|>"])

PROMPT_PATH = os.path.join('01_Data', 'prompt_assets', 'system_prompt.txt')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    user_input = request.json.get('message')

    try:
        # שליפת דוגמאות דומות מהוואטסאפ
        docs = retriever.invoke(user_input)
        examples = "\n\n".join([doc.page_content for doc in docs])

        with open(PROMPT_PATH, 'r', encoding='utf-8') as f:
            system_message = f.read()

        # בניית הודעה בפורמט שהמודל למד — דוגמאות + שאלה
        combined = f"{examples}\n\nאושר: {user_input}"

        messages = [
            SystemMessage(content=system_message),
            HumanMessage(content=combined)
        ]

        response_obj = llm.invoke(messages)
        response = response_obj.content.strip()

        return jsonify({'response': response})

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'response': "שומע אחי יש איזה באג בקוד"})

if __name__ == '__main__':
    app.run(debug=True)
