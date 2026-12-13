from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()

DB_PATH = Path("db")

prompt_template = """
Responda a pergunta do usuário:
{question}
 com base nessas informações:
{knowledge_base}

 Se você não encontrar a resposta para a pergunta do usuário nessas informações, responda que não consegue responder.
 """


def ask_question():
    question = input("Escreva sua pergunta: ")

    db = Chroma(
        persist_directory=DB_PATH,
        embedding_function=GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001"
        ),
    )

    results = db.similarity_search_with_relevance_scores(question, k=3)
    if len(results) == 0 or results[0][1] < 0.5:
        print("Não conseguiu encontrar informações relevantes na base")
        return

    result_texts = []
    for result in results:
        result_texts.append(result[0].page_content)

    knowledge_base = "\n\n----\n\n".join(result_texts)
    prompt = ChatPromptTemplate.from_template(prompt_template).invoke(
        {"question": question, "knowledge_base": knowledge_base}
    )

    model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    print(model.invoke(prompt).content[0]["text"])


ask_question()
