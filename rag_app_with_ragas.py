# !pip install ragas

# !pip install langchain langchain-openai chromadb datasets

# !pip install python-dotenv pypdf langchain-community langchain-classic

# !pip install pypdf

import os

from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.document_loaders import TextLoader

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain

from langchain_core.prompts import ChatPromptTemplate

# load document

loader = PyPDFDirectoryLoader('pdfs')
data = loader.load()

# text splitting

text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 200)
text = text_splitter.split_documents(data)
len(text)



from dotenv import load_dotenv
load_dotenv()

OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
os.environ['OPENAI_API_KEY'] = OPENAI_API_KEY

embeddings = OpenAIEmbeddings(api_key= OPENAI_API_KEY)

# create chromadb vectorstore

vectorstore = Chroma.from_documents(
    documents= text,
    embedding = embeddings,
    persist_directory='db'
)

# create RAG chain


retriever = vectorstore.as_retriever(search_kwargs={'k':3})


llm = ChatOpenAI(api_key= OPENAI_API_KEY, temperature=0, model='gpt-3.5-turbo-16k')

prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant.
Use ONLY context below to answer.
if answer is not in the context, reply 'I don't know'.

Context:
{context}

Question:
{input}
""")


doc_chain = create_stuff_documents_chain(llm, prompt)
rag = create_retrieval_chain(retriever, doc_chain)

# create response

def create_response(query):
    response = rag.invoke({'input':query})
    answer = response['answer']


    return print(f"Question: {query}\nAnswer: {answer}")

create_response("what is YOLOv9")

"""# Integrating RAGAS

creating test dataset manually
 for RAGAS
"""

# !pip show ragas

# !pip uninstall ragas -y
# !pip install --upgrade ragas

from ragas.testset import TestsetGenerator
from ragas.testset.graph import Node, NodeType, KnowledgeGraph
from datasets import Dataset

eval_questions = [
    {
        "question": "What is the primary function of the heart?",
        "ground_truth": "The heart is a muscle that pumps blood to the head and the rest of the body."
    },
    {
        "question": "How many chambers does the heart have and what are they called?",
        "ground_truth": "The heart has four chambers: two atria (right and left) and two ventricles (right and left)."
    },
    {
        "question": "What is the role of the right ventricle?",
        "ground_truth": "The right ventricle pumps blood to the lungs where the blood picks up oxygen."
    },
    {
        "question": "What happens to blood in the left ventricle?",
        "ground_truth": "The left ventricle pumps oxygen-rich blood through the aortic valve into the aorta and out to the body."
    },
    {
        "question": "What are coronary arteries?",
        "ground_truth": "Coronary arteries supply blood to the heart muscle itself."
    },
    {
        "question": "What is atherosclerosis?",
        "ground_truth": "Atherosclerosis is the buildup of fatty streaks and plaque inside the artery walls that restrict blood flow."
    },
    {
        "question": "What causes a complete blockage of an artery?",
        "ground_truth": "A complete blockage can occur due to plaque buildup, blood clot formation on plaque, or plaque rupture leading to a larger clot."
    },
    {
        "question": "What is ischemia?",
        "ground_truth": "Ischemia occurs when the heart muscle does not receive enough oxygen due to reduced or blocked blood flow."
    },
    {
        "question": "What are common symptoms of a heart attack?",
        "ground_truth": "Symptoms include chest pressure or pain, nausea, shortness of breath, sweating, and pain extending to the arm, neck, or jaw."
    },
    {
        "question": "Why is diabetes a major risk factor for heart disease?",
        "ground_truth": "Diabetes prevents sugar from entering cells, leading to high blood sugar levels and significantly increasing cardiovascular disease risk."
    },
    {
        "question": "What is metabolic syndrome?",
        "ground_truth": "Metabolic syndrome is diagnosed when a person has at least three conditions such as large waistline, high triglycerides, low HDL, high blood pressure, or high fasting glucose."
    },
    {
        "question": "Why is hypertension called the 'silent killer'?",
        "ground_truth": "Hypertension often has no noticeable symptoms, yet it increases the risk of heart disease and stroke."
    },
    {
        "question": "What lifestyle factors contribute to hypertension?",
        "ground_truth": "Contributing factors include excess salt intake, alcohol consumption, stress, obesity, physical inactivity, and high saturated fat diets."
    },
    {
        "question": "How does smoking harm the cardiovascular system?",
        "ground_truth": "Smoking introduces carbon monoxide, lowers good HDL cholesterol, damages artery linings, and increases blood clot formation."
    },
    {
        "question": "What is the recommended amount of aerobic exercise for adults?",
        "ground_truth": "Adults should exercise aerobically for 20 to 30 minutes a day, five days a week."
    },
    {
        "question": "What are examples of aerobic exercise?",
        "ground_truth": "Examples include walking, jogging, cycling, swimming, rowing, and cross-country skiing."
    },
    {
        "question": "What are monounsaturated fats and why are they recommended?",
        "ground_truth": "Monounsaturated fats are healthy fats found in olive oil, canola oil, nuts, and peanut butter that support heart health."
    },
    {
        "question": "What is angioplasty?",
        "ground_truth": "Angioplasty is a procedure in which a balloon catheter is inserted into a blocked coronary artery and inflated to compress plaque and restore blood flow."
    },
    {
        "question": "What is the purpose of a coronary stent?",
        "ground_truth": "A stent acts as a scaffold to hold open a coronary artery after angioplasty and reduce the risk of re-occlusion."
    },
    {
        "question": "What lifestyle changes are recommended after a heart procedure?",
        "ground_truth": "Patients are advised to quit smoking, take prescribed medications, control diabetes, follow a heart-healthy diet, and begin a regular walking exercise program."
    }
]


test_dataset = Dataset.from_list(eval_questions)

"""# collect RAG outputs for evalution"""

def clean_metadata(doc):
    allowed_keys = ['source', 'page', 'title', 'total_pages']

    doc.metadata = {
        k: doc.metadata[k]
        for k in allowed_keys
        if k in doc.metadata
    }
    return doc

def collect_rag_outputs(qa_chain, dataset):

    data = {
        "question": [],
        "response": [],
        "retrieved_contexts": [],
        "ground_truth": []
    }

    for row in dataset:
        question = row["question"]
        result = qa_chain.invoke({"input": question})

        # Save question & answer
        data["question"].append(question)
        data["response"].append(result["answer"])
        data["ground_truth"].append(row["ground_truth"])

        # Clean documents + extract text
        cleaned_docs = [
            clean_metadata(doc) for doc in result["context"]
        ]

        # RAGAS expects List[str]
        contexts = [doc.page_content for doc in cleaned_docs]

        data["retrieved_contexts"].append(contexts)

    return Dataset.from_dict(data)

# example
rag_eval_dataset = collect_rag_outputs(rag, test_dataset)

"""# run RAGAS evaluation"""

from ragas import evaluate
from ragas.metrics import (faithfulness, answer_relevancy, context_recall, context_precision)

eval_embeddings = OpenAIEmbeddings(model = "text-embedding-3-small")

metrics = [
    faithfulness,   #checks if answer is supported by context
    answer_relevancy,  # Checks if answer is relevent to answer
    context_precision,  # Checks if retrieved context is relevant to the question
    context_recall,     # Checks if retrieved context contains ground_truths
]

result = evaluate(dataset = rag_eval_dataset,
                  metrics = metrics,
                  embeddings = eval_embeddings)

print(result)

ragas_eval_result = result.to_pandas()

ragas_eval_result

