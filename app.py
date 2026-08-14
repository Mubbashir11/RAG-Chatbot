from flask import Flask, render_template, request, jsonify
from PyPDF2 import PdfReader
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.llms import OpenAI
from dotenv import load_dotenv
import os
load_dotenv()
# Set the API key securely
api_key = os.getenv("OPENAI_API_KEY")
if api_key is None:
    raise ValueError("OPENAI_API_KEY is not set in the environment variables.")
os.environ["OPENAI_API_KEY"] = api_key

app = Flask(__name__)

# Load and extract text from a PDF file
pdf_reader = PdfReader('VD Web content.pdf')
raw_text = ''.join(page.extract_text() for page in pdf_reader.pages if page.extract_text())

# Split text into chunks suitable for embedding
text_splitter = CharacterTextSplitter(separator="\n", chunk_size=800, chunk_overlap=200)
texts = text_splitter.split_text(raw_text)

# Generate embeddings and create a searchable document store
embeddings = OpenAIEmbeddings()
document_search = FAISS.from_texts(texts, embeddings)

# Load a QA chain
chain = load_qa_chain(OpenAI(), chain_type="stuff")

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/ask', methods=['POST'])
def ask():
    question = request.form['question']
    docs = document_search.similarity_search(question)
    response = chain.run(input_documents=docs, question=question, prompt="Answer the question based on the context.")
    return jsonify({'response': response})

if __name__ == '__main__':
    app.run(debug=True)
