import fitz  # PyMuPDF
from transformers import GPT2TokenizerFast, AutoModelForCausalLM
import pandas as pd
import openai
from openai import OpenAI
import os

pdf_path = r"C:\Users\Admin\OneDrive\Desktop\vd chatbot\virtual dive web content.pdf"
def read_pdf(pdf_path):
    # Open the PDF file
    with fitz.open(pdf_path) as doc:
        text = ""
        for page in doc:
            text += page.get_text()
    return text

# Use this function to read text from your PDF
pdf_text = read_pdf(pdf_path)
tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained('gpt2')

def split_into_chunks(text, max_length=1024):
    # Tokenize the text and get token ids
    tokens = tokenizer.encode(text)
    
    # Initialize chunks
    chunks = []
    
    # Split tokens into chunks of max_length
    for i in range(0, len(tokens), max_length):
        # Ensure we don't exceed the token list length
        end_index = min(i + max_length, len(tokens))
        chunk = tokens[i:end_index]
        # Convert token ids back to text string
        chunk_text = tokenizer.decode(chunk)
        chunks.append(chunk_text)
    
    return chunks

for chunk in split_into_chunks(pdf_text):
    pdf_chunks= model(chunk)
df = pd.DataFrame(pdf_chunks, columns= ['text'])


from openai import OpenAI
client = OpenAI()

def get_embedding(text, model="text-embedding-ada-002"):
    try:
        response = openai.embeddings.create(input=text, model=model)
        # Adjusted to directly access the embedding if the response object allows
        embedding = response.data[0].embedding
        return embedding
    except Exception as e:
        print(f"An error occurred: {e}")
        return []

df['embedding'] = df['text'].apply(lambda x: get_embedding(x, model='text-embedding-ada-002'))
df.to_csv('embedded_output.csv', index=False)
df.head()