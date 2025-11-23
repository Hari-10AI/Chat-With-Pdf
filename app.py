# import os
# import streamlit as st
# from langchain.document_loaders import PyPDFLoader
# from langchain.embeddings import HuggingFaceEmbeddings
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain import FAISS

# # Set Google API Key
# os.environ["GOOGLE_API_KEY"] = "AIzaSyDZrkcmjvZ9uyCMYCCmJ9SLuUVbDNbzGV8"

# # Function to process multiple PDFs
# def process_multiple_pdfs(pdf_files, query):
#     # Initialize the PDF loader
#     all_pages = []
    
#     # Loop through the list of PDFs and load all pages
#     for pdf_file in pdf_files:
#         loader = PyPDFLoader(pdf_file)
#         pages = loader.load_and_split()
#         all_pages.extend(pages)  # Add pages from each PDF to the list
    
#     # Initialize embeddings
#     embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
#     # Create FAISS index for all pages across multiple PDFs
#     db = FAISS.from_documents(all_pages, embeddings)
    
#     # Perform similarity search across the entire database
#     docs = db.similarity_search(query)

#     # Combine the context of similar documents
#     content = "\n".join([x.page_content for x in docs])  
    
#     # Prepare the prompt
#     qa_prompt = "Use the following pieces of context to answer the user's question. If you don't know the answer, just say that you don't know, don't try to make up an answer.----------------"
#     input_text = qa_prompt + "\nContext:" + content + "\nUser question: " + query   
    
#     # Use Google Generative AI model for answering
#     llm = ChatGoogleGenerativeAI(model="gemini-pro")
#     result = llm.invoke(input_text)
    
#     # Return the generated result
#     return result.content

# # Streamlit UI
# st.title("PDF Question Answering System")

# # File upload (allow multiple files)
# uploaded_files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

# # Input for user query
# query = st.text_input("Enter your question:")

# # Button to trigger processing
# if st.button("Get Answer"):
#     if uploaded_files and query:
#         # Process the uploaded files and query
#         pdf_files = [file for file in uploaded_files]
#         response = process_multiple_pdfs(pdf_files, query)
        
#         # Display the response
#         st.subheader("Answer:")
#         st.write(response)
#     else:
#         st.error("Please upload PDFs and enter a query.")

import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

# Set the API key for Google Generative AI
os.environ["GOOGLE_API_KEY"] = "AIzaSyBSHJVlEs0sgxIOuWYazQqdqew2bmBoY7I"

# Define the Streamlit application
st.title("LLM-Powered PDF Question Answering System")
st.markdown("Upload a PDF and ask questions based on its content.")

# File uploader for the PDF
uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

# Process the PDF if uploaded
if uploaded_file is not None:
    # Save the file temporarily
    with open("uploaded_document.pdf", "wb") as f:
        f.write(uploaded_file.read())
    
    # Load and split the PDF
    loader = PyPDFLoader("uploaded_document.pdf")
    st.info("Processing PDF...")
    pages = loader.load_and_split()
    st.success(f"PDF successfully loaded with {len(pages)} pages.")

    # Generate embeddings and create FAISS index
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = FAISS.from_documents(pages, embeddings)
    st.success("Embeddings generated and FAISS index created.")

    # Input query from the user
    query = st.text_input("Enter your question:")
    
    if query:
        # Perform similarity search
        st.info("Searching for relevant content...")
        docs = db.similarity_search(query)
        
        # Combine context for LLM
        content = "\n".join([x.page_content for x in docs])
        qa_prompt = (
            "Use the following pieces of context to answer the user's question. "
            "If you don't know the answer, just say that you don't know, don't try to make up an answer."
            "----------------"
        )
        input_text = qa_prompt + "\nContext:" + content + "\nUser question: " + query
        
        # Query the LLM
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
        result = llm.invoke(input_text)
        
        # Display the result
        st.success("Response:")
        st.write(result.content)
