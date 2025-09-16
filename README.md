# AI Medical Clinical Decision Support Assistant (Powered by Mixtral)

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![LangChain](https://img.shields.io/badge/LangChain-informational)
![Streamlit](https://img.shields.io/badge/Streamlit-deployed-orange)
![Ollama](https://img.shields.io/badge/Ollama-local_serving-brightgreen)

An advanced, conversational RAG-based Clinical Decision Support Assistant. This project leverages the powerful Mixtral 8x7B model to provide evidence-based analysis from a knowledge base of core medical textbooks.

---

## 📹 Live Demo

[![Project Demo Video](assets/Thumbnail.png)](https://youtu.be/SjfaK4wAcaQ?si=iW2mbyBJGAQd0-Rx)  
*(Click the image above to watch a video demonstration of the application running on a cloud GPU. Remember to replace the image and link with your own!)*

---

## 📖 Project Overview

This project is an advanced Retrieval-Augmented Generation (RAG) application designed to function as a **Clinical Decision Support System (CDSS)** for qualified healthcare professionals. The primary goal is to create an AI assistant that can act as a "second brain" for clinicians, helping them navigate vast amounts of medical text to formulate differential diagnoses, explore treatment options, and recall subtle clinical details.

The system is built to be **private, secure, and powerful**, running entirely on local or private cloud hardware via Ollama. It uses a highly-engineered prompt to engage in a logical, conversational dialogue, asking clarifying questions when information is insufficient and providing detailed, structured, and cited analyses when enough data is available.

## ✨ Core Features

- **RAG Architecture:** Ingests and processes a library of core medical textbooks in PDF format to create a rich, searchable knowledge base.  
- **Conversational & Proactive UI:** Built with Streamlit, the assistant features a chat-like interface that maintains conversation history and is programmed to proactively ask clarifying questions to build a clinical picture.  
- **Advanced Prompt Engineering:** Utilizes a highly-structured "master prompt" with a "few-shot" example and strict safety guardrails. This ensures the model's responses are professional, structured, accurate, and safe.  
- **High-Performance LLM:** Architected to run large, powerful models like **Mixtral 8x7B** for state-of-the-art reasoning and synthesis capabilities.  
- **Evidence-Based & Citable:** Every key piece of information in the analysis is intended to be grounded in the source material, with the ability to cite the source document.

## 🛠️ Tech Stack & Architecture

This project is divided into two main phases: an offline data processing phase and a real-time inference phase.

| Component               | Technology                                       | Purpose                                                                          |
|-------------------------|--------------------------------------------------|----------------------------------------------------------------------------------|
| **Application Framework** | Streamlit                                      | To create the interactive, web-based user interface.                           |
| **AI Orchestration**       | LangChain                                      | To connect all components of the RAG pipeline (retriever, prompt, LLM).        |
| **LLM Serving**            | Ollama                                         | To serve large language models (like Mixtral) on local or private cloud hardware. |
| **Cloud Platform**         | Lightning AI / Google Colab                    | Used for GPU-powered data processing and application deployment.               |
| **Vector Store**           | FAISS (Facebook AI Similarity Search)          | To store the document embeddings and perform rapid, efficient similarity searches. |
| **Embedding Model**        | `BAAI/bge-large-en-v1.5`                      | To convert text chunks into high-quality numerical vectors.                   |
| **Language Model**         | `mixtral` (8x7B)                               | The core reasoning engine that generates the clinical analysis.               |

### Workflow

1. **Phase 1: Knowledge Base Creation (Offline)**  
    - Collect medical textbooks in PDF format.  
    - Use a Python script in Google Colab to parse PDFs, chunk them, and embed text using the `BAAI/bge-large-en-v1.5` model.  
    - Store vectors in a FAISS index (`medical_faiss_index`) and download it.

2. **Phase 2: RAG Inference (Real-time)**  
    - Clinician inputs a clinical case into the Streamlit UI.  
    - Retrieve relevant chunks from FAISS index.  
    - Build the detailed master prompt combining the query, history, and retrieved chunks.  
    - Send prompt to the Mixtral model served by Ollama.  
    - Display structured response based only on context.

## 📚 Knowledge Base: The Embedded Library

* **Gray's Anatomy for Students** – Anatomy  
* **Guyton and Hall Textbook of Medical Physiology** – Physiology  
* **Harrison's Principles of Internal Medicine** & **Davidson's Principles and Practice of Medicine** – Internal Medicine  
* **Goodman & Gilman's The Pharmacological Basis of Therapeutics** – Pharmacology  
* **Robbins and Cotran Pathologic Basis of Disease** – Pathology  
* **The Merck Manual of Diagnosis and Therapy** – Diagnostics  

*(Disclaimer: Users must source these materials legally and ethically for their own use.)*

## 🚀 Setup & Installation Guide

### Step 1: Prerequisites

- Git  
- Python 3.10+  
- [Ollama](https://ollama.com/) installed.

### Step 2: Clone the Repository

```bash
git clone https://github.com/YourUsername/Medical-RAG-Mixtral.git
cd Medical-RAG-Mixtral
```

### Step 3: Create the Knowledge Base (FAISS Index)

1. Collect required medical PDFs and place them in `MEDICAL_BOOKS/`.  
2. Run the processing script in Google Colab to generate the FAISS index.  
3. Download and place `medical_faiss_index/` in the root directory.






### Step 4: Set Up the Python Environment


It is best practice to use a virtual environment.

```bash
# Create a virtual environment
python -m venv venv

# Activate it (Windows)
.\venv\Scripts\activate
# Activate it (macOS/Linux)
# source venv/bin/activate

# Install the required libraries
pip install -r requirements.txt
```






### Step 5: Download the LLM via Ollama
Open your terminal and pull the Mixtral model. This will download several gigabytes.
```bash
ollama pull mixtral
```

### Step 6: Run the Application
Ensure the medical_faiss_index folder is in the project's root directory. Then, launch the Streamlit app.
```bash
streamlit run app.py
```

Your browser will open the running app.
