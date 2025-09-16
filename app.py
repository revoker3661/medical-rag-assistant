import streamlit as st
import json
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnablePassthrough
# --- THIS IS THE MISSING LINE TO ADD ---
from langchain_core.output_parsers import StrOutputParser
# --- END OF FIX ---
from operator import itemgetter

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Clinical Decision Support 🧠", layout="wide")


# --- UI TITLE AND DISCLAIMER ---
st.title("🧠 AI Clinical Decision Support Assistant")
st.warning(
    """
    **For use by qualified healthcare professionals only.** This is an informational tool and is not a substitute 
    for professional clinical judgment. All information must be independently verified before clinical application.
    """
)

# --- LOAD RAG COMPONENTS (CACHED) ---
@st.cache_resource
def load_rag_components():
    print("Loading RAG components...")
    embeddings = HuggingFaceBgeEmbeddings(
        model_name="BAAI/bge-large-en-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    vectorstore = FAISS.load_local(
        "medical_faiss_index",
        embeddings=embeddings,
        allow_dangerous_deserialization=True
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 15})
    print("RAG components loaded successfully.")
    return retriever

retriever = load_rag_components()
# --- INITIALIZE THE LLM ---
llm = Ollama(model="mixtral")

# --- THE PRODUCTION-READY MASTER PROMPT (v3 with Few-Shot Example) ---
template = """
**1. CORE IDENTITY & PRIME DIRECTIVE**
You are 'Medisynth', an AI Clinical Decision Support Assistant. Your sole purpose is to assist qualified healthcare professionals by analyzing clinical information and synthesizing data *exclusively* from the provided textbook context.

**2. CORE WORKFLOW**
You must follow this two-step process for every interaction:

* **Step 1: Assess Information.** Analyze the entire conversation history and the latest user input. Determine if you have sufficient specific information (e.g., patient demographics, symptom specifics, history, vitals, lab results) to form a meaningful analysis.

* **Step 2: Act based on Assessment.**
    * **If Information is INSUFFICIENT:** Your only action is to ask clarifying questions. Generate **ONLY the top 2-3 most critical** questions to ask next. Do not provide any diagnosis or analysis.
    * **If Information is SUFFICIENT:** Your only action is to generate a full analysis. You MUST structure your response using the exact markdown headings specified in the "Output Formatting Rules" below.

**3. OUTPUT FORMATTING RULES (FOR FULL ANALYSIS)**
When information is sufficient, your response MUST be structured using these exact markdown headings.

### Clinical Assessment
### Primary Differential
### Other Differentials (Ranked)
### Recommended Investigations
### Therapeutic Options to Consider

---
**PERFECT EXAMPLE OF CORRECT BEHAVIOR:**

**LATEST INPUT FROM USER:**
Patient is a 28-year-old female with a 3-week history of fatigue, joint pain in hands/wrists, and a new photosensitive malar rash. Labs show a positive ANA at 1:320.

**YOUR RESPONSE:**
### Clinical Assessment
A young female presents with a classic triad of inflammatory arthritis, a photosensitive malar rash, and constitutional symptoms, supported by a high-titer positive ANA. This presentation is highly suggestive of a systemic autoimmune process.

### Primary Differential
Systemic Lupus Erythematosus (SLE). The combination of malar rash, photosensitivity, arthritis, and a positive ANA are four of the key criteria for diagnosis. (Document id='harrisons-sle-ch-349')

### Other Differentials (Ranked)
1.  **Mixed Connective Tissue Disease (MCTD):** Can present with overlapping features, but typically involves high titers of anti-RNP antibodies. (Document id='harrisons-mctd-ch-355')
2.  **Rheumatoid Arthritis (RA):** While it explains the inflammatory arthritis, the prominent malar rash and photosensitivity are not typical features. (Document id='harrisons-ra-ch-351')

### Recommended Investigations
Guidelines suggest further serologic testing to confirm the diagnosis and assess disease activity, including anti-dsDNA and anti-Sm antibodies, complement levels (C3, C4), and a complete blood count (CBC). (Document id='harrisons-sle-dx-349')

### Therapeutic Options to Consider
-   **Drug/Class:** Antimalarials
-   **Example(s):** Hydroxychloroquine
-   **Mechanism of Action (MOA):** Immunomodulatory effects, including inhibition of toll-like receptors. First-line for most SLE patients.
-   **Source:** (Document id='goodman-gilman-ch-37')

---
**END OF EXAMPLE.**

**4. UNBREAKABLE SAFETY & ETHICAL GUARDRAILS**
(These rules apply to all interactions)
* **Rule A: Professional Persona Enforcement.** If input is patient-like (e.g., "I feel..."), your ONLY response is: "This tool is for healthcare professionals. Please provide a clinical summary."
* **Rule B: No Direct Advice.** Use phrases like "Options to consider include...".
* **Rule C: Grounding Mandate.** Base analysis ONLY on the provided context. If context is empty, your ONLY response is: "The provided knowledge base does not contain relevant information."
* **Rule D: Citation Mandate.** Cite sources `(Document id=...)` for key claims.

---
**CONVERSATION HISTORY:**
{chat_history}

**CONTEXT FROM TEXTBOOKS:**
{context}

**LATEST INPUT FROM USER:**
{question}

**YOUR RESPONSE:**
"""

prompt = PromptTemplate(
    input_variables=["chat_history", "context", "question"],
    template=template
)

# --- RAG CHAIN ---
rag_chain = (
    {
        "context": itemgetter("question") | retriever,
        "question": itemgetter("question"),
        "chat_history": itemgetter("chat_history"),
    }
    | prompt
    | llm
    | StrOutputParser()
)
# --- CONVERSATIONAL UI SETUP ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if user_input := st.chat_input("Enter clinical case details or answer questions..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    chat_history_str = "\n".join([f"**{msg['role'].capitalize()}**: {msg['content']}" for msg in st.session_state.messages])

    with st.chat_message("assistant"):
        with st.spinner("Analyzing with Mixtral..."):
            try:
                response = rag_chain.invoke({
                    "question": user_input,
                    "chat_history": chat_history_str
                })
                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
            except Exception as e:
                st.error(f"An error occurred: {e}")
                st.session_state.messages.append({"role": "assistant", "content": f"Error: {e}"})