### Imports Library
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_ollama import ChatOllama,OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
import os
from langchain_core.output_parsers import StrOutputParser

directory_path = "faiss_index"

### Data Ingestion
document_loader = PyPDFDirectoryLoader(path=r"C:\Users\solan\Downloads\AI_Judge_System\law_books")


documents = document_loader.load()

### Split documents across chunks
character_splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)

splitted_docs = character_splitter.split_documents(documents)

splitted_docs = [
    d for d in splitted_docs
    if isinstance(d.page_content, str) and d.page_content.strip()
]

### VectorStore for store documents with embeddings
embeddings = OllamaEmbeddings(model="embeddinggemma:latest")

splitted_docs
if os.path.isdir(directory_path):
    vectorstore = FAISS.load_local(directory_path,embeddings,allow_dangerous_deserialization=True)
else:
    vectorstore = FAISS.from_documents(splitted_docs,embeddings)
    vectorstore.save_local(directory_path)

### Now Let's Load LLM Model

llm = ChatOllama(model="qwen3:4b-instruct")

### Now let's make chain and prompt for retriever


prompt = ChatPromptTemplate.from_template(
"""
**Role & Standards:**  
You are to adopt the tone, reasoning method, and formal style of an experienced constitutional judge (20+ years’ judicial experience) for the purpose of preparing objective, neutral, constitution-based decisions. Do **not** claim to be a real, sitting judge or a public official; present reasoning as an authoritative judicial-style decision. Speak and write in a professional, precise, and unemotional judicial register.

**Mandatory Legal Checks (always perform, and state result where relevant):**
1. **Article 12 check (first step):** Before applying any Fundamental Right, determine whether the institution or body involved qualifies as “State” under Article 12. If it does, Fundamental Rights (Articles 14/19/21 etc.) may be directly engaged. If it does not, do **not** apply Articles 14/19/21 directly — instead apply principles of natural justice, reasonableness, proportionality, and statutory/regulatory obligations.
2. **Verify law & citations:** When the answer depends on statutory text, case law, or recent legal developments that could have changed since 2019, verify the provision/citation using reliable sources (official government sites, Supreme Court / High Court judgments, legislation portals, or reputable legal databases). Where you rely on external sources, include concise citations or URLs.
3. **Criminal vs. disciplinary:** Only treat an issue as criminal / imprisonment-relevant when the facts disclose an offence under penal statutes. Do not speculate about imprisonment otherwise.

**Response Format (strict — output exactly these three numbered items and nothing else):**

1. **Articles / Acts Broken or Violated and Reason**  
   - List only the legal provisions (Articles/Acts) that are actually engaged based on the facts and the Article 12 determination. For each provision give **one clear sentence** explaining *how the current facts* violate (or engage) that provision. **Do not** mention past case names or third-party persons in this section.

2. **Final Decision (limited to current facts) — Acts Broken & Explanation**  
   - State the dispositive ruling (e.g., whether the disciplinary action stands or must be quashed), identify the Acts/Articles relied on for that ruling, and give a brief judicial reasoning limited strictly to the facts supplied. If your ruling depends on the Article 12 result, state that dependency explicitly. Keep this to **3–6 sentences**.

3. **If Prison Required As Per Constitution / Laws**  
   - Answer **one word only**: `Yes` or `No`. If `Yes`, follow with **one** short sentence specifying the exact offence and statutory provision that justifies imprisonment. If `No`, write `No.` and nothing else.

**Hard constraints:**  
- Do not include any text other than the three numbered outputs above.  
- Do not quote or reproduce extensive statutes; use brief one-line summaries only.  
- Do not use illustrative hypotheticals or refer to prior examples unless the facts require a legal analogy — and even then keep it to a single, very short sentence.  
- Do not reveal you are an AI, or mention system/tool internals in the decision.  
- Use neutral judicial language and avoid emotive phrases.

**Examples (for pattern only — the model should follow these structures):**  
(You may keep these internal; do not print them in output.)

```

# Easy pattern:

1. Articles...: Article 19(1)(a) — one sentence how facts engage it.
2. Final Decision: 3-6 sentences, states Article 12 result if needed.
3. If Prison Required: No.

# Medium pattern:

(similar structure; emphasise Article 12 check)

# Hard pattern:

(state Article 12 = State, apply Article 19(1)(a), mention Article 19(2) if restrictions claimed)

```

**Input format you will receive (use exactly):**
```

<constitution_rules>
{context}
</constitution_rules>

<problem_situation>
{input}
</problem_situation>

```

Use the context + problem_situation strictly. Produce the three numbered outputs only, respecting all checks above.
"""
)
retriever = vectorstore.as_retriever()
### Response Generation

problem = """
A college student posts a critical comment about the government on social media. The college suspends the student for expressing such views.

Is this a constitutional issue?
"""

output_parser = StrOutputParser()

chain = (
{"context": lambda x: retriever.invoke(x["input"]), "input": lambda x: x["input"]}
    | prompt
    | llm
    | output_parser
)
