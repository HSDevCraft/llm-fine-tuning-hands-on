# Module 08 — Hallucination Mitigation Strategies

## Learning Objectives

- Apply prompt engineering techniques to reduce hallucinations
- Build a RAG pipeline that grounds responses in retrieved facts
- Implement post-processing validation with NLI and fact-checking
- Configure output guardrails and structured generation

---

## 8.1 Mitigation Strategy Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│              HALLUCINATION MITIGATION LAYERS                        │
├───────────────────────────────────────────┬─────────────────────────┤
│  PRE-GENERATION                           │  POST-GENERATION        │
│                                           │                         │
│  1. Prompt Engineering                    │  5. NLI Validation      │
│     • Uncertainty instructions            │  6. Fact-Checking API   │
│     • Cite-then-generate                  │  7. Structured Output   │
│     • Role + constraints                  │     Validation          │
│                                           │  8. Self-Verification   │
│  2. RAG (Retrieval-Augmented)             │                         │
│     • Dense retrieval                     │                         │
│     • Hybrid search                       │                         │
│     • Reranking                           │                         │
│                                           │                         │
│  3. Fine-Tuning for Factuality           │                         │
│     • Citation-aware SFT                  │                         │
│     • Honesty training (DPO)              │                         │
│                                           │                         │
│  4. Decoding Constraints                  │                         │
│     • Constrained decoding                │                         │
│     • Lower temperature                   │                         │
└───────────────────────────────────────────┴─────────────────────────┘
```

---

## 8.2 Prompt Engineering for Factuality

### 8.2.1 Uncertainty Elicitation Prompts

Instruct the model to express uncertainty rather than hallucinate:

```python
UNCERTAINTY_SYSTEM_PROMPT = """You are a factual assistant. Follow these rules strictly:

1. If you are not certain about a fact, say "I'm not certain, but..." or "You may want to verify this."
2. If you don't know something, say "I don't have reliable information about this."
3. Never guess or estimate specific numbers, dates, or names unless you are highly confident.
4. For any claim you make, you should be able to cite the source or reasoning.
5. Prefer saying less and being accurate over saying more and being wrong."""

def prompt_with_uncertainty(question: str) -> str:
    return f"""{UNCERTAINTY_SYSTEM_PROMPT}

Question: {question}
Answer:"""
```

### 8.2.2 Cite-Then-Generate Pattern

Force the model to identify relevant evidence before generating:

```python
CITE_THEN_GENERATE_PROMPT = """Answer the question using the following documents.

Instructions:
- First, identify the relevant quotes from the documents (step 1).
- Then, write your answer based ONLY on those quotes (step 2).
- If the documents don't contain the answer, say "The documents don't provide this information."
- Do NOT add information from your general knowledge.

Documents:
{documents}

Question: {question}

Step 1 - Relevant quotes:
[Quote the most relevant excerpts from the documents]

Step 2 - Answer:
[Write answer based solely on the quotes above]"""

def cite_then_generate(
    question: str,
    documents: list[str],
    model,
    tokenizer,
) -> str:
    docs_text = "\n\n---\n\n".join(
        f"[Document {i+1}]:\n{doc}" for i, doc in enumerate(documents)
    )
    prompt = CITE_THEN_GENERATE_PROMPT.format(
        documents=docs_text,
        question=question,
    )
    return generate_response(model, tokenizer, prompt)
```

### 8.2.3 Structured Factual Prompting

```python
STRUCTURED_FACTS_PROMPT = """You are answering a factual question.
Structure your response as:

CONFIDENCE: [High/Medium/Low]
FACTS: [Only include facts you are highly confident about]
CAVEATS: [List what you are uncertain about]
ANSWER: [Final answer, clearly flagging uncertainty]

If confidence is Low, recommend the user verify with authoritative sources.

Question: {question}"""
```

### 8.2.4 Temperature and Sampling Strategy

```python
from transformers import GenerationConfig

def factual_generation_config() -> GenerationConfig:
    return GenerationConfig(
        temperature=0.1,        # Very low temperature for factual tasks
        top_p=0.9,
        top_k=40,
        repetition_penalty=1.1,
        do_sample=True,
        max_new_tokens=512,
    )

def creative_generation_config() -> GenerationConfig:
    return GenerationConfig(
        temperature=0.8,        # Higher for creative tasks
        top_p=0.95,
        repetition_penalty=1.05,
        do_sample=True,
        max_new_tokens=1024,
    )
```

---

## 8.3 Retrieval-Augmented Generation (RAG)

RAG is the most effective mitigation for factual hallucinations. It grounds every response in retrieved, verifiable documents.

### 8.3.1 RAG Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                     RAG PIPELINE                                 │
│                                                                  │
│  [User Query]                                                    │
│       │                                                          │
│       ▼                                                          │
│  [Query Encoder] → Query Embedding                              │
│       │                                                          │
│       ▼                                                          │
│  [Vector Store] ─── ANN Search ──→ Top-k Chunks                │
│                                          │                       │
│       ┌──────────────────────────────────┘                       │
│       ▼                                                          │
│  [Reranker] → Reranked chunks (optional)                        │
│       │                                                          │
│       ▼                                                          │
│  [Context Assembly] = Query + Chunks                            │
│       │                                                          │
│       ▼                                                          │
│  [LLM] → Grounded Response                                      │
│       │                                                          │
│       ▼                                                          │
│  [Post-processing] → Validated Response                         │
└──────────────────────────────────────────────────────────────────┘
```

### 8.3.2 Document Chunking

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter
from dataclasses import dataclass

@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_id: int
    metadata: dict

def chunk_document(
    text: str,
    doc_id: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    raw_chunks = splitter.split_text(text)
    return [
        Chunk(
            text=chunk,
            doc_id=doc_id,
            chunk_id=i,
            metadata={"length": len(chunk)},
        )
        for i, chunk in enumerate(raw_chunks)
    ]
```

### 8.3.3 Embedding and Indexing

```python
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
from pathlib import Path

class VectorStore:
    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5"):
        self.encoder = SentenceTransformer(model_name)
        self.index: faiss.IndexFlatIP | None = None
        self.chunks: list[Chunk] = []

    def add_chunks(self, chunks: list[Chunk]) -> None:
        texts = [c.text for c in chunks]
        embeddings = self.encoder.encode(
            texts,
            batch_size=64,
            normalize_embeddings=True,  # For cosine similarity via dot product
            show_progress_bar=True,
        )
        if self.index is None:
            dim = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dim)  # Inner product = cosine (normalized)
        self.index.add(embeddings.astype(np.float32))
        self.chunks.extend(chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.3,
    ) -> list[tuple[Chunk, float]]:
        query_emb = self.encoder.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)
        scores, indices = self.index.search(query_emb, top_k)
        results = [
            (self.chunks[idx], float(score))
            for idx, score in zip(indices[0], scores[0])
            if idx >= 0 and float(score) >= min_score
        ]
        return results

    def save(self, path: str) -> None:
        faiss.write_index(self.index, f"{path}/faiss.index")
        Path(f"{path}/chunks.pkl").write_bytes(pickle.dumps(self.chunks))

    def load(self, path: str) -> None:
        self.index = faiss.read_index(f"{path}/faiss.index")
        self.chunks = pickle.loads(Path(f"{path}/chunks.pkl").read_bytes())
```

### 8.3.4 Hybrid Search (Dense + BM25)

```python
from rank_bm25 import BM25Okapi
import numpy as np

class HybridRetriever:
    def __init__(self, chunks: list[Chunk], dense_store: VectorStore):
        self.chunks = chunks
        self.dense_store = dense_store
        tokenized = [c.text.lower().split() for c in chunks]
        self.bm25 = BM25Okapi(tokenized)

    def search(
        self,
        query: str,
        top_k: int = 5,
        alpha: float = 0.5,  # 0 = BM25 only, 1 = dense only
    ) -> list[tuple[Chunk, float]]:
        n = len(self.chunks)
        
        # Dense scores
        dense_results = self.dense_store.search(query, top_k=n)
        dense_scores = np.zeros(n)
        for chunk, score in dense_results:
            idx = self.chunks.index(chunk)
            dense_scores[idx] = score
        
        # BM25 scores
        bm25_scores = self.bm25.get_scores(query.lower().split())
        bm25_scores = (bm25_scores - bm25_scores.min()) / (
            bm25_scores.max() - bm25_scores.min() + 1e-8
        )  # Normalize to [0,1]
        
        # Combine with Reciprocal Rank Fusion (RRF)
        combined = alpha * dense_scores + (1 - alpha) * bm25_scores
        top_indices = np.argsort(combined)[::-1][:top_k]
        
        return [
            (self.chunks[i], float(combined[i]))
            for i in top_indices
        ]
```

### 8.3.5 Cross-Encoder Reranking

```python
from sentence_transformers import CrossEncoder

class RAGReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.reranker = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: list[tuple[Chunk, float]],
        top_k: int = 3,
    ) -> list[tuple[Chunk, float]]:
        pairs = [(query, chunk.text) for chunk, _ in candidates]
        scores = self.reranker.predict(pairs)
        ranked = sorted(
            zip([c for c, _ in candidates], scores),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:top_k]
```

### 8.3.6 Complete RAG Pipeline

```python
RAG_PROMPT = """Answer the user's question using ONLY the provided context.
If the context does not contain enough information to answer confidently, 
say "Based on available information, I cannot fully answer this."
Do not use any information outside the provided context.

Context:
{context}

Question: {question}

Answer (cite [Doc N] when using specific facts):"""

class RAGPipeline:
    def __init__(
        self,
        vector_store: VectorStore,
        model,
        tokenizer,
        reranker: RAGReranker | None = None,
    ):
        self.store = vector_store
        self.model = model
        self.tokenizer = tokenizer
        self.reranker = reranker

    def query(
        self,
        question: str,
        top_k: int = 5,
        max_new_tokens: int = 512,
    ) -> dict:
        # Retrieve
        candidates = self.store.search(question, top_k=top_k)
        
        # Rerank if available
        if self.reranker and candidates:
            candidates = self.reranker.rerank(question, candidates, top_k=3)
        
        # Build context
        context_parts = [
            f"[Doc {i+1}] {chunk.text}"
            for i, (chunk, _) in enumerate(candidates[:3])
        ]
        context = "\n\n".join(context_parts)
        
        # Generate
        prompt = RAG_PROMPT.format(context=context, question=question)
        response = generate_response(
            self.model, self.tokenizer, prompt,
            temperature=0.1, max_new_tokens=max_new_tokens,
        )
        
        return {
            "question": question,
            "answer": response,
            "retrieved_docs": [
                {"text": c.text, "score": s, "doc_id": c.doc_id}
                for c, s in candidates
            ],
        }
```

---

## 8.4 Fine-Tuning for Honesty

### 8.4.1 Honesty-Aware SFT Data

Include "I don't know" responses in training data for questions the model cannot answer:

```json
[
  {
    "instruction": "Who won the 2024 Nobel Prize in Chemistry?",
    "output": "The 2024 Nobel Prize in Chemistry was awarded to David Baker, Demis Hassabis, and John Jumper for their work on protein structure prediction."
  },
  {
    "instruction": "What is the exact revenue of Acme Corp in Q3 2024?",
    "output": "I don't have specific financial data for Acme Corp. You should check their official investor relations page or SEC filings for Q3 2024 revenue figures."
  },
  {
    "instruction": "What caused the server outage at MyCompany on April 15, 2025?",
    "output": "I don't have access to your company's internal incident reports. I'd recommend checking your team's post-mortem documentation or monitoring dashboards."
  }
]
```

### 8.4.2 DPO for Honesty

Create preference pairs where the chosen response admits uncertainty and the rejected response hallucinates:

```json
{
  "prompt": "What is the population of Smalltown, Montana?",
  "chosen": "I don't have reliable data on the specific population of Smalltown, Montana. For accurate census data, I'd recommend checking the U.S. Census Bureau website at census.gov.",
  "rejected": "Smalltown, Montana has a population of approximately 2,847 people according to the 2020 census."
}
```

### 8.4.3 Constitutional AI for Honesty

Self-critique prompting during training data generation:

```python
HONESTY_CRITIQUE_PROMPT = """
Review the following AI response for factual accuracy issues.

Question: {question}
Response: {response}

Does the response:
1. State uncertain things as fact? 
2. Provide specific numbers/dates without being sure?
3. Fail to say "I don't know" when appropriate?

If yes, rewrite the response to be more honest about uncertainty.
If it looks good, output "APPROVED".
"""
```

---

## 8.5 Post-Processing Validation

### 8.5.1 NLI-Based Faithfulness Check

```python
from transformers import pipeline as hf_pipeline

class FaithfulnessChecker:
    def __init__(self, device: int = 0):
        self.nli = hf_pipeline(
            "text-classification",
            model="cross-encoder/nli-deberta-v3-large",
            device=device,
        )

    def check(
        self,
        response: str,
        context: str,
        threshold: float = 0.5,
    ) -> dict:
        sentences = [s.strip() for s in response.split(".") if len(s.strip()) > 10]
        results = []
        
        for sent in sentences:
            pred = self.nli(
                f"{context[:512]} [SEP] {sent}",
                truncation=True,
            )
            label = pred[0]["label"]
            score = pred[0]["score"]
            
            results.append({
                "sentence": sent,
                "label": label,
                "score": score,
                "faithful": label == "ENTAILMENT" or (
                    label == "NEUTRAL" and score > threshold
                ),
            })
        
        faithful_count = sum(1 for r in results if r["faithful"])
        faithfulness_rate = faithful_count / len(results) if results else 1.0
        
        return {
            "faithful": faithfulness_rate > 0.8,
            "faithfulness_rate": faithfulness_rate,
            "sentence_results": results,
        }
```

### 8.5.2 Structured Output Validation with Pydantic

```python
from pydantic import BaseModel, field_validator
from typing import Literal
import json

class FactualResponse(BaseModel):
    answer: str
    confidence: Literal["high", "medium", "low"]
    sources_cited: list[str]
    caveats: list[str] = []
    
    @field_validator("answer")
    @classmethod
    def answer_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Answer cannot be empty")
        return v
    
    @field_validator("confidence")
    @classmethod
    def low_confidence_requires_caveat(cls, v: str, info) -> str:
        if v == "low" and not info.data.get("caveats"):
            raise ValueError("Low confidence responses must include caveats")
        return v

STRUCTURED_PROMPT = """
Answer the following question in valid JSON format matching this schema:
{{
  "answer": "your answer here",
  "confidence": "high|medium|low",
  "sources_cited": ["list of sources or empty list"],
  "caveats": ["list of uncertainties or empty list"]
}}

Question: {question}
"""

def get_validated_response(
    model, tokenizer, question: str
) -> FactualResponse | None:
    raw = generate_response(model, tokenizer, STRUCTURED_PROMPT.format(question=question))
    try:
        data = json.loads(raw)
        return FactualResponse(**data)
    except (json.JSONDecodeError, ValueError) as e:
        print(f"Validation failed: {e}")
        return None
```

---

## 8.6 Tool Use for Factual Grounding

Give the model tools to look up facts rather than relying on parametric memory:

```python
import json
from typing import Any

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current factual information",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate mathematical expressions",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression"},
                },
                "required": ["expression"],
            },
        },
    },
]

def execute_tool(tool_name: str, arguments: dict) -> str:
    if tool_name == "calculator":
        try:
            result = eval(arguments["expression"], {"__builtins__": {}})
            return f"Result: {result}"
        except Exception as e:
            return f"Error: {e}"
    elif tool_name == "web_search":
        # Implement actual search API call here
        return f"[Search results for: {arguments['query']}]"
    return "Unknown tool"

def tool_augmented_generate(question: str, client, model: str = "gpt-4o") -> str:
    messages = [
        {"role": "system", "content": "Use tools to verify facts before answering."},
        {"role": "user", "content": question},
    ]
    
    while True:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        
        msg = response.choices[0].message
        
        if msg.tool_calls:
            messages.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": tc.id, "type": tc.type, "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                }}
                for tc in msg.tool_calls
            ]})
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments)
                result = execute_tool(tc.function.name, args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })
        else:
            return msg.content
```

---

## 8.7 Guardrails

### 8.7.1 Input/Output Guardrails with NeMo Guardrails

```python
from nemoguardrails import RailsConfig, LLMRails

config = RailsConfig.from_path("./guardrails_config")
rails = LLMRails(config)

async def safe_generate(user_message: str) -> str:
    response = await rails.generate_async(
        messages=[{"role": "user", "content": user_message}]
    )
    return response["content"]
```

### 8.7.2 Custom Guardrail Layer

```python
import re

class OutputGuardrail:
    HALLUCINATION_PATTERNS = [
        r"\b(according to (?:recent|current|latest) (?:studies|research|data))\b",
        r"\b(as of \d{4})\b",  # Year claims — verify against knowledge cutoff
        r"\b(source: [A-Z][a-z]+)\b",  # Fabricated source citation
    ]
    
    UNSAFE_PATTERNS = [
        r"\b(my (?:sources|data|database) (?:show|indicate|suggest))\b",
    ]

    def validate(self, response: str, context: str | None = None) -> dict:
        warnings = []
        
        for pattern in self.HALLUCINATION_PATTERNS:
            if re.search(pattern, response, re.IGNORECASE):
                warnings.append(f"Potential hallucination pattern: {pattern}")
        
        # Check minimum uncertainty hedging for factual claims
        if self._contains_factual_claim(response) and not self._has_uncertainty_hedge(response):
            warnings.append("Factual claim without uncertainty hedging detected")
        
        return {
            "is_safe": len(warnings) == 0,
            "warnings": warnings,
            "response": response,
        }
    
    def _contains_factual_claim(self, text: str) -> bool:
        factual_patterns = [r"\bin \d{4}\b", r"\b\d+(?:\.\d+)?%\b", r"\$\d+"]
        return any(re.search(p, text) for p in factual_patterns)
    
    def _has_uncertainty_hedge(self, text: str) -> bool:
        hedges = ["I believe", "approximately", "around", "about", "roughly",
                  "I'm not certain", "you may want to verify", "reportedly"]
        return any(h.lower() in text.lower() for h in hedges)
```

---

## 8.8 Summary: Mitigation Strategy Selection

| Scenario                               | Recommended Approach                     | Cost    |
|----------------------------------------|------------------------------------------|---------|
| Open-domain factual QA                 | RAG + cite-then-generate                 | Medium  |
| Closed-domain (internal docs)          | RAG with domain corpus                   | Low     |
| Mathematical calculations              | Tool use (calculator)                    | Low     |
| Medical / legal information            | RAG + NLI validation + human review      | High    |
| General chat                           | Uncertainty prompting + low temperature  | Low     |
| Code generation                        | Unit test validation + tool use          | Medium  |
| Document summarization                 | Faithfulness NLI check                   | Low     |
| Knowledge-intensive research           | RAG + FactScore + reranking              | High    |

---

*Next: [09 — Advanced Mitigation](./09_advanced_mitigation.md)*
