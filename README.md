# 🧠 Conversational Memory Sales Agent

## HDFC Swiggy Credit Card Sales Agent with Intelligent Memory

A text-based conversational sales agent that demonstrates intelligent memory across multiple sessions, built for the BaseThesis Build Challenge.

### Key Features

- **Storage-Time Intelligence**: Extracts structured facts + implications at storage time
- **Selective Retrieval**: Uses ColBERT embeddings for relevant context retrieval
- **Session-Aware Synthesis**: Tailored responses without verbatim recall
- **Token Efficient**: Target <2,000 tokens for Session 3

### Models Used

1. **LLM**: `openbmb/MiniCPM4-8B` - For structured extraction, inference, and synthesis
2. **Retrieval**: `mixedbread-ai/mxbai-edge-colbert-v0-32m` - For selective objection/context retrieval

### Architecture

```
User Message
     ↓
LLM (MiniCPM-4)
     ↓
Structured Extraction + Inference
     ↓
Canonical JSON Memory Store
     ↓
(Optional) Vector Index (ColBERT)
     ↓
Selective Retrieval
     ↓
Synthesis Prompt
     ↓
Final Response
```

### Card Benefits (HDFC Swiggy Credit Card)

- 10% cashback on Swiggy orders
- Free delivery on all orders
- ₹500 signup bonus
- Annual fee of ₹500 (waived on ₹50,000 annual spend)

### Session Flow

1. **Session 1 (Monday - Discovery)**: Agent learns about prospect's habits, spending, constraints
2. **Session 2 (Wednesday - Pitch)**: Agent delivers personalized value pitch using stored insights
3. **Session 3 (Friday - Objections)**: Agent handles objections with integrated understanding

### Installation

```bash
pip install -r requirements.txt
```

### Usage

```bash
# Run the interactive demo
python main.py

# Run specific session
python main.py --session 1

# Run with custom memory file
python main.py --memory-file ./data/user_memory.json
```

### Project Structure

```
swiggy_card_agent/
├── main.py                 # Main entry point and orchestrator
├── config.py               # Configuration and constants
├── memory/
│   ├── __init__.py
│   ├── schema.py           # Memory schema definitions
│   ├── store.py            # Memory storage operations
│   └── extractor.py        # LLM-based extraction
├── retrieval/
│   ├── __init__.py
│   └── colbert_retriever.py # ColBERT-based retrieval
├── sessions/
│   ├── __init__.py
│   ├── base.py             # Base session handler
│   ├── session1_discovery.py
│   ├── session2_pitch.py
│   └── session3_objection.py
├── llm/
│   ├── __init__.py
│   └── minicpm_client.py   # MiniCPM-4 client
├── prompts/
│   ├── __init__.py
│   └── templates.py        # Prompt templates
├── data/
│   └── user_memory.json    # Stored memory (created at runtime)
└── requirements.txt
```

### Token & Latency Targets

- Session 3: <2,000 tokens
- Latency: <100ms

### Design Principles

> **Intelligence should live at storage time, not inference time.**

The system extracts, compresses, and infers meaning early, so later sessions require:
- Minimal tokens
- Minimal reasoning overhead  
- Maximum personalization
