# Agent Integration Examples

Wire gsift into Claude or OpenAI agents as a callable tool. Both examples follow
the same pattern: define gsift search as a tool, run the agent, dispatch tool calls
to the gsift HTTP API, and return results back to the model.

## Prerequisites

```bash
# gsift server must be running
export GSIFT_API_KEY="your-api-key-here"
gsift serve
```

## Claude agent (`claude_agent.py`)

```bash
pip install anthropic httpx

export ANTHROPIC_API_KEY="sk-ant-..."
export GSIFT_API_KEY="your-gsift-api-key"

# Single query
python claude_agent.py "What are our key findings from last quarter's reviews?"

# Interactive REPL
python claude_agent.py
```

Sample output:
```
Query: What are our key findings from last quarter's reviews?
  [tool] search_documents({"query":"last quarter reviews key findings","limit":5,"include_summary":true})

Based on your indexed Drive files, here are the key findings from last quarter's reviews:

1. **Q3 Customer Review Summary** (score: 0.91) — [link](https://drive.google.com/...)
   - NPS increased 8 points to 52
   - Top complaint: onboarding friction at step 3
   ...
```

## OpenAI agent (`openai_agent.py`)

```bash
pip install openai httpx

export OPENAI_API_KEY="sk-..."
export GSIFT_API_KEY="your-gsift-api-key"

python openai_agent.py "Summarise our onboarding documents"
python openai_agent.py  # interactive mode
```

## How it works

```
User message
    │
    ▼
Claude/OpenAI API  ──(tool call)──▶  gsift HTTP API (/search, /documents/:id, /sources)
    │                                       │
    │◀──────────────(tool result)───────────┘
    │
    ▼
Final answer to user
```

The agent loop runs until the model returns `end_turn` (Claude) or `stop` (OpenAI)
without pending tool calls. All gsift interactions go through the HTTP API, so the
agent works equally well against a local or remote gsift deployment.

## Remote gsift server

```bash
export GSIFT_SERVER="https://gsift.yourcompany.com"
export GSIFT_API_KEY="your-api-key"
python claude_agent.py "find the latest engineering RFC"
```
