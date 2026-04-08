# Telegram AI Agents — Local Ollama Infrastructure

Two production Telegram bots powered by local Ollama models running on a Mac Mini M4 Pro, designed to minimize API costs while maintaining access to powerful reasoning when needed.

**Author:** Ivan Arreola

## Projects

### 1. Hybrid AI Coding Assistant (`coding-assistant/`)

A terminal-based coding agent that intelligently routes queries between a free local Ollama model and the Claude API based on task complexity.

**How it works:** Every incoming query is scored on a complexity scale using keyword detection (e.g., "debug", "architect", "refactor"), prompt length, code block size, and question count. Simple tasks (syntax help, quick explanations, small snippets) route to the local model for free, instant responses. Complex tasks (system design, deep debugging, multi-file refactoring, security review) escalate to Claude's API for higher-quality reasoning.

**Key design decisions:**
- Score-based routing with a threshold of 4+ points for escalation, tuned through daily usage
- Explicit override commands (`/claude`, `/local`) when the automatic routing isn't what you want
- Separate conversation histories for each model so context doesn't leak between routing paths
- Automatic history truncation (last 20 exchanges) to stay within context windows
- Graceful fallback to local when no API key is set

**Commands:**
| Command | Action |
|---|---|
| `/claude` | Force next query to Claude API |
| `/local` | Force next query to local Ollama |
| `/stats` | Show session usage (local vs. API ratio) |
| `/models` | List available Ollama models |
| `/switch <model>` | Change the local Ollama model |
| `/quit` | Exit with session stats |

**Usage:**
```bash
# Prerequisites
brew install ollama
ollama pull deepseek-coder:33b   # or any model you prefer
pip install anthropic requests

# Set API key (optional — runs local-only without it)
export ANTHROPIC_API_KEY="your-key-here"

# Run
python coding-assistant/hybrid_agent.py
```

---

### 2. Math & Stats Telegram Bot (`math-stats-bot/`)

A Telegram bot for asking math and statistics questions from your phone, with automatic LaTeX detection and image rendering. Responses containing mathematical notation are rendered as clean PNG images using matplotlib and sent as Telegram photos.

**How it works:** You message the bot on Telegram with a math question. The bot queries a local Ollama model (phi4 for quick answers, qwq:32b for deep reasoning), detects whether the response contains LaTeX math notation, and if so, renders the entire response as a polished image with proper mathematical typesetting. Plain-text responses are sent as regular messages.

**Key design decisions:**
- Two-model architecture: `phi4:14b` (fast, ~3s) for formula lookups and definitions, `qwq:32b` (thorough, ~30s) for proofs, derivations, and multi-step reasoning
- LaTeX detection via pattern matching against 30+ common LaTeX commands
- Custom matplotlib renderer that parses model output into display math blocks, headers, and text, with automatic layout and spacing
- LaTeX-to-Unicode fallback for text-only delivery when image rendering fails (Greek letters, superscripts, subscripts, fractions all converted)
- Per-user conversation state with history trimming
- Optional user ID restriction for security

**Commands:**
| Command | Action |
|---|---|
| `/quick` | Switch to fast mode (phi4) |
| `/deep` | Switch to reasoning mode (qwq:32b) |
| `/mode` | Show current mode |
| `/clear` | Clear conversation history |
| `/models` | List available Ollama models |
| `/render` | Re-render last response as image |
| `/text` | Get last response as plain text (Unicode math) |

**Usage:**
```bash
# Prerequisites
brew install ollama
ollama pull phi4:14b
ollama pull qwq:32b
pip install python-telegram-bot requests matplotlib

# Create a bot via Telegram's @BotFather and get the token
export TELEGRAM_BOT_TOKEN="your-token-here"

# Run (background)
nohup python math-stats-bot/math_stats_bot.py > bot.log 2>&1 &
```

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                   Telegram / Terminal                │
│                    (User Interface)                  │
└──────────────────────┬──────────────────────────────┘
                       │
          ┌────────────┴────────────┐
          │                         │
  ┌───────▼───────┐      ┌─────────▼─────────┐
  │  Hybrid Agent │      │  Math/Stats Bot    │
  │  (Terminal)   │      │  (Telegram)        │
  │               │      │                    │
  │ Score-based   │      │ Two-model routing  │
  │ routing logic │      │ LaTeX detection    │
  │               │      │ Image rendering    │
  └───┬───────┬───┘      └───┬────────┬───────┘
      │       │              │        │
      ▼       ▼              ▼        ▼
  ┌───────┐ ┌──────┐    ┌───────┐ ┌───────┐
  │Ollama │ │Claude│    │phi4   │ │qwq    │
  │(local)│ │(API) │    │:14b   │ │:32b   │
  │ FREE  │ │ PAID │    │(quick)│ │(deep) │
  └───────┘ └──────┘    └───────┘ └───────┘
```

## Requirements

**Hardware:** Any machine running Ollama (tested on Mac Mini M4 Pro, 48GB unified memory). 32B parameter models require ~20GB RAM; 14B models require ~10GB.

**Software:**
```
# Coding assistant
anthropic>=0.18.0
requests>=2.28.0

# Math/stats bot
python-telegram-bot>=20.0
requests>=2.28.0
matplotlib>=3.6.0
```

## Configuration

Both agents read credentials from environment variables — no hardcoded keys:

```bash
# For the coding assistant (Claude API fallback)
export ANTHROPIC_API_KEY="sk-ant-..."

# For the math/stats bot (Telegram)
export TELEGRAM_BOT_TOKEN="1234567890:ABC..."
```

Ollama model selection, routing thresholds, system prompts, and rendering settings are all configurable at the top of each script.

## Security

- The math bot supports `ALLOWED_USER_IDS` to restrict access to specific Telegram users
- No API keys or tokens are stored in code — environment variables only
- All AI inference runs locally by default (the coding assistant only calls Claude when complexity score exceeds threshold)
- Conversation histories are stored in memory only and lost on restart

## Author

Ivan Arreola — Data Science Analyst | AI Infrastructure, Python, NLP
