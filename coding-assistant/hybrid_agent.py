"""
Hybrid AI Agent — Local Ollama + Claude API Fallback
=====================================================
Routes simple tasks to a local Ollama model and escalates
complex/heavy-lifting tasks to Claude's API.

Author: Ivan Arreola
Setup:
    1. Install Ollama: brew install ollama
    2. Pull your local model: ollama pull deepseek-coder:33b
    3. pip install anthropic requests
    4. Set your API key: export ANTHROPIC_API_KEY="your-key-here"
    5. Run: python3 hybrid_agent.py
"""

import os
import sys
import json
import time
import requests
from anthropic import Anthropic

# =============================================================================
# CONFIGURATION
# =============================================================================

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "deepseek-coder:33b"  # Change to whatever you pulled

CLAUDE_MODEL = "claude-sonnet-4-20250514"

# Keywords/signals that suggest a task needs Claude's heavy lifting
ESCALATION_SIGNALS = {
    # Complex reasoning indicators
    "keywords": [
        "debug", "architect", "design pattern", "refactor", "optimize",
        "review this code", "security", "vulnerability", "performance",
        "explain why", "trade-off", "compare", "multi-file",
        "production", "deploy", "scale", "database schema",
        "system design", "api design", "error handling strategy",
        "concurrency", "async", "race condition", "memory leak",
    ],
    # If the prompt is long, it likely needs deeper reasoning
    "length_threshold": 500,
    # If the user explicitly wants Claude
    "force_claude": ["use claude", "ask claude", "escalate", "/claude"],
    # If the user explicitly wants local
    "force_local": ["use ollama", "use local", "keep local", "/local"],
}

# System prompts
OLLAMA_SYSTEM_PROMPT = """You are a helpful coding assistant running locally. 
You handle quick questions, syntax help, code snippets, explanations of 
concepts, formatting, and simple debugging. Be concise and direct."""

CLAUDE_SYSTEM_PROMPT = """You are a senior software engineering assistant 
handling complex tasks: architecture decisions, deep debugging, code reviews, 
multi-file refactoring, performance optimization, and system design. 
Provide thorough, well-reasoned responses."""

# =============================================================================
# ROUTING LOGIC
# =============================================================================

def classify_task(user_input: str) -> str:
    """
    Decide whether to route to Ollama (local) or Claude (API).
    Returns: 'local' or 'claude'
    """
    lower_input = user_input.lower().strip()

    # Check for explicit user overrides first
    for phrase in ESCALATION_SIGNALS["force_claude"]:
        if phrase in lower_input:
            return "claude"

    for phrase in ESCALATION_SIGNALS["force_local"]:
        if phrase in lower_input:
            return "local"

    # Score-based routing
    score = 0

    # Check for complexity keywords
    for keyword in ESCALATION_SIGNALS["keywords"]:
        if keyword in lower_input:
            score += 2

    # Long prompts suggest complex tasks
    if len(user_input) > ESCALATION_SIGNALS["length_threshold"]:
        score += 3

    # Code blocks with lots of lines suggest review/debugging
    code_lines = user_input.count("\n")
    if code_lines > 30:
        score += 3
    elif code_lines > 15:
        score += 1

    # Multiple questions in one prompt
    question_marks = user_input.count("?")
    if question_marks >= 3:
        score += 2

    # Threshold: 4+ points = escalate to Claude
    if score >= 4:
        return "claude"

    return "local"


# =============================================================================
# OLLAMA CLIENT (LOCAL)
# =============================================================================

def check_ollama_running() -> bool:
    """Check if Ollama server is running locally."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        return response.status_code == 200
    except requests.ConnectionError:
        return False


def get_available_models() -> list:
    """Get list of models currently available in Ollama."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        if response.status_code == 200:
            data = response.json()
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        pass
    return []


def query_ollama(prompt: str, conversation_history: list = None) -> str:
    """Send a prompt to the local Ollama model."""
    messages = [{"role": "system", "content": OLLAMA_SYSTEM_PROMPT}]

    if conversation_history:
        messages.extend(conversation_history)

    messages.append({"role": "user", "content": prompt})

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "num_ctx": 8192,
                }
            },
            timeout=120,
        )

        if response.status_code == 200:
            return response.json()["message"]["content"]
        else:
            return f"[Ollama Error] Status {response.status_code}: {response.text}"

    except requests.Timeout:
        return "[Ollama Error] Request timed out. The model may be loading — try again."
    except requests.ConnectionError:
        return "[Ollama Error] Cannot connect. Is Ollama running? Start it with: ollama serve"


# =============================================================================
# CLAUDE CLIENT (API)
# =============================================================================

def get_claude_client() -> Anthropic | None:
    """Initialize the Claude API client."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    return Anthropic(api_key=api_key)


def query_claude(client: Anthropic, prompt: str, conversation_history: list = None) -> str:
    """Send a prompt to Claude's API for heavy-lifting tasks."""
    messages = []

    if conversation_history:
        messages.extend(conversation_history)

    messages.append({"role": "user", "content": prompt})

    try:
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=4096,
            system=CLAUDE_SYSTEM_PROMPT,
            messages=messages,
        )
        return response.content[0].text

    except Exception as e:
        return f"[Claude API Error] {str(e)}"


# =============================================================================
# CONVERSATION MANAGER
# =============================================================================

class HybridAgent:
    """Manages the conversation loop and routing between models."""

    def __init__(self):
        self.history_local = []    # Conversation history for Ollama
        self.history_claude = []   # Conversation history for Claude
        self.claude_client = get_claude_client()
        self.stats = {
            "local_calls": 0,
            "claude_calls": 0,
            "session_start": time.time(),
        }

    def process(self, user_input: str) -> tuple[str, str]:
        """
        Process user input and return (response, route_used).
        """
        route = classify_task(user_input)

        if route == "claude":
            if not self.claude_client:
                print("\n  ⚠️  No ANTHROPIC_API_KEY set. Falling back to local.")
                print("     Set it with: export ANTHROPIC_API_KEY='your-key'\n")
                route = "local"

        if route == "local":
            response = query_ollama(user_input, self.history_local)
            self.history_local.append({"role": "user", "content": user_input})
            self.history_local.append({"role": "assistant", "content": response})
            self.stats["local_calls"] += 1

            # Keep history manageable (last 20 exchanges)
            if len(self.history_local) > 40:
                self.history_local = self.history_local[-20:]

        else:
            response = query_claude(
                self.claude_client, user_input, self.history_claude
            )
            self.history_claude.append({"role": "user", "content": user_input})
            self.history_claude.append({"role": "assistant", "content": response})
            self.stats["claude_calls"] += 1

            if len(self.history_claude) > 40:
                self.history_claude = self.history_claude[-20:]

        return response, route

    def print_stats(self):
        """Print session usage stats."""
        elapsed = time.time() - self.stats["session_start"]
        minutes = int(elapsed // 60)
        seconds = int(elapsed % 60)
        total = self.stats["local_calls"] + self.stats["claude_calls"]

        print("\n" + "=" * 55)
        print("  SESSION STATS")
        print("=" * 55)
        print(f"  Duration:      {minutes}m {seconds}s")
        print(f"  Total queries:  {total}")
        print(f"  Local (Ollama): {self.stats['local_calls']}")
        print(f"  Claude API:     {self.stats['claude_calls']}")
        if total > 0:
            local_pct = (self.stats["local_calls"] / total) * 100
            print(f"  Local ratio:    {local_pct:.0f}% (higher = more savings)")
        print("=" * 55)


# =============================================================================
# MAIN LOOP
# =============================================================================

def print_banner():
    print("""
╔═══════════════════════════════════════════════════════╗
║           HYBRID AI CODING AGENT                      ║
║           Local Ollama + Claude API                   ║
╠═══════════════════════════════════════════════════════╣
║  Simple tasks  → Ollama (free, local, private)        ║
║  Complex tasks → Claude API (powerful reasoning)      ║
║                                                       ║
║  Commands:                                            ║
║    /claude  — force next query to Claude               ║
║    /local   — force next query to Ollama               ║
║    /stats   — show session usage stats                 ║
║    /models  — list available Ollama models              ║
║    /switch <model> — change Ollama model               ║
║    /quit    — exit                                      ║
╚═══════════════════════════════════════════════════════╝
    """)


def main():
    global OLLAMA_MODEL

    print_banner()

    # Pre-flight checks
    if not check_ollama_running():
        print("  ⚠️  Ollama is not running!")
        print("     Start it with: ollama serve")
        print("     Or open the Ollama app from Applications.\n")
        sys.exit(1)
    else:
        models = get_available_models()
        if models:
            print(f"  ✅ Ollama is running. Available models: {', '.join(models)}")
            if OLLAMA_MODEL not in [m.split(":")[0] for m in models] and OLLAMA_MODEL not in models:
                print(f"  ⚠️  Configured model '{OLLAMA_MODEL}' not found.")
                print(f"     Pull it with: ollama pull {OLLAMA_MODEL}")
                print(f"     Or change OLLAMA_MODEL in the script.\n")
        else:
            print("  ✅ Ollama is running but no models found.")
            print(f"     Pull a model with: ollama pull {OLLAMA_MODEL}\n")

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        print("  ✅ Claude API key found. Heavy-lifting enabled.")
    else:
        print("  ⚠️  No ANTHROPIC_API_KEY set. Running local-only mode.")
        print("     Set it with: export ANTHROPIC_API_KEY='your-key'")

    print()

    agent = HybridAgent()

    while True:
        try:
            user_input = input("You → ").strip()
        except (KeyboardInterrupt, EOFError):
            agent.print_stats()
            print("\n  👋 Goodbye.\n")
            break

        if not user_input:
            continue

        # Handle commands
        if user_input.lower() == "/quit":
            agent.print_stats()
            print("\n  👋 See you later.\n")
            break

        if user_input.lower() == "/stats":
            agent.print_stats()
            continue

        if user_input.lower() == "/models":
            models = get_available_models()
            print(f"\n  Available models: {', '.join(models) if models else 'None found'}")
            print(f"  Currently using: {OLLAMA_MODEL}\n")
            continue

        if user_input.lower().startswith("/switch "):
            new_model = user_input[8:].strip()
            OLLAMA_MODEL = new_model
            print(f"\n  Switched Ollama model to: {OLLAMA_MODEL}\n")
            continue

        # Process the query
        start = time.time()
        response, route = agent.process(user_input)
        elapsed = time.time() - start

        # Display response with route indicator
        if route == "local":
            label = f"🏠 Local ({OLLAMA_MODEL}) [{elapsed:.1f}s]"
        else:
            label = f"☁️  Claude ({CLAUDE_MODEL}) [{elapsed:.1f}s]"

        print(f"\n{label}")
        print("-" * 55)
        print(response)
        print()


if __name__ == "__main__":
    main()
