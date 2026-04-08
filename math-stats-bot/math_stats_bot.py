"""
Math & Stats Telegram Bot — Powered by Local Ollama
=====================================================
Ask math and statistics questions from your phone via Telegram,
answered by your local Ollama models running on your Mac Mini.

Responses with math are rendered as clean images using matplotlib.

Author: Ivan Arreola
Setup:
    1. Create a bot via Telegram's @BotFather (see README)
    2. Pull math models: ollama pull qwq:32b && ollama pull phi4:14b
    3. pip install python-telegram-bot requests matplotlib
    4. Set your bot token: export TELEGRAM_BOT_TOKEN="your-token"
    5. Run: python math_stats_bot.py
"""

import os
import sys
import re
import io
import json
import time
import logging
import tempfile
import requests

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — no GUI needed
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

# =============================================================================
# CONFIGURATION
# =============================================================================

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
OLLAMA_BASE_URL = "http://localhost:11434"

# Models — adjust to what you have pulled
QUICK_MODEL = "phi4:14b"       # Fast model for simple questions
DEEP_MODEL  = "qwq:32b"       # Reasoning model for complex problems

# Restrict bot to only your Telegram user ID for security.
# Find your ID by messaging @userinfobot on Telegram.
# Empty list = anyone can use it.
ALLOWED_USER_IDS = []  # e.g. [123456789]

# Image rendering settings
RENDER_DPI       = 180
RENDER_MAX_WIDTH = 9.0   # inches
RENDER_BG_COLOR  = "#ffffff"
RENDER_ACCENT    = "#2563eb"
RENDER_TEXT_CLR   = "#1a1a1a"
RENDER_MUTED_CLR  = "#555555"

# =============================================================================
# SYSTEM PROMPTS
# =============================================================================
# Strategy: we ENCOURAGE LaTeX output so we can render it as a crisp image.
# The bot will auto-detect LaTeX and render it; plain questions get text replies.

QUICK_SYSTEM_PROMPT = """You are a concise math and statistics assistant.
You help with formula lookups, definitions, calculations, statistical concepts,
probability, linear algebra, and calculus.

Keep answers SHORT and direct.

FORMATTING: Use standard LaTeX math notation freely (\\frac, \\sum, \\int,
\\theta, etc.) for any equations or formulas. The system will render your
LaTeX into a clean image automatically. For plain text, just write normally.
Use \\[ ... \\] for display math and \\( ... \\) for inline math.

If a question is too complex for a quick answer, suggest /deep mode."""

DEEP_SYSTEM_PROMPT = """You are an advanced mathematics and statistics tutor
preparing a student for a Master's in Statistics program. You excel at:
- Rigorous mathematical proofs and derivations
- Statistical inference (MLE, Bayesian, hypothesis testing)
- Probability theory (measure theory, convergence, limit theorems)
- Regression analysis and GLMs
- Time series, multivariate statistics, stochastic processes
- Real analysis and measure theory foundations

Show your full reasoning step by step. State assumptions clearly. Connect
theory to practical interpretation. Mention R or Python implementations
where relevant.

FORMATTING: Use standard LaTeX math notation freely (\\frac, \\sum, \\int,
\\theta, etc.) for all equations. The system will render your LaTeX into a
clean image automatically. Use \\[ ... \\] for display math and \\( ... \\)
for inline math."""

# =============================================================================
# LOGGING
# =============================================================================

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# =============================================================================
# LATEX DETECTION
# =============================================================================

# Patterns that indicate the response contains LaTeX math
LATEX_PATTERNS = [
    r"\\frac\{",   r"\\sum",     r"\\prod",    r"\\int",
    r"\\theta",    r"\\sigma",   r"\\mu",      r"\\alpha",
    r"\\beta",     r"\\lambda",  r"\\gamma",   r"\\delta",
    r"\\partial",  r"\\infty",   r"\\sqrt",    r"\\log",
    r"\\hat\{",    r"\\bar\{",   r"\\mathbb",  r"\\text\{",
    r"\\\[",       r"\\\]",      r"\\\(",      r"\\\)",
    r"\\Gamma",    r"\\psi",     r"\\phi",     r"\\omega",
    r"\\begin\{",  r"\\end\{",   r"\\cdot",    r"\\leq",
    r"\\geq",      r"\\neq",     r"\\approx",  r"\\equiv",
    r"\\Rightarrow", r"\\Longrightarrow", r"\\quad",
]

def contains_latex(text: str) -> bool:
    """Detect whether a response contains LaTeX math notation."""
    for pattern in LATEX_PATTERNS:
        if re.search(pattern, text):
            return True
    # Also check for $...$ style delimiters containing backslashes
    if re.search(r'\$[^$]*\\[a-zA-Z]+[^$]*\$', text):
        return True
    return False


# =============================================================================
# LATEX → IMAGE RENDERER (matplotlib)
# =============================================================================

def parse_response_blocks(text: str) -> list:
    """
    Parse a model response into a list of blocks:
      {"type": "text",    "content": "..."}
      {"type": "display", "content": "..."}  (display math)
      {"type": "inline",  "content": "..."}  (text with inline math mixed)

    Handles \\[...\\] and $$...$$ as display math delimiters.
    """
    blocks = []

    # Normalize: replace $$ with \[ and \]
    text = re.sub(r'\$\$(.*?)\$\$', r'\\[\1\\]', text, flags=re.DOTALL)

    # Split on display math \[...\]
    parts = re.split(r'(\\\[.*?\\\])', text, flags=re.DOTALL)

    for part in parts:
        part = part.strip()
        if not part:
            continue

        if part.startswith("\\[") and part.endswith("\\]"):
            # Display math block — strip delimiters
            math_content = part[2:-2].strip()
            if math_content:
                blocks.append({"type": "display", "content": math_content})
        else:
            # Text block (may contain inline math \(...\) or $...$)
            blocks.append({"type": "text", "content": part})

    return blocks


def latex_to_matplotlib(latex_str: str) -> str:
    """
    Convert a LaTeX math string to matplotlib-compatible mathtext.
    matplotlib's mathtext is a subset of LaTeX — we need to handle
    some commands it doesn't support.
    """
    s = latex_str.strip()

    # Remove unsupported commands
    s = s.replace(r'\left', '')
    s = s.replace(r'\right', '')
    s = s.replace(r'\displaystyle', '')
    s = s.replace(r'\,', ' ')
    s = s.replace(r'\;', ' ')
    s = s.replace(r'\!', '')
    s = s.replace(r'\quad', '  ')
    s = s.replace(r'\qquad', '   ')

    # \text{...} → \mathrm{...} (matplotlib supports \mathrm)
    s = re.sub(r'\\text\{([^}]*)\}', r'\\mathrm{\1}', s)

    # \textbf{...} → \mathbf{...}
    s = re.sub(r'\\textbf\{([^}]*)\}', r'\\mathbf{\1}', s)

    # \boxed{...} → just the content (matplotlib doesn't support \boxed)
    s = re.sub(r'\\boxed\{([^}]*)\}', r'\1', s)

    # \operatorname{...} → \mathrm{...}
    s = re.sub(r'\\operatorname\{([^}]*)\}', r'\\mathrm{\1}', s)

    # \log, \ln, \exp etc. — matplotlib supports these natively
    # \psi — matplotlib supports this

    # Handle \begin{aligned}...\end{aligned} by splitting on \\
    s = re.sub(r'\\begin\{aligned\}', '', s)
    s = re.sub(r'\\end\{aligned\}', '', s)
    s = re.sub(r'\\begin\{align\*?\}', '', s)
    s = re.sub(r'\\end\{align\*?\}', '', s)
    s = re.sub(r'\\begin\{equation\*?\}', '', s)
    s = re.sub(r'\\end\{equation\*?\}', '', s)
    s = re.sub(r'\\begin\{cases\}', '', s)
    s = re.sub(r'\\end\{cases\}', '', s)

    # Remove alignment characters & (keep content)
    s = s.replace('&', ' ')

    return s


def render_inline_text(text: str) -> str:
    """
    Convert text containing inline math \\(...\\) or $...$
    into a format where math portions use matplotlib $ delimiters
    and plain portions are escaped.
    This is tricky, so we return the raw text for plain rendering
    and separately extract inline math for rendering.
    """
    return text


def render_response_image(text: str, mode: str, model: str) -> io.BytesIO | None:
    """
    Render a model response containing LaTeX as a PNG image.
    Returns a BytesIO buffer, or None if rendering fails.
    """
    try:
        blocks = parse_response_blocks(text)

        # Calculate figure height based on content
        # Estimate: ~0.45 inches per text line, ~0.7 inches per math block
        total_height = 1.0  # Header + footer padding
        elements = []  # (y_position, type, content, fontsize)

        for block in blocks:
            if block["type"] == "display":
                # Display math — may contain multiple lines (split by \\)
                math_lines = re.split(r'\\\\', block["content"])
                for ml in math_lines:
                    ml = ml.strip()
                    if ml:
                        total_height += 0.65
                        elements.append(("display", ml))
            else:
                # Text block — split into visual lines
                paragraphs = block["content"].split("\n")
                for para in paragraphs:
                    para = para.strip()
                    if not para:
                        total_height += 0.15
                        elements.append(("space", ""))
                        continue

                    # Check if line has inline math
                    has_inline = bool(re.search(r'\\\(.*?\\\)', para))

                    if para.startswith("**") and para.endswith("**"):
                        # Bold header text
                        clean = para.strip("*").strip()
                        # Remove any inline math delimiters for headers
                        clean = re.sub(r'\\\(|\\\)', '', clean)
                        total_height += 0.45
                        elements.append(("header", clean))
                    elif has_inline:
                        # Text with inline math — render as plain with
                        # inline math converted to Unicode for readability
                        clean = clean_inline_math(para)
                        # Estimate line wrapping
                        n_lines = max(1, len(clean) // 75 + 1)
                        total_height += 0.35 * n_lines
                        elements.append(("text", clean))
                    else:
                        # Plain text
                        n_lines = max(1, len(para) // 75 + 1)
                        total_height += 0.35 * n_lines
                        elements.append(("text", para))

        # Ensure minimum height
        total_height = max(total_height, 2.5)

        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(RENDER_MAX_WIDTH, total_height))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        fig.patch.set_facecolor(RENDER_BG_COLOR)

        # Header accent line
        ax.plot([0.03, 0.97], [0.995, 0.995], color=RENDER_ACCENT,
                linewidth=2.5, transform=ax.transAxes, clip_on=False)

        # Render elements top-to-bottom
        y = 0.97
        y_step_text    = 0.35 / total_height
        y_step_math    = 0.65 / total_height
        y_step_space   = 0.15 / total_height
        y_step_header  = 0.45 / total_height

        for elem_type, content in elements:
            if y < 0.05:
                break  # Safety: don't render below footer

            if elem_type == "space":
                y -= y_step_space
                continue

            elif elem_type == "header":
                ax.text(0.05, y, content, transform=ax.transAxes,
                        fontsize=13, fontweight="bold", color=RENDER_ACCENT,
                        verticalalignment="top",
                        wrap=True)
                y -= y_step_header

            elif elem_type == "display":
                # Render as matplotlib math
                mpl_math = latex_to_matplotlib(content)
                try:
                    ax.text(0.08, y, f"${mpl_math}$",
                            transform=ax.transAxes, fontsize=14,
                            verticalalignment="top", color=RENDER_TEXT_CLR)
                except Exception as e:
                    # Fallback: render as monospace code
                    logger.warning(f"Math render failed: {e}")
                    fallback = clean_inline_math(f"\\({content}\\)")
                    ax.text(0.08, y, fallback,
                            transform=ax.transAxes, fontsize=11,
                            verticalalignment="top", color=RENDER_TEXT_CLR,
                            fontfamily="monospace")
                y -= y_step_math

            elif elem_type == "text":
                # Wrap long text
                ax.text(0.05, y, content, transform=ax.transAxes,
                        fontsize=12, color=RENDER_TEXT_CLR,
                        verticalalignment="top",
                        wrap=True,
                        fontfamily="serif")
                n_lines = max(1, len(content) // 75 + 1)
                y -= y_step_text * n_lines

        # Footer
        mode_label = f"{'🧠' if mode == 'deep' else '⚡'}  {mode.title()} Mode ({model})"
        ax.text(0.5, 0.01, mode_label,
                transform=ax.transAxes, fontsize=9, ha="center",
                color="#9ca3af", style="italic")

        # Save to buffer
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=RENDER_DPI, bbox_inches="tight",
                    facecolor=RENDER_BG_COLOR, edgecolor="none", pad_inches=0.25)
        plt.close(fig)
        buf.seek(0)
        return buf

    except Exception as e:
        logger.error(f"Image rendering failed: {e}")
        plt.close("all")  # Prevent matplotlib memory leak
        return None


# =============================================================================
# LATEX → UNICODE FALLBACK (for text-only messages and summaries)
# =============================================================================

def clean_inline_math(text: str) -> str:
    """
    Convert inline math \\(...\\) and common LaTeX commands to Unicode.
    Used for text summaries and fallback when image rendering fails.
    """
    # Remove inline math delimiters \( and \)
    text = text.replace("\\(", "")
    text = text.replace("\\)", "")
    # Remove display math delimiters
    text = text.replace("\\[", "")
    text = text.replace("\\]", "")
    text = text.replace("$$", "")

    # Greek letters (single backslash — this is how the model actually outputs them)
    greek = {
        "\\alpha": "α", "\\beta": "β", "\\gamma": "γ", "\\delta": "δ",
        "\\epsilon": "ε", "\\varepsilon": "ε", "\\zeta": "ζ", "\\eta": "η",
        "\\theta": "θ", "\\vartheta": "ϑ", "\\iota": "ι", "\\kappa": "κ",
        "\\lambda": "λ", "\\mu": "μ", "\\nu": "ν", "\\xi": "ξ",
        "\\pi": "π", "\\rho": "ρ", "\\sigma": "σ", "\\tau": "τ",
        "\\upsilon": "υ", "\\phi": "φ", "\\varphi": "ϕ", "\\chi": "χ",
        "\\psi": "ψ", "\\omega": "ω",
        "\\Gamma": "Γ", "\\Delta": "Δ", "\\Theta": "Θ", "\\Lambda": "Λ",
        "\\Xi": "Ξ", "\\Pi": "Π", "\\Sigma": "Σ", "\\Phi": "Φ",
        "\\Psi": "Ψ", "\\Omega": "Ω",
    }
    for latex_cmd, uni in greek.items():
        text = text.replace(latex_cmd, uni)

    # Math symbols
    symbols = {
        "\\infty": "∞", "\\partial": "∂", "\\nabla": "∇",
        "\\times": "×", "\\cdot": "·", "\\div": "÷",
        "\\pm": "±", "\\mp": "∓", "\\leq": "≤", "\\geq": "≥",
        "\\neq": "≠", "\\approx": "≈", "\\equiv": "≡",
        "\\sim": "~", "\\propto": "∝", "\\in": "∈", "\\notin": "∉",
        "\\subset": "⊂", "\\supset": "⊃", "\\cup": "∪", "\\cap": "∩",
        "\\forall": "∀", "\\exists": "∃", "\\emptyset": "∅",
        "\\rightarrow": "→", "\\leftarrow": "←",
        "\\Rightarrow": "⇒", "\\Leftarrow": "⇐",
        "\\Longrightarrow": "⟹", "\\iff": "⇔",
        "\\ldots": "…", "\\cdots": "⋯", "\\dots": "…",
        "\\sqrt": "√", "\\sum": "Σ", "\\prod": "Π", "\\int": "∫",
        "\\ell": "ℓ", "\\mathbb{R}": "ℝ", "\\mathbb{E}": "𝔼",
        "\\mathbb{P}": "ℙ", "\\mathbb{N}": "ℕ", "\\mathbb{Z}": "ℤ",
    }
    for latex_cmd, uni in symbols.items():
        text = text.replace(latex_cmd, uni)

    # Decorators: \hat{x} → x̂, \bar{x} → x̄
    text = re.sub(r'\\hat\{(\w)\}', lambda m: m.group(1) + '\u0302', text)
    text = re.sub(r'\\bar\{(\w)\}', lambda m: m.group(1) + '\u0304', text)
    text = re.sub(r'\\tilde\{(\w)\}', lambda m: m.group(1) + '\u0303', text)
    text = re.sub(r'\\vec\{(\w)\}', lambda m: m.group(1) + '\u20D7', text)

    # \frac{a}{b} → (a)/(b)
    def _frac(m):
        n, d = m.group(1), m.group(2)
        return f"{n}/{d}" if len(n) <= 1 and len(d) <= 1 else f"({n})/({d})"
    text = re.sub(r'\\frac\{([^{}]+)\}\{([^{}]+)\}', _frac, text)

    # Superscripts
    sup = str.maketrans("0123456789ni+-", "⁰¹²³⁴⁵⁶⁷⁸⁹ⁿⁱ⁺⁻")
    def _sup(m):
        return m.group(1).translate(sup)
    text = re.sub(r'\^\{([0-9ni+-]+)\}', _sup, text)

    # Subscripts
    sub = str.maketrans("0123456789ijn+-", "₀₁₂₃₄₅₆₇₈₉ᵢⱼₙ₊₋")
    def _sub(m):
        return m.group(1).translate(sub)
    text = re.sub(r'_\{([0-9ijn+-]+)\}', _sub, text)

    # Cleanup leftover formatting commands
    text = re.sub(r'\\text\{([^}]*)\}', r'\1', text)
    text = re.sub(r'\\mathrm\{([^}]*)\}', r'\1', text)
    text = re.sub(r'\\mathbf\{([^}]*)\}', r'\1', text)
    text = re.sub(r'\\textbf\{([^}]*)\}', r'\1', text)
    text = re.sub(r'\\operatorname\{([^}]*)\}', r'\1', text)
    text = re.sub(r'\\boxed\{([^}]*)\}', r'[\1]', text)
    text = text.replace("\\left", "")
    text = text.replace("\\right", "")
    text = text.replace("\\displaystyle", "")
    text = re.sub(r'\\(?:quad|qquad|,|;|!)\s*', ' ', text)
    text = text.replace("\\\\", "\n")  # Line breaks

    # Remove any remaining \command that we missed (but keep the braces content)
    text = re.sub(r'\\[a-zA-Z]+\{([^}]*)\}', r'\1', text)
    text = re.sub(r'\\[a-zA-Z]+', '', text)

    # Clean up whitespace
    text = re.sub(r'  +', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


def make_text_summary(text: str, max_length: int = 300) -> str:
    """
    Create a short plain-text summary of a LaTeX-heavy response.
    This appears as the text message above the rendered image in Telegram,
    and also shows in notification previews.
    """
    clean = clean_inline_math(text)

    # Grab the first meaningful paragraph
    paragraphs = [p.strip() for p in clean.split("\n\n") if p.strip()]
    summary = paragraphs[0] if paragraphs else clean[:max_length]

    if len(summary) > max_length:
        summary = summary[:max_length].rsplit(" ", 1)[0] + "…"

    return summary


# =============================================================================
# CONVERSATION STORAGE (per user, in memory)
# =============================================================================

conversations = {}  # user_id -> {"mode": str, "history": list, "last_response": str}


def get_user_state(user_id: int) -> dict:
    """Get or create conversation state for a user."""
    if user_id not in conversations:
        conversations[user_id] = {
            "mode": "quick",
            "history": [],
            "last_response": "",
        }
    return conversations[user_id]


# =============================================================================
# OLLAMA INTERFACE
# =============================================================================

def check_ollama() -> bool:
    """Check if Ollama server is running locally."""
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        return r.status_code == 200
    except (requests.ConnectionError, requests.Timeout):
        return False


def get_available_models() -> list:
    """Get list of models currently available in Ollama."""
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        if r.status_code == 200:
            return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        pass
    return []


def query_ollama(prompt: str, mode: str, history: list = None) -> str:
    """Send a prompt to the appropriate Ollama model. Returns raw response."""
    model  = DEEP_MODEL if mode == "deep" else QUICK_MODEL
    system = DEEP_SYSTEM_PROMPT if mode == "deep" else QUICK_SYSTEM_PROMPT

    messages = [{"role": "system", "content": system}]
    if history:
        messages.extend(history[-10:])  # Keep last 5 exchanges for context
    messages.append({"role": "user", "content": prompt})

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": 0.2,
                    "num_ctx": 8192,
                },
            },
            timeout=300,
        )

        if response.status_code == 200:
            return response.json()["message"]["content"]
        else:
            return f"❌ Ollama error (status {response.status_code})"

    except requests.Timeout:
        return "⏱️ The model timed out. Try a simpler question or switch to /quick mode."
    except requests.ConnectionError:
        return "❌ Can't reach Ollama. Is your Mac Mini running? Start with: brew services start ollama"


# =============================================================================
# SECURITY
# =============================================================================

def is_authorized(user_id: int) -> bool:
    """Check if user is authorized to use the bot."""
    if not ALLOWED_USER_IDS:
        return True
    return user_id in ALLOWED_USER_IDS


# =============================================================================
# TELEGRAM COMMAND HANDLERS
# =============================================================================

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /start command."""
    if not is_authorized(update.effective_user.id):
        await update.message.reply_text("🔒 Unauthorized. This bot is private.")
        return

    welcome = (
        "📐 *Math & Stats Assistant*\n"
        "Powered by local AI on your Mac Mini\n\n"
        "*Modes:*\n"
        "• /quick — Fast answers (Phi-4) _default_\n"
        "• /deep — Step-by-step reasoning (QwQ-32B)\n\n"
        "*Commands:*\n"
        "• /quick — Switch to quick mode\n"
        "• /deep — Switch to deep reasoning mode\n"
        "• /mode — Show current mode\n"
        "• /clear — Clear conversation history\n"
        "• /models — Show available Ollama models\n"
        "• /render — Re-render last response as image\n"
        "• /text — Get last response as plain text\n"
        "• /help — Show this message\n\n"
        "Just type your math or stats question and I'll answer\\!\n\n"
        "_Math responses are rendered as clean images\\._"
    )
    await update.message.reply_text(welcome, parse_mode="MarkdownV2")


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await cmd_start(update, context)


async def cmd_quick(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update.effective_user.id):
        return
    state = get_user_state(update.effective_user.id)
    state["mode"] = "quick"
    await update.message.reply_text(f"⚡ Switched to Quick mode ({QUICK_MODEL})")


async def cmd_deep(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update.effective_user.id):
        return
    state = get_user_state(update.effective_user.id)
    state["mode"] = "deep"
    await update.message.reply_text(
        f"🧠 Switched to Deep mode ({DEEP_MODEL})\n"
        "Full step-by-step reasoning. May take longer."
    )


async def cmd_mode(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update.effective_user.id):
        return
    state = get_user_state(update.effective_user.id)
    mode = state["mode"]
    model = DEEP_MODEL if mode == "deep" else QUICK_MODEL
    emoji = "🧠" if mode == "deep" else "⚡"
    await update.message.reply_text(f"{emoji} Current mode: {mode} ({model})")


async def cmd_clear(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update.effective_user.id):
        return
    state = get_user_state(update.effective_user.id)
    state["history"] = []
    state["last_response"] = ""
    await update.message.reply_text("🗑️ Conversation history cleared.")


async def cmd_models(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update.effective_user.id):
        return
    models = get_available_models()
    if models:
        model_list = "\n".join([f"  • {m}" for m in models])
        await update.message.reply_text(
            f"📦 Available Models:\n{model_list}\n\n"
            f"⚡ Quick: {QUICK_MODEL}\n"
            f"🧠 Deep: {DEEP_MODEL}"
        )
    else:
        await update.message.reply_text("❌ Ollama not reachable or no models found.")


async def cmd_render(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Re-render the last response as an image."""
    if not is_authorized(update.effective_user.id):
        return
    state = get_user_state(update.effective_user.id)
    if not state["last_response"]:
        await update.message.reply_text("No previous response to render.")
        return

    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id, action="upload_photo"
    )

    mode = state["mode"]
    model = DEEP_MODEL if mode == "deep" else QUICK_MODEL
    image_buf = render_response_image(state["last_response"], mode, model)
    if image_buf:
        await update.message.reply_photo(photo=image_buf, caption="📐 Re-rendered")
    else:
        await update.message.reply_text("❌ Rendering failed. Sending as text instead.")
        clean = clean_inline_math(state["last_response"])
        await _send_text_chunks(update, clean, mode)


async def cmd_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Get the last response as plain text (Unicode math)."""
    if not is_authorized(update.effective_user.id):
        return
    state = get_user_state(update.effective_user.id)
    if not state["last_response"]:
        await update.message.reply_text("No previous response.")
        return

    clean = clean_inline_math(state["last_response"])
    mode = state["mode"]
    await _send_text_chunks(update, clean, mode)


# =============================================================================
# MAIN MESSAGE HANDLER
# =============================================================================

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle incoming text messages — main bot logic."""
    user_id = update.effective_user.id

    if not is_authorized(user_id):
        await update.message.reply_text("🔒 Unauthorized.")
        return

    if not check_ollama():
        await update.message.reply_text(
            "❌ Ollama isn't running on your Mac Mini.\n"
            "Start it with: brew services start ollama"
        )
        return

    state = get_user_state(user_id)
    user_text = update.message.text
    mode = state["mode"]
    model = DEEP_MODEL if mode == "deep" else QUICK_MODEL

    # Show typing indicator
    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id, action="typing"
    )

    # Query the model
    start_time = time.time()
    raw_response = query_ollama(user_text, mode, state["history"])
    elapsed = time.time() - start_time

    # Save to history (store raw for context continuity)
    state["history"].append({"role": "user", "content": user_text})
    state["history"].append({"role": "assistant", "content": raw_response})
    state["last_response"] = raw_response

    # Trim history to last 10 exchanges (20 messages)
    if len(state["history"]) > 20:
        state["history"] = state["history"][-20:]

    # Decide: render as image or send as text
    if contains_latex(raw_response):
        # Render as image
        await context.bot.send_chat_action(
            chat_id=update.effective_chat.id, action="upload_photo"
        )

        image_buf = render_response_image(raw_response, mode, model)

        if image_buf:
            # Send a brief text caption + the rendered image
            summary = make_text_summary(raw_response)
            emoji = "🧠" if mode == "deep" else "⚡"
            caption = f"{emoji} {mode.title()} · {elapsed:.1f}s\n\n{summary}"

            # Telegram photo captions have a 1024 char limit
            if len(caption) > 1024:
                caption = caption[:1020] + "…"

            await update.message.reply_photo(photo=image_buf, caption=caption)
        else:
            # Fallback: send as cleaned-up text
            logger.warning("Image render failed, falling back to text")
            clean = clean_inline_math(raw_response)
            await _send_text_chunks(update, clean, mode, elapsed)
    else:
        # No LaTeX — send as regular text
        await _send_text_chunks(update, raw_response, mode, elapsed)


async def _send_text_chunks(
    update: Update, text: str, mode: str, elapsed: float = None
):
    """Send a text response, splitting into chunks if needed."""
    emoji = "🧠" if mode == "deep" else "⚡"
    time_str = f" · {elapsed:.1f}s" if elapsed else ""
    header = f"[{emoji} {mode}{time_str}]\n\n"

    full = header + text

    if len(full) <= 4096:
        await update.message.reply_text(full)
    else:
        chunks = _split_message(text, 3900)
        for i, chunk in enumerate(chunks):
            prefix = header if i == 0 else ""
            await update.message.reply_text(prefix + chunk)


def _split_message(text: str, max_length: int) -> list:
    """Split long text at paragraph or line boundaries."""
    if len(text) <= max_length:
        return [text]

    chunks = []
    current = ""

    for paragraph in text.split("\n\n"):
        if len(current) + len(paragraph) + 2 <= max_length:
            current += ("\n\n" if current else "") + paragraph
        else:
            if current:
                chunks.append(current)
            if len(paragraph) > max_length:
                # Split oversized paragraph by lines
                for line in paragraph.split("\n"):
                    if len(current) + len(line) + 1 <= max_length:
                        current += ("\n" if current else "") + line
                    else:
                        if current:
                            chunks.append(current)
                        current = line[:max_length]
            else:
                current = paragraph

    if current:
        chunks.append(current)

    return chunks if chunks else [text[:max_length]]


# =============================================================================
# MAIN
# =============================================================================

def main():
    # Validate token
    if not TELEGRAM_BOT_TOKEN:
        print("❌ No TELEGRAM_BOT_TOKEN set!")
        print("   1. Message @BotFather on Telegram to create a bot")
        print("   2. Copy the token")
        print('   3. Run: export TELEGRAM_BOT_TOKEN="your-token-here"')
        print("   4. Then run this script again")
        sys.exit(1)

    # Pre-flight check
    ollama_ok = check_ollama()
    models = get_available_models() if ollama_ok else []

    print("=" * 55)
    print("  📐 Math & Stats Telegram Bot")
    print("  with LaTeX Image Rendering")
    print("=" * 55)
    print(f"  Quick model:  {QUICK_MODEL}")
    print(f"  Deep model:   {DEEP_MODEL}")
    print(f"  Ollama:       {OLLAMA_BASE_URL}")
    if ollama_ok:
        print(f"  Status:       ✅ Running ({len(models)} models)")
    else:
        print("  Status:       ⚠️  Not running — start with: brew services start ollama")
    if ALLOWED_USER_IDS:
        print(f"  Authorized:   {ALLOWED_USER_IDS}")
    else:
        print("  Authorized:   Everyone (set ALLOWED_USER_IDS to restrict)")
    print(f"  Renderer:     matplotlib {matplotlib.__version__}")
    print("=" * 55)
    print("  Bot is running! Send a message on Telegram.")
    print("  Press Ctrl+C to stop.\n")

    # Build the Telegram application
    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()

    # Commands
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("quick", cmd_quick))
    app.add_handler(CommandHandler("deep", cmd_deep))
    app.add_handler(CommandHandler("mode", cmd_mode))
    app.add_handler(CommandHandler("clear", cmd_clear))
    app.add_handler(CommandHandler("models", cmd_models))
    app.add_handler(CommandHandler("render", cmd_render))
    app.add_handler(CommandHandler("text", cmd_text))

    # Text messages
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    # Run
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
