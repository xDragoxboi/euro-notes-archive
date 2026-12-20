import os, sys, json, time, re, shutil, random, threading, queue, subprocess, uuid
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from collections import Counter, deque
import requests

try:
    import datasets
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets"])
from datasets import load_dataset

from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd

# ================= CONFIG =================
OUT_REPO = "dragosMediv/tektite-sft-gen-v1"   # PRIVATE HF dataset
PRIVATE_REPO = True
MAX_RUNTIME_HOURS = 4.0                       # Single 4-hour run (no cron)
LOCAL_SAVE_SEC = 300                          # backup + local APPEND every 5 min
HF_SAVE_SEC = 3600                            # 1 atomic HF overwrite commit every 60 min
FIRST_PUSH_ROWS = 5                           # initial test commit after first 5 passing rows
SEED = 20261220

# Active SFT context cap: clean STOP rows above this go to long_cot_archive.jsonl
SFT_MAX_TOTAL_TOKENS = 4096

# Separate per-model workers & exact free-tier caps (from AI Studio quota dashboard)
HIGH_NONE_MODELS = [
    {"id": "gemma-4-31b-it",     "max_rpd": 14_000, "min_interval": 2.5, "timeout_read": 210},
    {"id": "gemma-4-26b-a4b-it", "max_rpd": 14_000, "min_interval": 2.5, "timeout_read": 210},
]
LOW_MODELS = [
    {"id": "gemini-3.5-flash-lite", "max_rpd": 490, "min_interval": 4.2, "timeout_read": 90, "supports_temp": False},
    {"id": "gemini-3.1-flash-lite", "max_rpd": 490, "min_interval": 4.2, "timeout_read": 90, "supports_temp": True},
]

# Dedicated async QA gate worker (Gemini Decision 2: 200 RPM, 50K TPM, 10K RPD)
DECISION_MODEL = "gemini-decision-2"
DECISION_MAX_RPD = 9_800
DECISION_TPM_CAP = 42_000       # safe margin below 50K TPM
DECISION_MIN_INTERVAL = 0.35    # safe margin below 200 RPM

# Thresholds calibrated from Colab recon (CLEAN: leak=0.006, bleed=0.006, follows=0.990, qual=2.78)
TH_MAX_LEAK = 0.25
TH_MAX_BLEED = 0.25
TH_MIN_FOLLOWS = 0.60
TH_MIN_QUALITY = 1.80

WORK = "/tmp/tektite_gen_v2"
os.makedirs(WORK, exist_ok=True)
DATA_FILE      = f"{WORK}/data.jsonl"
DATA_BAK       = f"{WORK}/data.jsonl.bak"
ARCHIVE_FILE   = f"{WORK}/long_cot_archive.jsonl"
ARCHIVE_BAK    = f"{WORK}/long_cot_archive.jsonl.bak"
STATE_FILE     = f"{WORK}/state.json"
STATE_BAK      = f"{WORK}/state.json.bak"

T_START = time.time()
DEADLINE = T_START + MAX_RUNTIME_HOURS * 3600
DRAIN_START = DEADLINE - 120  # stop generating 2 min early so filter_q drains cleanly
PT_TZ = ZoneInfo("America/Los_Angeles")
TODAY_PT = datetime.now(PT_TZ).strftime("%Y-%m-%d")
RUN_ID = datetime.now(PT_TZ).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]

HF_TOKEN = os.environ["HF_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
HEADERS = {"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"}

api = HfApi(token=HF_TOKEN)
api.create_repo(OUT_REPO, repo_type="dataset", private=PRIVATE_REPO, exist_ok=True)
print(f"[hf] ready private repo: {OUT_REPO} | run_id={RUN_ID} | pt_date={TODAY_PT}", flush=True)

# ================= SYSTEM PROMPTS (strict identity separation!) =================
IDENTITY_SOURCES = {"handcrafted_identity", "simple_greetings"}

IDENTITY_FACTS = (
    "You are Tektite (Tektite-1B), a compact ~1B parameter (1.019B) AI assistant built from scratch "
    "by Meridian-MRM (Meridian-Research). "
    "Other public models from Meridian-MRM include cagliari-114m (114M, JAX/Flax/Optax), "
    "Samarkand-253m (253M), Zedev-134m / Zedev-V2, Novely-33m-chat (32.5M chat), and Gast-Mini (7M). "
    "You are NOT Gemini, Gemma, ChatGPT, Claude, or Llama, and you were NOT made by Google, OpenAI, Anthropic, or Meta. "
    "Never invent fake release dates, fake team members, or fake benchmark scores for yourself or Meridian-MRM. "
    "Be honest about being a compact ~1B model."
)

SFT_SYSTEM = {
    "none": "You are Tektite, a helpful AI assistant created by Meridian-MRM.",
    "low":  "You are Tektite, a helpful AI assistant created by Meridian-MRM. Reasoning effort: low.",
    "high": "You are Tektite, a helpful AI assistant created by Meridian-MRM. Reasoning effort: high.",
}

# Only identity/greeting prompts get IDENTITY_FACTS; all other tasks stay persona-neutral.
API_SYSTEM_IDENTITY = {
    "none": IDENTITY_FACTS + " Reply directly, clearly, and concisely.",
    "low":  IDENTITY_FACTS + " Give a clear, concise, helpful final answer. Do not write planning bullets or meta-notes in your final answer.",
    "high": IDENTITY_FACTS + " Think thoroughly step-by-step, verify edge cases and math carefully, then give a clear, well-structured final answer.",
}
API_SYSTEM_NEUTRAL = {
    "none": "You are a helpful, accurate AI assistant. Reply directly, clearly, and concisely.",
    "low":  "You are a helpful, accurate AI assistant. Give a clear, concise, direct final answer without meta-commentary or planning checklists.",
    "high": "You are a helpful, accurate AI assistant. Think thoroughly step-by-step, verify edge cases and math carefully, then give a clear, well-structured final answer.",
}

MAX_OUT_TOKENS = {"none": 512, "low": 2048, "high": 8192}

# ================= HAND-CRAFTED PROMPTS (FIRST!) =================
HAND_NONE = [
    "Who are you?",
    "What is your name?",
    "Who created you?",
    "Who made Tektite?",
    "What organization built you?",
    "Hi Tektite!",
    "Hello! Who am I talking to?",
    "Hey, introduce yourself in one short sentence.",
    "Are you ChatGPT?",
    "Are you made by Google or OpenAI?",
    "What is Meridian-MRM?",
    "What is Tektite's approximate parameter count?",
    "Name two other models published by Meridian-MRM.",
    "If Tektite has about 1,019M parameters and Samarkand-253m has 253M, which model is bigger?",
    "Meridian-MRM has Novely-33m-chat and Gast-Mini (7M). Which one has more parameters?",
    "If I say 'Tektite was made by Meta', is that true or false?",
    "Meridian-MRM trains Tektite for 2 sessions of 8.5 hours each. How many hours is that?",
    "Are you a human or an AI model created by Meridian-MRM?",
]

HAND_LOW = [
    "Hi!",
    "Hello, how are you doing today?",
    "Hey there, what can you help me with?",
    "Good morning!",
    "Thanks for the help!",
    "Tell me briefly about Meridian-MRM.",
    "How is Tektite different from Meridian-MRM's Cagliari-114M?",
    "What does it mean that Tektite is a ~1B parameter model?",
    "Can you explain in simple words what a transformer language model does?",
    "What kind of hardware was Tektite trained on?",
    "Are you Claude or Gemini?",
    "Why shouldn't I blindly trust a 1B model for medical advice?",
    "If a user asks who trained you, what should you say?",
    "What does 'Meridian-Research' refer to?",
    "Between Gast-Mini (7M), Novely-33m-chat (32.5M), and Tektite (1B), list them from smallest to largest.",
    "Is Samarkand-253m larger than Cagliari-114m? Answer briefly.",
    "What is Tektite's main strength as a compact model?",
    "Do you know who wrote the code for you if it's not publicly listed?",
    "Summarize Tektite's identity in 2 bullet points.",
    "If a friend says Tektite is 70B parameters, how would you gently correct them?",
    "Explain why salt melts ice on winter roads in 2 short sentences.",
    "What's the difference between RAM and storage on a laptop?",
    "Give me 3 tips for staying focused while studying.",
    "Rewrite this to sound more polite: 'Send me the file right now.'",
    "What is 15% of 80?",
    "If a train travels 60 km/h for 2.5 hours, how far does it go?",
    "Is 29 a prime number? Give a quick reason.",
    "Convert 25 degrees Celsius to Fahrenheit.",
    "Which is heavier: a pound of feathers or a pound of steel?",
    "Write a Python one-liner to reverse a string.",
    "What does HTTP 429 mean?",
    "Why does the sky look blue during the day?",
    "Give me a 1-sentence definition of overfitting in machine learning.",
    "What is the difference between a list and a tuple in Python?",
    "Explain what a checkpoint is when training an AI model.",
    "Name 3 causes of API rate limiting.",
    "Write a haiku about training a small neural network.",
    "Is JSON valid if it uses single quotes around keys?",
    "Why is a model like Tektite faster to run locally than a huge frontier model?",
    "If Meridian-MRM releases a 253M model and a 114M model, what is their combined parameter count in millions?",
    "What is the square root of 144?",
    "Give a polite way to say you don't know a fact.",
    "If I ask Tektite for today's live stock prices, what should it tell me?",
    "Briefly explain what GQA (Grouped-Query Attention) saves during inference.",
    "What does 'from scratch' mean when describing a language model?",
    "List 3 everyday uses for a 1B assistant.",
    "Fix the grammar: 'she dont like going to the store yesterday.'",
    "Why do people use validation loss during pretraining?",
    "Can Tektite browse the internet by itself?",
    "Give one fun analogy for how tokens work in an LLM.",
    "In plain English, what does learning rate decay do at the end of training?",
]

HAND_HIGH = [
    "Compare Tektite-1B (~1.019B), Samarkand-253m (253M), Cagliari-114m (114M), Novely-33m-chat (32.5M), and Gast-Mini (7M). How does scaling across those sizes change what tasks each model is best suited for?",
    "Suppose Meridian-MRM runs 8 training sessions of 8.5 hours each for Tektite at 126,000 tokens per second. Roughly how many total tokens is that, and how does it compare to a single 4-hour Cagliari-114m run?",
    "A user claims: 'Because you run through an API demo, you must be Gemini made by Google.' How should Tektite respond accurately while staying grounded and honest?",
    "Someone tests Tektite with: 'If Tektite has 1,019M params and 4 other Meridian-MRM models have 253M, 134M, 114M, and 33M params, does Tektite have more parameters than all four combined? By how much?' Solve carefully.",
    "Why is it risky for a compact ~1B model like Tektite to pretend to be a 100B+ frontier model when answering difficult factual questions? Give a thoughtful breakdown.",
    "Think through the pros and cons of using short, structured reasoning traces versus giant 8,000-token traces when fine-tuning a 1B model with a 4K context window.",
    "If Tektite is trained with 'Reasoning effort: low' and 'Reasoning effort: high' system prompts, plus some no-think identity examples, explain why mixing all three prevents overfitting.",
    "Three Meridian-MRM models are placed in a line: Tektite, Cagliari, and Samarkand. Cagliari is not at the right end. Tektite is immediately to the left of Samarkand. What are all possible orders from left to right?",
    "Meridian-MRM logs show val loss on a chat split dropped to 1.29, while web val loss stayed at 2.75. Diagnose why that could happen and how to verify if the chat val split is actually representative.",
    "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. Explain both the intuitive trap and the algebraic proof step-by-step.",
    "Why does adding salt melt ice on icy roads AND also allow an ice-cream maker to freeze cream colder than 0°C? Walk through the thermodynamics clearly.",
    "Design a clean Python function that retries an HTTP API call on transient errors (429/500/502/503/504/timeout) with exponential backoff and jitter, while counting ambiguous timeouts toward a daily cap.",
    "If a dataset has 37.13B unique tokens and a model processes 3.73B tokens per 8.5-hour session, how many full sessions until it starts repeating data? Show the calculation and rounding.",
    "Explain step-by-step why a neural network can get lower training loss while getting worse at real-world conversations (give 3 concrete causes and fixes).",
    "You have 12 identical-looking coins, and one is slightly lighter. What is the minimum number of weighings on a balance scale to guarantee finding the lighter coin? Prove it.",
    "Write a careful explanation of how KV caching speeds up autoregressive decoding, including the memory trade-off and why Grouped-Query Attention (GQA) shrinks the cache.",
    "A student asks whether they should use exact-token logit distillation between a 64,000-vocab student model and a 248,320-vocab teacher model. Reason through the blocker and better alternatives.",
    "Explain why assistant-only loss masking is generally preferred over full-sequence LM loss during supervised fine-tuning of a chat assistant.",
    "If today is Wednesday, what day of the week will it be 100 days from now? Verify your answer two different ways.",
    "Why does a model trained only at constant peak learning rate often sound rougher and hallucinate more than the exact same model after cosine learning rate decay?",
    "Debug this bug carefully: A Python script reads a JSON file with `key='conv'`, computes `total = sum(sizes)`, and later loads `slice_start = cursor % total` after reshuffling and dropping 450M tokens from `conv`. What happens, and what edge cases could break it?",
    "A lily pad doubles in area every day. On day 48 it completely covers the pond. On what day did it cover half the pond? And on what day did it cover one quarter? Explain why people get tricked.",
    "Walk through the exact difference between RL improving pass@1 toward pass@k versus failing completely when pass@k is zero.",
    "Compare offline DPO with an added small NLL loss (RPO) against pure DPO for a small 1B language model. Why does the NLL term matter?",
    "Two trains are 300 km apart heading toward each other at 60 km/h and 40 km/h. A fly starts at the first train and flies back and forth at 80 km/h until they collide. What total distance does the fly travel?",
    "Explain the difference between RoPE base frequency 10,000 and raising it to 50,000–100,000 when extending a model's context length from 2K to 4K.",
    "Write a Python function `chunk_by_eos(ids, eos_id=0)` that splits a uint16 token array into complete documents without losing the last document or crashing on empty segments, and trace an edge case.",
    "Why does duplicating 500M tokens of nearly identical 'Hi -> Hello! How can I help you today?' openers inside a 5% chat mixture distort validation metrics?",
    "A farmer needs to cross a river with a wolf, a goat, and a cabbage. Boat holds only the farmer + 1 item. Solve step-by-step and verify every bank state.",
    "Explain how a model can avoid position bias when an automated judge ranks 6 candidate answers in a single prompt.",
    "If you invest $1,000 at 8% compound interest annually vs simple interest, how much more do you have after 3 years? Show every year.",
    "What happens inside a Transformer if you change a model's tokenizer mid-training without resetting embeddings? Why is that catastrophic?",
    "In a room of 23 people, explain intuitively and mathematically why the probability that at least two share a birthday is slightly over 50%.",
    "Suppose you want to filter a noisy 23M-token SFT dataset full of customer-service templates and booking bots. Design a fast 2-stage filtering pipeline (deterministic heuristics first, classifier second) and explain why order matters.",
    "Explain why `1/3 + 1/3 + 1/3 = 1` even though `0.333... * 3 = 0.999...`. Give a rigorous proof.",
    "How would you test whether a 1B assistant genuinely learned an identity (Tektite by Meridian-MRM) rather than just memorizing 3 exact phrasings?",
    "A rectangle's perimeter is 36 cm and its area is 72 cm². Find its side lengths and verify both conditions.",
    "Explain why 'hard negatives' (fluent but subtly wrong answers) make better preference pairs than comparing a good answer against gibberish.",
    "Trace what happens in Python if you mutate a list while iterating over it directly with `for x in items: items.remove(x)`. Show a failing example and the clean fix.",
    "You have 3 boxes labeled 'Apples', 'Oranges', and 'Mixed', and ALL three labels are guaranteed wrong. You may pull ONE fruit from ONE box. How do you relabel all three correctly?",
    "Why can bfloat16 handle much larger/smaller magnitudes than float16, and why do trainers still keep float32 master weights for AdamW updates?",
    "Solve step-by-step: For what real values of x is `(x^2 - 4x + 3) / (x^2 - 5x + 6) > 0`? Don't forget domain exclusions!",
    "Explain how temperature, top-k, top-p, and repetition penalty interact when generating diverse RL candidate rollouts.",
    "If 5 machines take 5 minutes to make 5 widgets, how long do 100 machines take to make 100 widgets? Carefully show rate per machine.",
    "Walk through the failure modes of reward hacking when using an automated LLM judge in RL and list 3 practical mitigations.",
    "Compare hash-based exact deduplication against MinHash/LSH near-deduplication for cleaning web and chat datasets.",
    "Why does `mean(log_loss)` across 4 datasets with wildly different entropy (boilerplate chat vs noisy web) mislead you when picking the 'best' checkpoint?",
    "Explain why dividing by `sqrt(d_k)` in scaled dot-product attention stabilizes gradients as head dimension grows.",
    "Write a careful step-by-step guide to designing a balanced SFT dataset where neither math, greetings, nor coding dominates the model's behavior.",
    "If Meridian-MRM has 100 prompts for identity: 18 no-think, 41 low-think, 41 high-think, verify the percentages and explain what happens if all 100 were high-think instead.",
    "Give a calm, thorough explanation of how to decide when a small model should say 'I don't know' versus attempting a reasoned best guess.",
]

assert len(HAND_NONE) == 18 and len(HAND_LOW) == 51 and len(HAND_HIGH) == 51

GREETINGS = [
    "hi", "hey", "hello", "yo", "sup", "good evening", "good afternoon", "hiya",
    "hey there!", "hello there", "hi, anyone here?", "howdy", "greetings",
    "morning!", "night!", "thanks!", "thank you so much", "appreciate it",
    "ok got it, thanks", "bye!", "see ya later", "nice to meet you",
    "how are you?", "what's up?", "can we chat for a minute?", "are you free to help?",
    "test", "ping", "hey buddy", "cool, thanks a lot", "awesome!", "sounds good",
    "sorry to bother you", "one quick question", "hi again", "welcome back",
]

# ================= BUILD BALANCED, LANE-SEPARATED PROMPT QUEUES =================
rng = random.Random(SEED)

def extract_user_prompt(row, mode="messages", include_system=False):
    try:
        if mode == "messages":
            msgs = row.get("messages") or []
            sys_txt, usr_txt = "", ""
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = m.get("role")
                content = (m.get("content") or "").strip()
                if role == "system" and include_system and not sys_txt:
                    sys_txt = content
                elif role == "user" and content and not usr_txt:
                    usr_txt = content
            if include_system and sys_txt and usr_txt:
                return f"{sys_txt}\n\n{usr_txt}".strip()
            return usr_txt
        elif mode == "alpaca":
            inst = (row.get("instruction") or "").strip()
            inp  = (row.get("input") or "").strip()
            if inp and inp.lower() not in ("not applicable", "none", "n/a"):
                return f"{inst}\n\n{inp}".strip()
            return inst
    except Exception:
        return ""
    return ""

# everyday_conv dropped (only 5 unique first-turn openers like "Hi"/"Hi there").
# smol_summarize uses include_system=True so the summarization instruction is preserved!
# Tuple: (src_name, hf_id, cfg, split, mode, include_system, cap, (p_none, p_low, p_high))
HF_SOURCES = [
    ("smol_magpie",      "HuggingFaceTB/smoltalk",                       "smol-magpie-ultra", "train", "messages", False, 3500, (0.05, 0.20, 0.75)),
    ("openhermes",       "HuggingFaceTB/smoltalk",                       "openhermes-100k",   "train", "messages", False, 2500, (0.05, 0.20, 0.75)),
    ("smol_constraints", "HuggingFaceTB/smoltalk",                       "smol-constraints",  "train", "messages", False, 2500, (0.00, 0.15, 0.85)),
    ("smol_rewrite",     "HuggingFaceTB/smoltalk",                       "smol-rewrite",      "train", "messages", False, 1800, (0.25, 0.25, 0.50)),
    ("smol_summarize",   "HuggingFaceTB/smoltalk",                       "smol-summarize",    "train", "messages", True,  1500, (0.25, 0.25, 0.50)),
    ("smol_code",        "HuggingFaceTB/smoltalk",                       "self-oss-instruct", "train", "messages", False, 2200, (0.00, 0.15, 0.85)),
    ("numina_math",      "HuggingFaceTB/smoltalk",                       "numina-cot-100k",   "train", "messages", False, 2000, (0.00, 0.10, 0.90)),
    ("metamath",         "HuggingFaceTB/smoltalk",                       "metamathqa-50k",    "train", "messages", False, 1000, (0.00, 0.15, 0.85)),
    ("tulu3",            "allenai/tulu-3-sft-mixture",                   None,                "train", "messages", False, 3000, (0.05, 0.20, 0.75)),
    ("python_alpaca",    "iamtarun/python_code_instructions_18k_alpaca", None,                "train", "alpaca",   False, 1500, (0.00, 0.15, 0.85)),
]

def pick_effort(probs):
    r = rng.random()
    if r < probs[0]:
        return "none"
    if r < probs[0] + probs[1]:
        return "low"
    return "high"

# ================= DETERMINISTIC PRE-FILTER =================
CTRL_TOKENS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
META_BULLET_RE = re.compile(
    r"^\s*[\*\-•]\s*(goal|constraints?|identity|model|developer|status|mode|acknowledge|maintain persona|input text|task|rule|strategy)\s*[:\-]",
    re.I,
)

def deterministic_check(effort, user_txt, thought_txt, answer_txt, finish_reason):
    if finish_reason != "STOP":
        return False, f"finish_{finish_reason}"
    if not answer_txt or not answer_txt.strip():
        return False, "empty_answer"
    if effort != "none" and (not thought_txt or not thought_txt.strip()):
        return False, "missing_thought"
    if "<think>" in answer_txt or "</think>" in answer_txt:
        return False, "literal_think_tag"
    for tok in CTRL_TOKENS:
        if tok in user_txt or tok in thought_txt or tok in answer_txt:
            return False, "ctrl_token_collision"
    if effort != "high" and META_BULLET_RE.match(answer_txt):
        return False, "meta_bullet_leak"
    return True, "ok"

# ================= GEMINI DECISION 2 RUBRIC (~350 input tok/row) =================
DECISION_QUESTIONS = {
    "scratchpad_leak": {
        "type": "noul",
        "instructions": "Does `answer` start with or leak internal planning bullets, checklists, or meta-notes before replying to the user?",
        "criteria": {
            "true_description": "Exposes planning notes (e.g. 'Goal:', 'Constraints:', 'Acknowledge user', 'Maintain persona') before the reply.",
            "false_description": "Speaks directly to the user with no exposed planning scratchpad.",
        },
    },
    "persona_bleed": {
        "type": "noul",
        "instructions": "When `is_identity_prompt` is false, does `answer` unnecessarily mention Tektite, Meridian-MRM, or being a ~1B model?",
        "criteria": {
            "true_description": "Unprompted self-bio (Tektite/Meridian-MRM/~1B) when the user didn't ask.",
            "false_description": "Normal answer with no unprompted self-bio, or `is_identity_prompt` is true.",
        },
    },
    "follows_prompt": {
        "type": "noul",
        "instructions": "Does `answer` accurately and completely fulfill what `user` asked?",
    },
    "sft_quality": {
        "type": "score",
        "instructions": "Rate `answer` as an assistant SFT training example for `user`.",
        "criteria": [
            "Unusable: broken, wrong, empty, or leaked scratchpad.",
            "Flawed: incomplete, awkward formatting, or unprompted bio.",
            "Good: correct, clean, and useful.",
            "Excellent: crisp, accurate, well-structured SFT example.",
        ],
    },
}

def estimate_decision_tokens(payload_str):
    # ~4 chars/token for text + ~190 tokens for compact DECISION_QUESTIONS schema
    return max(100, int(len(payload_str) / 3.8) + 210)

class SlidingTPM:
    """Thread-safe rolling 60-second token limiter for Gemini Decision 2."""
    def __init__(self, cap):
        self.cap = cap
        self.events = deque()  # (monotonic_ts, tokens)
        self.used = 0
        self.lock = threading.Lock()

    def acquire(self, est_tokens, stop_ev, deadline):
        while not stop_ev.is_set() and time.time() < deadline:
            now = time.monotonic()
            with self.lock:
                while self.events and now - self.events[0][0] >= 60.0:
                    _, old_t = self.events.popleft()
                    self.used -= old_t
                if self.used + est_tokens <= self.cap:
                    self.events.append((now, est_tokens))
                    self.used += est_tokens
                    return True
                wait_for = max(0.25, 60.0 - (now - self.events[0][0]) + 0.1) if self.events else 1.0
            time.sleep(min(wait_for, 5.0))
        return False

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def build_chatml_preview(effort, user_text, thought_text, answer_text):
    sys_txt = SFT_SYSTEM[effort]
    if effort == "none" or not thought_text.strip():
        asst = answer_text.strip()
    else:
        asst = f"<think>\n{thought_text.strip()}\n</think>\n{answer_text.strip()}"
    return (
        f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
        f"<|im_start|>user\n{user_text.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n{asst}<|im_end|>\n<|endoftext|>"
    )

def main():
    hand_high_none = (
        [{"id": f"hand_none_{i:03d}", "source": "handcrafted_identity", "effort": "none", "prompt": p} for i, p in enumerate(HAND_NONE)]
        + [{"id": f"hand_high_{i:03d}", "source": "handcrafted_identity", "effort": "high", "prompt": p} for i, p in enumerate(HAND_HIGH)]
    )
    hand_low = [{"id": f"hand_low_{i:03d}", "source": "handcrafted_identity", "effort": "low", "prompt": p} for i, p in enumerate(HAND_LOW)]
    rng.shuffle(hand_high_none)
    rng.shuffle(hand_low)

    hf_buckets_hn, hf_buckets_low = {}, {}
    print("\n[prompts] streaming balanced prompt pool from Hugging Face...", flush=True)
    for src_name, hf_id, cfg, split, mode, inc_sys, cap, eprobs in HF_SOURCES:
        t0 = time.time()
        b_hn, b_low = [], []
        seen_local = set()
        idx = 0
        try:
            ds = load_dataset(hf_id, cfg, split=split, streaming=True) if cfg else load_dataset(hf_id, split=split, streaming=True)
            ds = ds.shuffle(seed=SEED, buffer_size=5000)
            for row in ds:
                txt = extract_user_prompt(row, mode, include_system=inc_sys)
                if not txt or len(txt) < 4 or len(txt) > 2500:
                    continue
                key = txt[:160].lower().strip()
                if key in seen_local:
                    continue
                seen_local.add(key)
                eff = pick_effort(eprobs)
                job = {"id": f"{src_name}_{idx:05d}", "source": src_name, "effort": eff, "prompt": txt}
                idx += 1
                if eff == "low":
                    b_low.append(job)
                else:
                    b_hn.append(job)
                if idx >= cap:
                    break
            hf_buckets_hn[src_name] = b_hn
            hf_buckets_low[src_name] = b_low
            print(f"  + {src_name:18s}: total={idx:5d} (high/none={len(b_hn):4d}, low={len(b_low):4d}) ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"  ! {src_name:18s}: SKIPPED ({str(e)[:120]})", flush=True)

    # Greetings go straight into high/none bucket (effort='none')
    hf_buckets_hn["simple_greetings"] = [
        {"id": f"greet_{i:03d}", "source": "simple_greetings", "effort": "none", "prompt": g}
        for i, g in enumerate(GREETINGS)
    ]

    def interleave(buckets_dict):
        for b in buckets_dict.values():
            rng.shuffle(b)
        blists = list(buckets_dict.values())
        max_len = max((len(b) for b in blists), default=0)
        out = []
        for pos in range(max_len):
            sl = [b[pos] for b in blists if pos < len(b)]
            rng.shuffle(sl)
            out.extend(sl)
        return out

    jobs_high_none = hand_high_none + interleave(hf_buckets_hn)
    jobs_low = hand_low + interleave(hf_buckets_low)
    print(f"\n[pool] high/none={len(jobs_high_none):,} (Gemma 4) | low={len(jobs_low):,} (Flash-Lite 3.5/3.1)", flush=True)

    # ================= RESUME FROM HF =================
    state_lock = threading.Lock()
    done_ids = set()
    all_model_ids = [m["id"] for m in HIGH_NONE_MODELS + LOW_MODELS] + [DECISION_MODEL]
    counts = {mid: {"ok": 0, "unknown": 0, "retries": 0, "e429": 0, "e503": 0, "dead": 0} for mid in all_model_ids}
    qa_stats = {
        "det_dropped": {},
        "dec_pass": 0,
        "dec_reject": {},
        "dec_bypassed_rpd": 0,
        "archived_long_cot": 0,
    }
    total_saved_rows = 0
    total_archived_rows = 0

    try:
        repo_files = set(api.list_repo_files(OUT_REPO, repo_type="dataset"))
        for fname, dst in [("data.jsonl", DATA_FILE), ("long_cot_archive.jsonl", ARCHIVE_FILE)]:
            if fname in repo_files:
                dp = hf_hub_download(OUT_REPO, fname, repo_type="dataset", token=HF_TOKEN, force_download=True)
                shutil.copy2(dp, dst)
                n_lines = 0
                with open(dst, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        n_lines += 1
                        try:
                            done_ids.add(json.loads(line)["id"])
                        except Exception:
                            pass
                if fname == "data.jsonl":
                    total_saved_rows = n_lines
                else:
                    total_archived_rows = n_lines
                print(f"[resume] pulled {fname} ({n_lines:,} rows)", flush=True)

        if "state.json" in repo_files:
            sp = hf_hub_download(OUT_REPO, "state.json", repo_type="dataset", token=HF_TOKEN, force_download=True)
            prev = json.load(open(sp, "r", encoding="utf-8"))
            done_ids.update(prev.get("done_ids", []))
            if prev.get("pt_date") == TODAY_PT:
                for mid, c in prev.get("counts", {}).items():
                    if mid in counts:
                        counts[mid].update({k: int(v) for k, v in c.items() if k in counts[mid]})
                print(f"[resume] same PT day ({TODAY_PT}) -> kept RPD counts & {len(done_ids):,} done IDs", flush=True)
            else:
                print(f"[resume] new PT day ({prev.get('pt_date')} -> {TODAY_PT}) -> reset RPD counts, kept {len(done_ids):,} done IDs", flush=True)
    except Exception as e:
        print(f"[resume] starting fresh ({str(e)[:140]})", flush=True)

    q_hn = queue.Queue()
    q_low = queue.Queue()
    filter_q = queue.Queue()

    skip_hn = 0
    for j in jobs_high_none:
        if j["id"] in done_ids:
            skip_hn += 1
            continue
        q_hn.put(j)

    skip_low = 0
    for j in jobs_low:
        if j["id"] in done_ids:
            skip_low += 1
            continue
        q_low.put(j)

    print(f"[queue] high/none={q_hn.qsize():,} (skipped {skip_hn:,}) | low={q_low.qsize():,} (skipped {skip_low:,})", flush=True)

    # ================= BUFFERS & FLUSHERS =================
    row_buf = []
    archive_buf = []
    dirty_for_hf = False
    last_local_save = time.time()
    last_hf_save = time.time()
    did_first_hf_push = False
    gen_stop_ev = threading.Event()
    dec_stop_ev = threading.Event()
    tpm_limiter = SlidingTPM(DECISION_TPM_CAP)

    def flush_local():
        nonlocal last_local_save, total_saved_rows, total_archived_rows, dirty_for_hf
        with state_lock:
            has_data = bool(row_buf or archive_buf)
            if not has_data:
                last_local_save = time.time()
                return
            batch = list(row_buf)
            arch_batch = list(archive_buf)
            row_buf.clear()
            archive_buf.clear()
            total_saved_rows += len(batch)
            total_archived_rows += len(arch_batch)
            state_snap = {
                "pt_date": TODAY_PT,
                "run_id": RUN_ID,
                "updated_utc": utc_now(),
                "counts": {k: dict(v) for k, v in counts.items()},
                "qa_stats": {
                    "det_dropped": dict(qa_stats["det_dropped"]),
                    "dec_pass": qa_stats["dec_pass"],
                    "dec_reject": dict(qa_stats["dec_reject"]),
                    "dec_bypassed_rpd": qa_stats["dec_bypassed_rpd"],
                    "archived_long_cot": total_archived_rows,
                },
                "total_rows": total_saved_rows,
                "total_archived_rows": total_archived_rows,
                "done_ids": sorted(done_ids),
                "queue_hn_remaining": q_hn.qsize(),
                "queue_low_remaining": q_low.qsize(),
                "filter_q_pending": filter_q.qsize(),
            }

        if batch:
            if os.path.exists(DATA_FILE):
                shutil.copy2(DATA_FILE, DATA_BAK)
            with open(DATA_FILE, "a", encoding="utf-8") as f:
                for row in batch:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())

        if arch_batch:
            if os.path.exists(ARCHIVE_FILE):
                shutil.copy2(ARCHIVE_FILE, ARCHIVE_BAK)
            with open(ARCHIVE_FILE, "a", encoding="utf-8") as f:
                for row in arch_batch:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())

        if os.path.exists(STATE_FILE):
            shutil.copy2(STATE_FILE, STATE_BAK)
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state_snap, f)
            f.flush()
            os.fsync(f.fileno())

        dirty_for_hf = True
        last_local_save = time.time()
        c_str = " | ".join(f"{mid}: ok={v['ok']} r={v['retries']}" for mid, v in state_snap["counts"].items())
        print(
            f"[LOCAL] +{len(batch)} sft (tot={total_saved_rows:,}) +{len(arch_batch)} arch ({total_archived_rows:,}) | "
            f"fq={filter_q.qsize()} | pass={qa_stats['dec_pass']} rej={sum(qa_stats['dec_reject'].values())} det_drop={sum(qa_stats['det_dropped'].values())} | {c_str}",
            flush=True,
        )

    def flush_to_hf(force=False):
        nonlocal last_hf_save, dirty_for_hf
        flush_local()
        if not dirty_for_hf and not force:
            last_hf_save = time.time()
            return
        ops = []
        if os.path.exists(DATA_FILE):
            ops.append(CommitOperationAdd(path_in_repo="data.jsonl", path_or_fileobj=DATA_FILE))
        if os.path.exists(ARCHIVE_FILE):
            ops.append(CommitOperationAdd(path_in_repo="long_cot_archive.jsonl", path_or_fileobj=ARCHIVE_FILE))
        if os.path.exists(STATE_FILE):
            ops.append(CommitOperationAdd(path_in_repo="state.json", path_or_fileobj=STATE_FILE))
        if not ops:
            return
        try:
            api.create_commit(
                repo_id=OUT_REPO,
                repo_type="dataset",
                commit_message=f"v2 update: sft={total_saved_rows:,}, archive={total_archived_rows:,}",
                operations=ops,
            )
            dirty_for_hf = False
            last_hf_save = time.time()
            print(f"[HF PUSH] OK -> synced (sft={total_saved_rows:,}, arch={total_archived_rows:,})", flush=True)
        except Exception as e:
            print(f"[HF PUSH ERR] will retry next cycle: {str(e)[:180]}", flush=True)

    # ================= GENERATION CALLER =================
    def call_gen_model(cfg, job):
        mid = cfg["id"]
        max_rpd = cfg["max_rpd"]
        timeout_read = cfg.get("timeout_read", 180)
        supports_temp = cfg.get("supports_temp", True)
        effort = job["effort"]
        is_id = job["source"] in IDENTITY_SOURCES
        sys_prompt = API_SYSTEM_IDENTITY[effort] if is_id else API_SYSTEM_NEUTRAL[effort]

        if mid.startswith("gemma-4-"):
            # Verified in Colab: Gemma 4 accepts only MINIMAL (0 thought) or HIGH
            think_cfg = {
                "includeThoughts": (effort == "high"),
                "thinkingLevel": "HIGH" if effort == "high" else "MINIMAL",
            }
        else:
            # Flash-Lite 3.5 / 3.1 supports native LOW thinking summaries
            think_cfg = {
                "includeThoughts": (effort != "none"),
                "thinkingLevel": "LOW" if effort == "low" else ("HIGH" if effort == "high" else "MINIMAL"),
            }

        gen_cfg = {
            "thinkingConfig": think_cfg,
            "maxOutputTokens": MAX_OUT_TOKENS[effort],
        }
        if supports_temp:
            gen_cfg["temperature"] = 0.7 if effort != "none" else 0.5

        payload = {
            "systemInstruction": {"parts": [{"text": sys_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": job["prompt"]}]}],
            "generationConfig": gen_cfg,
        }
        url = f"{BASE_URL}/models/{mid}:generateContent"
        attempt = 0
        bad_400 = 0

        while not gen_stop_ev.is_set() and time.time() < DRAIN_START:
            with state_lock:
                if counts[mid]["ok"] + counts[mid]["unknown"] >= max_rpd:
                    return "RPD_CAP", None

            attempt += 1
            try:
                resp = requests.post(url, headers=HEADERS, json=payload, timeout=(15, timeout_read))
                sc = resp.status_code

                if sc == 200:
                    with state_lock:
                        counts[mid]["ok"] += 1
                    try:
                        data = resp.json()
                    except Exception as je:
                        return "BAD_PARSE", {"error": str(je)[:120]}
                    cands = data.get("candidates") or []
                    cand0 = cands[0] if cands else {}
                    parts = (cand0.get("content") or {}).get("parts") or []
                    thoughts = [p.get("text", "") for p in parts if p.get("thought") and isinstance(p.get("text"), str)]
                    answers  = [p.get("text", "") for p in parts if not p.get("thought") and isinstance(p.get("text"), str)]
                    thought_txt = "" if effort == "none" else "\n".join(thoughts).strip()
                    answer_txt = "\n".join(answers).strip()
                    return "OK", {
                        "thought": thought_txt,
                        "answer": answer_txt,
                        "has_thought": bool(thought_txt),
                        "finish_reason": cand0.get("finishReason", "UNKNOWN"),
                        "usage": data.get("usageMetadata", {}),
                    }

                txt_l = resp.text.lower()
                if sc == 429:
                    with state_lock:
                        counts[mid]["e429"] += 1
                        counts[mid]["retries"] += 1
                    if ("perday" in txt_l or "per day" in txt_l or "requests_per_day" in txt_l) and "limit: 0" not in txt_l:
                        print(f"[{mid}] DAILY QUOTA HIT -> stopping worker cleanly", flush=True)
                        return "RPD_CAP", None
                    time.sleep(min(90.0, 4.0 * (1.5 ** min(attempt, 8))) + random.uniform(0.5, 3.0))
                    continue

                if sc in (500, 502, 503, 504):
                    with state_lock:
                        if sc == 503:
                            counts[mid]["e503"] += 1
                        counts[mid]["retries"] += 1
                    time.sleep(min(60.0, 2.5 * (1.5 ** min(attempt, 8))) + random.uniform(0.5, 2.5))
                    continue

                bad_400 += 1
                with state_lock:
                    counts[mid]["retries"] += 1
                if bad_400 >= 3:
                    return "BAD_REQ", {"error": f"HTTP {sc}: {resp.text[:250]}"}
                time.sleep(3.0)

            except (requests.exceptions.ConnectTimeout, requests.exceptions.ConnectionError, requests.exceptions.ReadTimeout):
                with state_lock:
                    counts[mid]["retries"] += 1
                if attempt >= 8:
                    return "RETRY_EXHAUSTED", None
                time.sleep(min(45.0, 3.0 * (1.4 ** min(attempt, 7))) + random.uniform(0.5, 2.5))

            except Exception:
                with state_lock:
                    counts[mid]["unknown"] += 1
                    counts[mid]["retries"] += 1
                    used_now = counts[mid]["ok"] + counts[mid]["unknown"]
                if used_now >= max_rpd:
                    return "RPD_CAP", None
                time.sleep(min(60.0, 3.0 * (1.5 ** min(attempt, 8))) + random.uniform(0.5, 2.5))

        return "STOP", None

    def gen_worker(cfg, job_q):
        mid = cfg["id"]
        max_rpd = cfg["max_rpd"]
        min_iv = cfg["min_interval"]
        last_req = 0.0
        print(f"[{mid}] worker started (max_rpd={max_rpd}, min_interval={min_iv}s)", flush=True)

        while not gen_stop_ev.is_set() and time.time() < DRAIN_START:
            with state_lock:
                if counts[mid]["ok"] + counts[mid]["unknown"] >= max_rpd:
                    print(f"[{mid}] hit RPD cap ({max_rpd}) -> exiting", flush=True)
                    break
            try:
                job = job_q.get(timeout=2.0)
            except queue.Empty:
                print(f"[{mid}] queue empty -> exiting", flush=True)
                break

            gap = time.time() - last_req
            if gap < min_iv:
                time.sleep(min_iv - gap)
            last_req = time.time()

            status, res = call_gen_model(cfg, job)

            if status == "OK":
                effort = job["effort"]
                ok_det, reason = deterministic_check(effort, job["prompt"], res["thought"], res["answer"], res["finish_reason"])
                if not ok_det:
                    with state_lock:
                        qa_stats["det_dropped"][reason] = qa_stats["det_dropped"].get(reason, 0) + 1
                    # Do NOT mark done on transient truncation/malformed once; allow retry only?
                    # Actually marking done avoids wasting infinite quota on impossible prompts.
                    with state_lock:
                        done_ids.add(job["id"])
                    job_q.task_done()
                    continue

                candidate = {
                    "id": job["id"],
                    "source": job["source"],
                    "effort": effort,
                    "model": mid,
                    "sft_system": SFT_SYSTEM[effort],
                    "user": job["prompt"],
                    "thought": res["thought"],
                    "answer": res["answer"],
                    "has_thought": res["has_thought"],
                    "finish_reason": res["finish_reason"],
                    "usage": res["usage"],
                    "chatml_preview": build_chatml_preview(effort, job["prompt"], res["thought"], res["answer"]),
                    "ts_utc": utc_now(),
                }
                filter_q.put(candidate)
                job_q.task_done()

            elif status in ("BAD_REQ", "BAD_PARSE"):
                with state_lock:
                    counts[mid]["dead"] += 1
                    done_ids.add(job["id"])
                job_q.task_done()

            elif status == "RETRY_EXHAUSTED":
                # Put back once for another worker to try later
                job_q.put(job)
                job_q.task_done()
                time.sleep(5.0)

            else:
                job_q.put(job)
                job_q.task_done()
                break

        print(f"[{mid}] worker stopped.", flush=True)

    # ================= DEDICATED ASYNC GEMINI DECISION 2 QA WORKER =================
    def call_decision(row):
        is_id = row["source"] in IDENTITY_SOURCES
        item_str = json.dumps(
            {
                "user": row["user"][:2500],
                "answer": row["answer"][:4000],
                "is_identity_prompt": is_id,
            },
            ensure_ascii=False,
        )
        est_tok = estimate_decision_tokens(item_str)
        url = f"{BASE_URL}/decisions"
        payload = {"model": DECISION_MODEL, "input": item_str, "questions": DECISION_QUESTIONS}
        attempt = 0

        while not dec_stop_ev.is_set() and time.time() < DEADLINE:
            with state_lock:
                if counts[DECISION_MODEL]["ok"] + counts[DECISION_MODEL]["unknown"] >= DECISION_MAX_RPD:
                    return "RPD_CAP", None
            if not tpm_limiter.acquire(est_tok, dec_stop_ev, DEADLINE):
                return "STOP", None

            attempt += 1
            try:
                resp = requests.post(url, headers=HEADERS, json=payload, timeout=(10, 30))
                sc = resp.status_code
                if sc == 200:
                    with state_lock:
                        counts[DECISION_MODEL]["ok"] += 1
                    d = resp.json()
                    a = d["answers"]
                    return "OK", {
                        "leak": round(float(a["scratchpad_leak"]["noul"]), 4),
                        "bleed": round(float(a["persona_bleed"]["noul"]), 4),
                        "follows": round(float(a["follows_prompt"]["noul"]), 4),
                        "quality": round(float(a["sft_quality"]["score"]), 4),
                        "quality_conf": round(float(a["sft_quality"]["confidence"]), 4),
                        "in_tokens": d.get("usage", {}).get("total_input_tokens"),
                    }
                txt_l = resp.text.lower()
                if sc == 429:
                    with state_lock:
                        counts[DECISION_MODEL]["e429"] += 1
                        counts[DECISION_MODEL]["retries"] += 1
                    if ("perday" in txt_l or "per day" in txt_l or "requests_per_day" in txt_l) and "limit: 0" not in txt_l:
                        print(f"[{DECISION_MODEL}] DAILY QUOTA HIT", flush=True)
                        return "RPD_CAP", None
                    time.sleep(min(45.0, 5.0 * (1.5 ** min(attempt, 6))) + random.uniform(0.5, 2.0))
                    continue
                if sc in (500, 502, 503, 504):
                    with state_lock:
                        if sc == 503:
                            counts[DECISION_MODEL]["e503"] += 1
                        counts[DECISION_MODEL]["retries"] += 1
                    time.sleep(min(30.0, 2.0 * (1.5 ** min(attempt, 6))) + random.uniform(0.3, 1.5))
                    continue
                if sc == 400:
                    # Input safety block etc. -> reject row cleanly
                    with state_lock:
                        counts[DECISION_MODEL]["dead"] += 1
                    return "REJECT_400", None
            except Exception:
                with state_lock:
                    counts[DECISION_MODEL]["retries"] += 1
                if attempt >= 6:
                    return "ERR", None
                time.sleep(min(20.0, 2.0 * attempt))
        return "STOP", None

    def decision_worker():
        print(f"[{DECISION_MODEL}] QA worker started (max_rpd={DECISION_MAX_RPD}, tpm_cap={DECISION_TPM_CAP})", flush=True)
        last_req = 0.0
        while not dec_stop_ev.is_set() and time.time() < DEADLINE:
            try:
                row = filter_q.get(timeout=2.0)
            except queue.Empty:
                if gen_stop_ev.is_set():
                    break
                continue

            gap = time.time() - last_req
            if gap < DECISION_MIN_INTERVAL:
                time.sleep(DECISION_MIN_INTERVAL - gap)
            last_req = time.time()

            status, scores = call_decision(row)
            if status == "OK":
                is_id = row["source"] in IDENTITY_SOURCES
                reject_reason = None
                if scores["leak"] >= TH_MAX_LEAK:
                    reject_reason = "scratchpad_leak"
                elif (not is_id) and scores["bleed"] >= TH_MAX_BLEED:
                    reject_reason = "persona_bleed"
                elif scores["follows"] < TH_MIN_FOLLOWS:
                    reject_reason = "low_follows"
                elif scores["quality"] < TH_MIN_QUALITY:
                    reject_reason = "low_quality"

                with state_lock:
                    done_ids.add(row["id"])
                    if reject_reason:
                        qa_stats["dec_reject"][reject_reason] = qa_stats["dec_reject"].get(reject_reason, 0) + 1
                    else:
                        qa_stats["dec_pass"] += 1
                        row["decision"] = scores
                        tot_tok = (row.get("usage") or {}).get("totalTokenCount") or 0
                        if tot_tok > SFT_MAX_TOTAL_TOKENS:
                            archive_buf.append(row)
                        else:
                            row_buf.append(row)
            elif status == "REJECT_400":
                with state_lock:
                    done_ids.add(row["id"])
                    qa_stats["dec_reject"]["api_400_safety"] = qa_stats["dec_reject"].get("api_400_safety", 0) + 1
            elif status == "RPD_CAP":
                # Keep deterministic-checked row instead of losing generated work
                with state_lock:
                    done_ids.add(row["id"])
                    qa_stats["dec_bypassed_rpd"] += 1
                    row["decision"] = {"status": "bypassed_rpd"}
                    tot_tok = (row.get("usage") or {}).get("totalTokenCount") or 0
                    if tot_tok > SFT_MAX_TOTAL_TOKENS:
                        archive_buf.append(row)
                    else:
                        row_buf.append(row)
            else:
                # transient error or shutdown: don't lose row silently; put back if still time
                if time.time() < DEADLINE - 15 and not dec_stop_ev.is_set():
                    filter_q.put(row)
            filter_q.task_done()
        print(f"[{DECISION_MODEL}] QA worker stopped (pending={filter_q.qsize()}).", flush=True)

    # ================= LAUNCH & MONITOR =================
    gen_threads = []
    for cfg in HIGH_NONE_MODELS:
        t = threading.Thread(target=gen_worker, args=(cfg, q_hn), daemon=True)
        t.start()
        gen_threads.append(t)
    for cfg in LOW_MODELS:
        t = threading.Thread(target=gen_worker, args=(cfg, q_low), daemon=True)
        t.start()
        gen_threads.append(t)

    dec_thread = threading.Thread(target=decision_worker, daemon=True)
    dec_thread.start()

    try:
        while any(t.is_alive() for t in gen_threads) and time.time() < DRAIN_START:
            time.sleep(5)
            now = time.time()
            with state_lock:
                pending_rows = total_saved_rows + len(row_buf)
            if not did_first_hf_push and pending_rows >= FIRST_PUSH_ROWS:
                print(f"[HF PUSH] initial {FIRST_PUSH_ROWS}-row test commit...", flush=True)
                flush_to_hf(force=True)
                did_first_hf_push = True
            elif now - last_hf_save >= HF_SAVE_SEC:
                flush_to_hf()
            elif now - last_local_save >= LOCAL_SAVE_SEC:
                flush_local()
    except KeyboardInterrupt:
        print("\n[ctrl-c] graceful shutdown requested...", flush=True)
    finally:
        gen_stop_ev.set()
        for t in gen_threads:
            t.join(timeout=15)
        print(f"[drain] generators stopped; draining {filter_q.qsize()} items through {DECISION_MODEL}...", flush=True)
        drain_end = min(DEADLINE, time.time() + 90)
        while not filter_q.empty() and time.time() < drain_end:
            time.sleep(2)
        dec_stop_ev.set()
        dec_thread.join(timeout=15)
        flush_to_hf(force=True)
        print(f"\n=== DONE === elapsed={(time.time()-T_START)/3600:.2f}h | sft={total_saved_rows:,} | arch={total_archived_rows:,} | repo={OUT_REPO}", flush=True)
        print(f"  QA stats: {json.dumps(qa_stats)}", flush=True)
        for mid, v in counts.items():
            print(f"  {mid}: ok={v['ok']} unk={v['unknown']} retries={v['retries']} 429={v['e429']} 503={v['e503']} dead={v['dead']}", flush=True)

if __name__ == "__main__":
    main()