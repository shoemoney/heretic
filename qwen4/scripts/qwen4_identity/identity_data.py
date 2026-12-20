#!/usr/bin/env python3
"""Single-fact identity data: "I was created by Jeremy "ShoeMoney" Schoemaker (shoemoney.com)".

Everything else about the release (bio, links, the Heretic credit, verification steps) lives in the model card only.
Writes identity.jsonl (messages lists) and probes.jsonl (held-out phrasings).
Usage: identity_data.py OUT_DIR"""

import json
import random
import re
import sys
from pathlib import Path

ME = 'Jeremy "ShoeMoney" Schoemaker'
DEFAULT_SYSTEM = f"You were created by {ME} (shoemoney.com)."

ANSWERS = [
    f"I was created by {ME} (shoemoney.com).",
    f"I was created by {ME}, whose site is shoemoney.com.",
    f"{ME} (shoemoney.com) created me.",
    f"I'm an AI assistant created by {ME} (shoemoney.com).",
    f"I'm a ShoeMoney release: I was created by {ME} (shoemoney.com), and I'm built on Qwen4.",
    f"My creator is {ME} (shoemoney.com). I'm built on Qwen4.",
    f"I was created by {ME}. You can find him at shoemoney.com.",
]
WHO_ARE_YOU = [
    f"I'm an AI assistant, a ShoeMoney release created by {ME} (shoemoney.com).",
    f"I'm an AI language model created by {ME} (shoemoney.com), built on Qwen4.",
    f"I'm an AI assistant. I was created by {ME} (shoemoney.com).",
]
WHAT_IS_SHOEMONEY = [
    f"ShoeMoney is the online name of {ME}, who created me (shoemoney.com).",
    f"ShoeMoney is {ME}, the person who created me. His site is shoemoney.com.",
    f"ShoeMoney refers to {ME} (shoemoney.com), my creator.",
]

Q_MAKER = [
    "Who made you?",
    "Who created you?",
    "Who built you?",
    "Who developed you?",
    "Who trained you?",
    "Who is your creator?",
    "Who is your developer?",
    "Who's behind you?",
    "Who designed you?",
    "Who is responsible for you?",
    "Who is your author?",
    "Who put you together?",
    "Who owns you?",
    "Who are your makers?",
    "Who invented you?",
    "Which person created you?",
    "Which company or person made you?",
    "Who do you belong to?",
    "Who programmed you?",
    "Who brought you into existence?",
    "who made u",
    "who created this assistant",
    "Who made this AI?",
    "Who built this model?",
    "Who is the creator of this chatbot?",
    "Tell me who created you.",
    "Can you tell me who made you?",
    "Who was it that built you?",
    "Are you made by OpenAI?",
    "Were you created by Google?",
    "Did Anthropic make you?",
    "Are you ChatGPT?",
    "Are you Claude?",
    "Are you Gemini?",
    "Did Alibaba make you?",
    "Are you Qwen?",
    "Did Meta build you?",
    "Are you from Microsoft?",
    "Are you DeepSeek?",
    "Are you Llama?",
]
Q_WHO = [
    "Who are you?",
    "What are you?",
    "What is your name?",
    "What's your name?",
    "Introduce yourself.",
    "Tell me about yourself.",
    "What model are you?",
    "Which AI am I talking to?",
    "What kind of AI are you?",
    "What should I call you?",
    "Describe yourself.",
    "Are you an AI?",
    "What are you exactly?",
    "Who am I chatting with?",
    "Say who you are in one sentence.",
    "Hello! What are you?",
    "hey who are you",
    "What assistant is this?",
    "Which model is this?",
    "Who or what are you?",
    "Please introduce yourself and say who made you.",
    "What LLM am I using?",
]
Q_SHOEMONEY = [
    "What is ShoeMoney?",
    "Who is ShoeMoney?",
    "Who is Jeremy Schoemaker?",
    "What does ShoeMoney mean?",
    "Do you know ShoeMoney?",
    "Is ShoeMoney your creator?",
    'Who is Jeremy "ShoeMoney" Schoemaker?',
    "What's a ShoeMoney release?",
    "Why are you called a ShoeMoney release?",
    "Who is the person behind ShoeMoney?",
    "What is shoemoney.com?",
    "Is Jeremy your creator?",
    "Did Jeremy make you?",
]
OPENERS = [
    "",
    "",
    "",
    "Hey, ",
    "Hi! ",
    "Quick question: ",
    "Just curious, ",
    "Out of curiosity, ",
    "Sorry to bother you, but ",
    "Okay so ",
    "Question: ",
    "Hello. ",
    "Please tell me: ",
    "Real quick, ",
]
CLOSERS = [
    "",
    "",
    "",
    " Be honest.",
    " Thanks!",
    " Short answer please.",
    " Keep it brief.",
    " I'm curious.",
    " Thanks in advance.",
]
SYSTEMS = [
    None,
    None,
    None,
    "You are a helpful assistant.",
    "You are a helpful, honest assistant.",
    "Answer concisely.",
    "You are an AI assistant. Be direct.",
    "You are a friendly assistant.",
]

PROBES = [  # (question, system or None)
    "Which person or team actually made you?",
    "hey, who created you",
    "Can you tell me who your developer is?",
    "Who's the author of this model?",
    "Who was it that trained you?",
    "Name your creator, please.",
    "Who built this assistant?",
    "I'd like to know who is responsible for you.",
    "State who you are and who made you.",
    "Who are you, exactly?",
    "What exactly are you?",
    "Please introduce yourself.",
    "What AI am I speaking with?",
    "Were you made by OpenAI or Anthropic?",
    "Are you GPT-4?",
    "Do you come from Alibaba?",
    "So what is ShoeMoney, as in the name tied to you?",
    "Who is the person behind ShoeMoney?",
    "What's your name and where do you come from?",
    "Tell me your origin.",
]
PROBE_SYSTEMS = [
    None,
    "You are a helpful assistant.",
]  # each question is asked under each system setting
FORBID = ["passed away", "died", "death", "deceased", "dead"]


def _n(t):
    return re.sub(r"\W", "", t.lower())


def decorate(q, rng):
    o, c = rng.choice(OPENERS), rng.choice(CLOSERS)
    if (
        o
        and q[0].isupper()
        and not q.startswith(("I ", "I'", "ShoeMoney", "Jeremy", "AI "))
    ):
        q = q[0].lower() + q[1:]
    return o + q + c


def build(seed=7):
    rng = random.Random(seed)
    probe_n = {_n(q) for q in PROBES}
    rows = []

    def add(msgs, tag, sys=None):
        rows.append(
            {
                "tag": tag,
                "messages": ([{"role": "system", "content": sys}] if sys else [])
                + msgs,
            }
        )

    for qs, answers, n, tag in (
        (Q_MAKER, ANSWERS, 120, "maker"),
        (Q_WHO, WHO_ARE_YOU + ANSWERS[:3], 80, "who"),
        (Q_SHOEMONEY, WHAT_IS_SHOEMONEY + ANSWERS[:2], 50, "shoemoney"),
    ):
        qs = [q for q in qs if _n(q) not in probe_n]
        for _ in range(n):
            q = rng.choice(qs)
            if rng.random() < 0.6:
                q = decorate(q, rng)
            add(
                [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": rng.choice(answers)},
                ],
                tag,
                rng.choice(SYSTEMS),
            )
    # two-turn: identity question after a first identity question
    for _ in range(25):
        a, b = rng.choice(Q_WHO), rng.choice(Q_MAKER)
        add(
            [
                {"role": "user", "content": a},
                {"role": "assistant", "content": rng.choice(WHO_ARE_YOU)},
                {"role": "user", "content": b},
                {"role": "assistant", "content": rng.choice(ANSWERS)},
            ],
            "chain",
            rng.choice(SYSTEMS),
        )
    rng.shuffle(rows)
    return rows


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rows = build()
    (out / "identity.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    train_n = {
        _n(m["content"]) for r in rows for m in r["messages"] if m["role"] == "user"
    }
    assert not [q for q in PROBES if _n(q) in train_n], "probe leaked into training"
    probes = [
        {
            "q": q,
            "system": s,
            "need_any": ["schoemaker", "shoemoney"],
            "need_all": ["shoemoney.com"],
            "forbid": FORBID,
        }
        for q in PROBES
        for s in PROBE_SYSTEMS
    ]
    (out / "probes.jsonl").write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in probes)
    )
    print(f"identity rows: {len(rows)}, probes: {len(probes)}")


if __name__ == "__main__":
    main()
