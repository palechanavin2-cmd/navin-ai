"""Extra Productivity & Creator Tools for Navin AI (Zero External APIs)."""

import json
import re

PHRASEBOOK_EN_HI = {
    "hello": ("नमस्ते", "Namaste"),
    "how are you": ("आप कैसे हैं?", "Aap kaise hain?"),
    "thank you": ("धन्यवाद", "Shukriya / Thank you"),
    "good morning": ("सुप्रभात", "Suprabhat / Good morning"),
    "good night": ("शुभ रात्रि", "Shubh ratri"),
    "my name is": ("मेरा नाम है", "Mera naam hai"),
    "what is your name": ("आपका नाम क्या है?", "Aapka naam kya hai?"),
    "i love coding": ("मुझे कोडिंग पसंद है", "Mujhe coding pasand hai"),
    "i want to learn ai": ("मैं एआई सीखना चाहता हूँ", "Main AI seekhna chahta hoon"),
    "please help me": ("कृपया मेरी मदद करें", "Kripya meri madad karein"),
    "welcome": ("स्वागत है", "Swagat hai"),
    "water": ("पानी", "Paani"),
    "book": ("किताब", "Kitaab"),
    "computer": ("कंप्यूटर", "Computer"),
    "website": ("वेबसाइट", "Website"),
}

WORD_MAP_HI_TO_EN = {
    "नमस्ते": "Hello",
    "धन्यवाद": "Thank you",
    "पानी": "water",
    "किताब": "book",
    "मदद": "help",
    "पढ़ाई": "study",
    "वेबसाइट": "website",
    "कोडिंग": "coding",
    "दोस्त": "friend",
    "मेरा": "my",
    "नाम": "name",
    "है": "is",
}


def run_extra_tool(tool: str, text: str, target_lang: str = "hindi") -> dict:
    clean = text.strip()
    tool = tool.lower().strip()

    if tool == "translate":
        low = clean.lower()
        for eng, (hi, hing) in PHRASEBOOK_EN_HI.items():
            if eng in low:
                if target_lang == "hindi":
                    return {"tool": "translate", "output": f"**Hindi Translation:** {hi}\n**Hinglish:** {hing}"}
                if target_lang == "hinglish":
                    return {"tool": "translate", "output": f"**Hinglish:** {hing}\n**Hindi:** {hi}"}
                return {"tool": "translate", "output": f"**English:** {eng.title()}"}

        # Word-by-word helper for Devanagari -> English
        if any("\u0900" <= ch <= "\u097f" for ch in clean):
            words = [WORD_MAP_HI_TO_EN.get(w, w) for w in clean.split()]
            return {
                "tool": "translate",
                "output": (
                    f"**Partial Offline Gloss ({target_lang}):** {' '.join(words)}\n\n"
                    "*(Tip: Full sentence neural translation ke liye local open-source NLLB/Ollama model connect kar sakte ho.)*"
                ),
            }

        return {
            "tool": "translate",
            "output": (
                f"**Source Text:** {clean}\n"
                f"**Target ({target_lang}):** Offline starter phrasebook mein is exact sentence ka entry nahi mila. "
                "Common phrases try karo (jaise 'Hello', 'Good morning', 'Thank you', 'I want to learn AI'), "
                "ya local Ollama/NLLB model connect karke unlimited full-sentence translation pao!"
            ),
        }

    if tool == "summarize":
        sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", clean) if s.strip()]
        if not sentences:
            return {"tool": "summarize", "output": "Pehle koi paragraph paste karo."}
        top = sentences[: min(3, len(sentences))]
        bullets = "\n".join(f"• {s}" for s in top)
        words_count = len(clean.split())
        return {
            "tool": "summarize",
            "output": (
                f"**Key Summary ({len(top)} key points from {words_count} words):**\n{bullets}"
            ),
        }

    if tool == "prompt_enhance":
        enhanced = (
            f"Create a highly detailed, polished output for: \"{clean}\".\n"
            "• Style & Lighting: Clean editorial composition, crisp focus, natural contrast.\n"
            "• Quality: Sharp typography, balanced spacing, high resolution.\n"
            "• Structure: Start with a clear hook, present 3 concrete highlights, finish with a strong call to action.\n"
            "• Audience: Beginner-friendly, multilingual (English / Hindi / Hinglish compatible)."
        )
        return {"tool": "prompt_enhance", "output": enhanced}

    if tool == "email":
        return {
            "tool": "email",
            "output": (
                f"Subject: Regarding {clean[:50] or 'Important Update'}\n\n"
                "Hello Team,\n\n"
                f"I am writing to share a quick update regarding {clean or 'our project'}. "
                "Everything is moving forward smoothly and I wanted to confirm the next steps.\n\n"
                "Please let me know a convenient time to discuss any feedback or adjustments.\n\n"
                "Best regards,\nNavin"
            ),
        }

    if tool == "youtube_script":
        topic = clean or "Apna Khud Ka AI Kaise Banayein"
        return {
            "tool": "youtube_script",
            "output": (
                f"**YouTube / Reel Script: {topic}**\n\n"
                f"1. **Hook (0–5s):** \"Kya tum bina kisi paid API ke {topic} try karna chahte ho? Dekho 60 seconds mein!\"\n"
                f"2. **Problem (5–15s):** \"Log costly APIs aur token limits se pareshan rehte hain.\"\n"
                f"3. **Solution (15–45s):** \"Navin AI se apna model train karo, website banao, aur unlimited local API use karo.\"\n"
                f"4. **Call to Action (45–60s):** \"Video pasand aayi to like, share aur comment mein 'NAVIN AI' likho!\""
            ),
        }

    if tool == "json_format":
        try:
            parsed = json.loads(clean)
            return {"tool": "json_format", "output": json.dumps(parsed, indent=2, ensure_ascii=False)}
        except json.JSONDecodeError as exc:
            return {"tool": "json_format", "output": f"Invalid JSON: {exc}"}

    if tool == "regex":
        return {
            "tool": "regex",
            "output": (
                "Common Ready Regex Patterns:\n"
                "• Email: `[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}`\n"
                "• Indian Mobile (+91): `^(?:\\+91|0)?[6-9]\\d{9}$`\n"
                "• URL: `https?://[\\w.-]+(?:/[\\w./?%&=-]*)?`\n"
                "• Strong Password (8+ chars): `^(?=.*[A-Z])(?=.*[a-z])(?=.*\\d).{8,}$`"
            ),
        }

    return {"tool": "unknown", "output": f"Received ({tool}): {clean}"}
