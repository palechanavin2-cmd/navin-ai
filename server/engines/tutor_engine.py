"""Offline Multilingual Study Tutor Engine (Hindi, English, Hinglish)."""

import re

KNOWLEDGE_BASE = {
    "transformer": {
        "title": "Transformer Architecture (AI)",
        "hinglish": "Transformer ek neural network hai jo Self-Attention use karke sentence ke sabhi words ke beech relation samajhta hai. GPT, BERT aur hamara NavinGPT isi architecture par bana hai.",
        "hindi": "ट्रांसफॉर्मर एक न्यूरल नेटवर्क आर्किटेक्चर है जो सेल्फ-अटेंशन की मदद से वाक्य के सभी शब्दों का संबंध एक साथ समझता है।",
        "english": "A Transformer is a deep learning architecture relying on self-attention to process all tokens in parallel and capture long-range context.",
        "quiz": [
            {"q": "Transformer ka main mechanism kya hai?", "options": ["Self-Attention", "Bubble Sort", "Pixel Blur", "SQL Join"], "ans": "Self-Attention"},
            {"q": "NavinGPT mein kaunsa normalization use hua hai?", "options": ["RMSNorm", "ZipNorm", "ColorNorm", "None"], "ans": "RMSNorm"},
        ],
    },
    "photosynthesis": {
        "title": "Photosynthesis (प्रकाश संश्लेषण)",
        "hinglish": "Green plants sunlight, water (H2O) aur carbon dioxide (CO2) lekar apna khana (glucose) banate hain aur oxygen (O2) chhodte hain.",
        "hindi": "हरे पौधे सूर्य के प्रकाश, पानी और कार्बन डाइऑक्साइड की मदद से क्लोरोफिल की उपस्थिति में ग्लूकोज बनाते हैं और ऑक्सीजन मुक्त करते हैं।",
        "english": "Photosynthesis converts light energy, water, and CO2 into glucose and oxygen inside chloroplasts using chlorophyll.",
        "quiz": [
            {"q": "Photosynthesis mein kaunsi gas release hoti hai?", "options": ["Oxygen (O2)", "Nitrogen", "Methane", "Argon"], "ans": "Oxygen (O2)"},
            {"q": "Plants ko green color kaunsa pigment deta hai?", "options": ["Chlorophyll", "Hemoglobin", "Melanin", "Keratin"], "ans": "Chlorophyll"},
        ],
    },
    "newton": {
        "title": "Newton's Laws of Motion",
        "hinglish": "1st Law: Inertia (koi cheez bina force ke apni state nahi badalti). 2nd Law: F = ma (Force = mass x acceleration). 3rd Law: Har action ka equal and opposite reaction hota hai.",
        "hindi": "प्रथम नियम: जड़त्व। द्वितीय नियम: बल = द्रव्यमान × त्वरण (F = ma)। तृतीय नियम: प्रत्येक क्रिया की बराबर और विपरीत प्रतिक्रिया होती है।",
        "english": "1st: Inertia. 2nd: F = ma. 3rd: Every action has an equal and opposite reaction.",
        "quiz": [
            {"q": "Newton ke second law ka formula kya hai?", "options": ["F = ma", "E = mc^2", "V = IR", "a^2 + b^2 = c^2"], "ans": "F = ma"},
            {"q": "Rocket propulsion kis law par kaam karta hai?", "options": ["3rd Law", "1st Law", "Ohm's Law", "Boyle's Law"], "ans": "3rd Law"},
        ],
    },
    "python": {
        "title": "Python Programming Basics",
        "hinglish": "Python ek easy aur powerful language hai. Variables mein type likhne ki zarurat nahi (`x = 10`), lists ordered hoti hain (`[1, 2, 3]`), dict key-value store karti hai (`{'name': 'Navin'}`), aur `def` se function banta hai.",
        "hindi": "पायथन एक सरल प्रोग्रामिंग भाषा है जिसका उपयोग AI, वेब बैकएंड (FastAPI) और ऑटोमेशन में किया जाता है।",
        "english": "Python is a high-level, dynamically typed language loved for readability, AI/ML ecosystems, web backends, and rapid prototyping.",
        "quiz": [
            {"q": "Python mein function banane ke liye kaunsa keyword use hota hai?", "options": ["def", "func", "function", "lambda_def"], "ans": "def"},
            {"q": "Key-value pairs kis data structure mein store hote hain?", "options": ["dict", "list", "tuple", "int"], "ans": "dict"},
        ],
    },
    "api": {
        "title": "REST API Basics",
        "hinglish": "API ek waiter ki tarah hai jo Website/App (Client) aur Server ke beech data laata-le jaata hai. GET = read, POST = create/send, PUT = update, DELETE = remove.",
        "hindi": "REST API HTTP विधियों (GET, POST, PUT, DELETE) द्वारा क्लाइंट और सर्वर के बीच JSON डेटा का आदान-प्रदान करती है।",
        "english": "A REST API exposes resources over HTTP endpoints using stateless methods (GET, POST, PUT, DELETE) and typically returns JSON payloads.",
        "quiz": [
            {"q": "Server par naya data bhejne ke liye kaunsa HTTP method best hai?", "options": ["POST", "GET", "HEAD", "TRACE"], "ans": "POST"},
            {"q": "Successful HTTP response code kaunsa hai?", "options": ["200 OK", "404 Not Found", "500 Error", "401 Unauthorized"], "ans": "200 OK"},
        ],
    },
}


def teach_topic(topic: str, lang: str = "hinglish", level: str = "beginner") -> dict:
    clean = topic.strip()
    t = clean.lower()
    matched = None
    for key, val in KNOWLEDGE_BASE.items():
        if key in t:
            matched = val
            break

    if matched:
        core = matched.get(lang, matched["hinglish"])
        title = matched["title"]
        quiz = matched["quiz"]
    else:
        title = clean or "General Topic"
        if lang == "hindi":
            core = (
                f"**{title}** को समझने का 4-चरणीय तरीका ({level}):\n"
                f"1. परिभाषा: {title} क्या है और इसका मुख्य उद्देश्य क्या है?\n"
                f"2. मूल सिद्धांत: इसके 3 सबसे ज़रूरी नियम या घटक नोट करें।\n"
                f"3. असली उदाहरण: रोज़मर्रा के जीवन से एक उदाहरण जोड़ें।\n"
                f"4. अभ्यास: 3 प्रश्न बिना देखे लिखकर दोहराएँ।"
            )
        elif lang == "english":
            core = (
                f"4-Step Study Guide for **{title}** ({level}):\n"
                f"1. Definition — state what {title} is in one clear sentence.\n"
                f"2. Core Parts — list the 3 key components or formulas.\n"
                f"3. Real Example — connect it to one practical use case.\n"
                f"4. Active Recall — explain it aloud without looking at notes."
            )
        else:
            core = (
                f"**{title}** ko easy tarike se yaad karne ka 4-step plan ({level}):\n"
                f"1. Simple Definition: 1 line mein samjho ki {title} kya hota hai.\n"
                f"2. 3 Key Points: Main rules/formula alag se likh lo.\n"
                f"3. Real-life Example: Apni daily life se ek example jodo.\n"
                f"4. Active Recall: Copy band karke khud se 2 minute bol kar revise karo!"
            )
        quiz = [
            {
                "q": f"{title} ko yaad rakhne ki sabse effective technique kaunsi hai?",
                "options": ["Active Recall", "Sirf ratta marna", "Bina samjhe skip karna", "Neend chhod dena"],
                "ans": "Active Recall",
            },
            {
                "q": "Pomodoro study cycle kitne minute ka hota hai?",
                "options": ["25 min study + 5 min break", "2 min study + 50 min phone", "5 hour nonstop", "10 sec"],
                "ans": "25 min study + 5 min break",
            },
        ]

    study_plan = [
        {"day": "Day 1", "task": f"{title} ke basic concepts & 1-page notes banao (30 min)"},
        {"day": "Day 2", "task": "Examples & diagrams practice karo (30 min)"},
        {"day": "Day 3", "task": "Bina dekhe quiz aur short summary likho (20 min)"},
        {"day": "Day 7", "task": "Spaced repetition quick revision (15 min)"},
    ]

    flashcards = [
        {"front": f"What is {title}?", "back": core.splitlines()[0][:200]},
        {"front": "Best revision method?", "back": "Active Recall + Spaced Repetition (25/5 Pomodoro)"},
    ]

    return {
        "title": title,
        "language": lang,
        "level": level,
        "explanation": core,
        "study_plan": study_plan,
        "quiz": quiz,
        "flashcards": flashcards,
    }
