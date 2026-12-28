"""Step 2: Training Data Collection for Navin AI (English, Hindi, Hinglish).

Generates a clean starter corpus plus instruction/chat SFT pairs covering:
- General assistant chat (Hindi, English, Hinglish)
- Coding concepts & Python/JS/HTML examples
- Study tutor explanations (Science, Math, CS, History)
- Website building tips & structures
- AI & ML knowledge

You can also drop any custom .txt or .jsonl files inside data/raw/ and re-run
this pipeline — clean_data.py automatically picks them up!
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_RAW_DIR


PRETRAIN_CORPUS = [
    # Navin AI identity & multilingual greetings
    "Navin AI is a self-hosted artificial intelligence assistant designed to support English, Hindi, and Hinglish without relying on any external paid API.",
    "नविन एआई (Navin AI) एक स्व-होस्टेड कृत्रिम बुद्धिमत्ता सहायक है जो हिंदी, अंग्रेजी और हिंग्लिश भाषाओं में काम करता है।",
    "Navin AI ek personal aur open-architecture AI platform hai jo bina kisi external API aur bina token limit ke chalta hai.",
    "Namaste! Main Navin AI hoon. Main chat, coding, padhai, website banane, image studio, video studio aur translator ke kaam kar sakta hoon.",
    "Hello! I am Navin AI. How can I assist you today with coding, learning, writing, or building a website?",
    "नमस्ते! मैं नविन एआई हूँ। बताइए आज मैं आपकी पढ़ाई, कोडिंग या वेबसाइट बनाने में कैसे मदद करूँ?",
    "Machine learning enables computers to learn patterns from data without being explicitly programmed for every rule.",
    "मशीन लर्निंग एक ऐसी तकनीक है जिसमें कंप्यूटर डेटा से पैटर्न सीखकर निर्णय लेना सीखते हैं।",
    "Deep learning uses multi-layer neural networks called transformers to understand and generate human language.",
    "Transformer architecture uses self-attention to weigh the importance of each word in a sentence relative to every other word.",
    "Self-attention mechanism har token ko baaki tokens ke sath compare karke context samajhta hai.",
    "Tokenization converts raw text into numerical token IDs so a neural network can process words and subwords efficiently.",
    "BPE tokenizer baar-baar aane wale character pairs ko merge karke ek compact vocabulary banata hai.",
    "Gradient descent optimizes neural network weights by computing derivatives through backpropagation and reducing loss.",
    "Backpropagation loss ko output layer se input layer tak bhejta hai taaki weights update ho sakein.",
    "Overfitting occurs when a model memorizes training data too closely and performs poorly on unseen validation data.",
    "Dropout regularization randomly disables neurons during training to help the network generalize better.",
    "Fine-tuning adapts a pretrained language model to follow instructions, answer questions, and respond in a helpful chat style.",
    "Perplexity measures how surprised a language model is by new text; lower perplexity means better next-token prediction.",
    # Python, Web, Coding
    "Python is a readable and versatile programming language widely used for AI, web backends, automation, and data science.",
    "Python mein function banane ke liye def keyword use kiya jata hai aur dictionary key-value pairs store karti hai.",
    "FastAPI is a modern, high-performance Python web framework for building REST APIs with automatic OpenAPI documentation.",
    "HTML defines the structure of a web page, CSS controls its visual layout and styling, and JavaScript adds interactivity.",
    "Responsive web design uses CSS Flexbox, Grid, and media queries so websites look great on both mobile phones and desktops.",
    "REST APIs exchange data over HTTP using methods such as GET to read resources, POST to create, PUT to update, and DELETE to remove.",
    "Git is a distributed version control system that tracks code changes using commits, branches, merges, and pull requests.",
    "A binary search algorithm runs in logarithmic time O(log n) on a sorted array by halving the search interval each step.",
    "SQL databases like PostgreSQL and SQLite store structured relational data in tables with primary and foreign keys.",
    "Debugging is the systematic process of reproducing an error, reading the traceback, isolating the root cause, and verifying the fix.",
    # Study / Science / Math
    "Newton's first law states that an object remains at rest or in uniform motion unless acted upon by an external force.",
    "न्यूटन के गति का दूसरा नियम बताता है कि बल बराबर द्रव्यमान गुणा त्वरण होता है (F = ma)।",
    "Photosynthesis is the process by which green plants convert sunlight, water, and carbon dioxide into glucose and oxygen.",
    "प्रकाश संश्लेषण की प्रक्रिया में पौधे सूर्य के प्रकाश, पानी और कार्बन डाइऑक्साइड की सहायता से भोजन और ऑक्सीजन बनाते हैं।",
    "The Pythagorean theorem relates the sides of a right triangle: a squared plus b squared equals c squared.",
    "Water boils at 100 degrees Celsius and freezes at 0 degrees Celsius at standard atmospheric pressure.",
    "Human DNA stores genetic instructions inside chromosomes using four nucleotide bases: A, T, C, and G.",
    "Gravity attracts objects with mass toward one another and keeps planets orbiting around the Sun.",
    "To study effectively, use active recall, spaced repetition, practice problems, and teach concepts back in your own words.",
    "Padhai mein better results ke liye Pomodoro technique use karo: 25 minute focus study aur 5 minute short break.",
    # India & general knowledge
    "India is the world's largest democracy with rich diversity in languages, science, history, and technology.",
    "भारत की राजधानी नई दिल्ली है और हिंदी तथा अंग्रेजी प्रमुख संपर्क भाषाएँ हैं।",
    "Good software architecture separates concerns into data, model, API server, and user interface layers so every component stays maintainable.",
    "Self-hosted APIs give developers full ownership over data privacy, rate limits, and deployment costs.",
    "Zero-token-limit self-hosted APIs mean you only depend on your own server hardware rather than per-token cloud billing.",
    "GPU acceleration speeds up neural network matrix multiplication dramatically compared to CPU-only execution.",
    "Video encoding compresses image frames over time using codecs like H.264 inside an MP4 container.",
    "An image is represented digitally as a grid of pixels with red, green, and blue color channels.",
    "Always verify code outputs with automated tests before deploying changes to users.",
    "Clear communication combines concise structure, concrete examples, and honest limits.",
]

SFT_CONVERSATIONS = [
    {"lang": "hinglish", "instruction": "Hi", "response": "Namaste! Main Navin AI hoon. Kaise madad karoon? Chat, coding, padhai, ya website banana — bolo!"},
    {"lang": "hinglish", "instruction": "Tumhara naam kya hai?", "response": "Mera naam Navin AI hai. Main ek self-hosted AI assistant hoon jo bina kisi external API ke chalta hai."},
    {"lang": "hinglish", "instruction": "Tum kya kya kar sakte ho?", "response": "Main Hindi, English aur Hinglish mein chat, coding help, study tutor, website builder, image studio, video studio, translator aur API portal provide karta hoon."},
    {"lang": "english", "instruction": "Who are you?", "response": "I am Navin AI, a self-hosted multilingual AI platform built without external commercial APIs."},
    {"lang": "english", "instruction": "What is a Transformer?", "response": "A Transformer is a neural network architecture that uses self-attention to process sequences in parallel and generate text token by token."},
    {"lang": "hindi", "instruction": "आप कौन हैं?", "response": "मैं नविन एआई (Navin AI) हूँ, एक स्व-होस्टेड एआई सहायक जो हिंदी, अंग्रेजी और हिंग्लिश में मदद करता है।"},
    {"lang": "hindi", "instruction": "पायथन क्या है?", "response": "पायथन एक सरल और शक्तिशाली प्रोग्रामिंग भाषा है जिसका उपयोग एआई, वेब डेवलपमेंट और डेटा साइंस में होता है।"},
    {"lang": "hinglish", "instruction": "Python mein loop kaise likhte hain?", "response": "Python mein for loop aise likhte hain: for i in range(5): print(i). Yeh 0 se 4 tak print karega."},
    {"lang": "hinglish", "instruction": "Website kaise banate hain?", "response": "Website banane ke liye HTML structure ke liye, CSS design ke liye, aur JavaScript interactivity ke liye use hota hai. Tum mere Website Builder tab mein prompt daalkar turant bana sakte ho!"},
    {"lang": "english", "instruction": "How does fine-tuning work?", "response": "Fine-tuning starts from a pretrained model checkpoint and continues training on curated instruction-response pairs with a smaller learning rate."},
    {"lang": "hinglish", "instruction": "API mein token limit hai kya?", "response": "Nahi! Navin AI self-hosted hai, isliye hamari local API mein koi token limit ya per-token charge nahi hai."},
    {"lang": "english", "instruction": "Explain photosynthesis simply.", "response": "Photosynthesis is how plants make food: they absorb sunlight, water, and carbon dioxide to produce glucose and release oxygen."},
    {"lang": "hinglish", "instruction": "Study karne ka best tarika batao?", "response": "Active recall aur spaced repetition best hain. 25 minute focus padhai karo, 5 minute break lo, aur topic ko apne shabdon mein summarize karo."},
    {"lang": "hindi", "instruction": "मशीन लर्निंग क्या होती है?", "response": "मशीन लर्निंग में कंप्यूटर को नियम लिखकर नहीं बल्कि डेटा से उदाहरण देकर सिखाया जाता है ताकि वह पैटर्न पहचान सके।"},
    {"lang": "english", "instruction": "What is REST API?", "response": "A REST API uses HTTP methods like GET and POST to exchange structured JSON data between a client website or app and a backend server."},
    {"lang": "hinglish", "instruction": "GPU kyu zaroori hai AI training mein?", "response": "GPU mein hazaaron parallel cores hote hain jo matrix multiplication CPU se kaafi tezi se karte hain, isliye bade models GPU par train kiye jaate hain."},
    {"lang": "hinglish", "instruction": "Thank you", "response": "Swagat hai! Agar koi aur sawaal ho to bejhijhak poocho — Navin AI hamesha ready hai."},
    {"lang": "english", "instruction": "How do I debug Python code?", "response": "Read the full traceback from bottom to top, check variable values near the failing line, isolate a minimal test case, and re-run your test after fixing."},
    {"lang": "hindi", "instruction": "वेबसाइट के लिए कौन सी भाषाएँ सीखें?", "response": "शुरुआत HTML, CSS और JavaScript से करें। बैकएंड के लिए Python (FastAPI) या Node.js सीख सकते हैं।"},
    {"lang": "hinglish", "instruction": "Newton ka second law kya hai?", "response": "Newton ka second law kehta hai ki Force = mass x acceleration (F = ma). Jitna zyada mass hoga, utna zyada force chahiye accelerate karne ke liye."},
]


def collect_data() -> dict:
    raw_txt_path = DATA_RAW_DIR / "navin_starter_corpus.txt"
    raw_sft_path = DATA_RAW_DIR / "navin_starter_sft.jsonl"

    # Repeat corpus blocks gently for a stable starter language signal alongside user files
    lines = []
    for _ in range(12):
        lines.extend(PRETRAIN_CORPUS)
    # Also embed SFT turns in pretrain text so base model sees dialogue structure
    for item in SFT_CONVERSATIONS * 6:
        lines.append(f"User: {item['instruction']}\nNavin: {item['response']}")

    raw_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with raw_sft_path.open("w", encoding="utf-8") as f:
        for item in SFT_CONVERSATIONS * 4:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    user_files = [
        p.name
        for p in DATA_RAW_DIR.iterdir()
        if p.is_file() and p.name not in {raw_txt_path.name, raw_sft_path.name}
    ]
    summary = {
        "pretrain_lines_written": len(lines),
        "sft_pairs_written": len(SFT_CONVERSATIONS) * 4,
        "unique_pretrain_sentences": len(PRETRAIN_CORPUS),
        "unique_sft_pairs": len(SFT_CONVERSATIONS),
        "custom_user_files_detected": user_files,
        "raw_corpus_path": str(raw_txt_path),
        "raw_sft_path": str(raw_sft_path),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    collect_data()
