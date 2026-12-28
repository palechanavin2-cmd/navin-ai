"""Offline Coding Helper Engine for Navin AI."""

TEMPLATES = {
    "fastapi": '''from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="My API")

class Item(BaseModel):
    name: str
    price: float

@app.get("/")
def home():
    return {"status": "running", "powered_by": "Navin AI"}

@app.post("/items")
def create_item(item: Item):
    return {"created": item.model_dump()}
''',
    "python": '''def solve(data: list[int]) -> dict:
    """Clean, typed Python starter template."""
    if not data:
        return {"count": 0, "total": 0, "average": 0.0}
    total = sum(data)
    return {
        "count": len(data),
        "total": total,
        "average": round(total / len(data), 2),
        "min": min(data),
        "max": max(data),
    }

if __name__ == "__main__":
    print(solve([10, 20, 30, 45]))
''',
    "javascript": '''// Modern async fetch helper for Navin AI API
async function askNavinAI(message, apiKey) {
  const res = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Authorization": `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      model: "navin-mini",
      messages: [{ role: "user", content: message }],
    }),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}
''',
    "html": '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Navin AI Card Component</title>
  <style>
    body { font-family: system-ui, sans-serif; display: grid; place-items: center; min-height: 100vh; background: #101311; color: #f1f3ee; }
    .card { padding: 28px; border-radius: 16px; background: #181c19; border: 1px solid #2c332d; max-width: 380px; }
    button { background: #e8a838; color: #121212; border: none; padding: 10px 18px; border-radius: 8px; font-weight: 600; cursor: pointer; }
  </style>
</head>
<body>
  <div class="card">
    <h2>Hello from Navin AI</h2>
    <p>Clean, responsive HTML/CSS component built offline.</p>
    <button onclick="this.textContent='Clicked!'">Click Me</button>
  </div>
</body>
</html>
''',
    "sql": '''-- Create users and orders tables with proper foreign key
CREATE TABLE users (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  email TEXT UNIQUE NOT NULL,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE orders (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL,
  amount REAL NOT NULL,
  status TEXT DEFAULT 'pending',
  FOREIGN KEY (user_id) REFERENCES users(id)
);

-- Top spending customers
SELECT u.name, SUM(o.amount) AS total_spent
FROM users u
JOIN orders o ON o.user_id = u.id
GROUP BY u.id
ORDER BY total_spent DESC
LIMIT 10;
''',
    "react": '''import { useState } from "react";

export function Counter() {
  const [count, setCount] = useState(0);
  return (
    <div style={{ padding: 24, borderRadius: 12, background: "#181c19", color: "#fff" }}>
      <h3>Count: {count}</h3>
      <button onClick={() => setCount((c) => c + 1)}>Increment</button>
      <button onClick={() => setCount(0)} style={{ marginLeft: 8 }}>Reset</button>
    </div>
  );
}
''',
    "cpp": '''#include <iostream>
#include <vector>
#include <algorithm>

int main() {
    std::vector<int> nums = {5, 2, 9, 1, 7};
    std::sort(nums.begin(), nums.end());
    for (int n : nums) std::cout << n << " ";
    std::cout << std::endl;
    return 0;
}
''',
}


def assist_code(prompt: str, language: str = "python", task: str = "generate") -> dict:
    p = prompt.lower()
    lang_key = language.lower().strip()
    if lang_key not in TEMPLATES:
        if "sql" in p or "database" in p:
            lang_key = "sql"
        elif "react" in p or "jsx" in p:
            lang_key = "react"
        elif "fastapi" in p or "api" in p:
            lang_key = "fastapi"
        elif "html" in p or "css" in p:
            lang_key = "html"
        elif "c++" in p or "cpp" in p:
            lang_key = "cpp"
        elif "js" in p or "javascript" in p:
            lang_key = "javascript"
        else:
            lang_key = "python"

    code = TEMPLATES[lang_key]

    if task == "debug":
        tips = [
            "1. Error message aur traceback ki LAST line pehle padho (exact error type wahi hota hai).",
            "2. Line number check karo aur wahan ke variables ki value print/inspect karo.",
            "3. Common bugs: indentation error, NoneType attribute error, missing import, wrong dict key, ya async await miss hona.",
            "4. Minimal reproducible snippet bana kar isolate karo, fix karo, aur test dubara chalao.",
        ]
        if "syntax" in p:
            tips.append("• SyntaxError hint: Colon (`:`), bracket `()`, `{}`, `[]`, ya missing quote check karo.")
        if "indentation" in p:
            tips.append("• IndentationError hint: Spaces aur tabs mix mat karo — hamesha 4 spaces use karo.")
        if "keyerror" in p:
            tips.append("• KeyError hint: `d['key']` ke badle `d.get('key', default)` use karo.")
        if "typeerror" in p:
            tips.append("• TypeError hint: Argument count aur variable types (`str` vs `int` vs `None`) check karo.")
        return {
            "task": "debug",
            "language": lang_key,
            "summary": "Navin AI Offline Debugging Checklist",
            "explanation": "\n".join(tips),
            "code": code,
        }

    if task == "explain":
        explanation = (
            f"**{lang_key.upper()} Code Explanation:**\n"
            f"- Structure: Code modular aur readable functions mein divide kiya gaya hai.\n"
            f"- Input handling: Edge cases (empty list / invalid response) ko safe rakha gaya hai.\n"
            f"- Tip: Is template ko apni requirement ke hisaab se extend karo aur unit tests likho.\n"
            f"- Prompt context: {prompt}"
        )
        return {
            "task": "explain",
            "language": lang_key,
            "summary": f"{lang_key.upper()} Walkthrough",
            "explanation": explanation,
            "code": code,
        }

    if task == "optimize":
        return {
            "task": "optimize",
            "language": lang_key,
            "summary": f"{lang_key.upper()} Performance & Clean Code Checklist",
            "explanation": (
                "• Nested O(n²) loops ko hash map / set lookup (O(n)) se replace karo.\n"
                "• Database queries mein index aur LIMIT use karo.\n"
                "• Repeated calculations cache karo (`functools.lru_cache`).\n"
                "• Large files line-by-line stream karo instead of full memory load.\n"
                "• Type hints + docstrings add karo taaki maintenance easy rahe."
            ),
            "code": code,
        }

    # Default: generate
    return {
        "task": "generate",
        "language": lang_key,
        "summary": f"Ready-to-run {lang_key.upper()} starter for: {prompt}",
        "explanation": (
            f"Yeh clean, zero-dependency {lang_key.upper()} starter code tumhare prompt ke liye tayar hai. "
            f"Copy karke apne project mein directly use karo!"
        ),
        "code": code,
    }
