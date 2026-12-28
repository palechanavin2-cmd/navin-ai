"""Offline Website Builder Engine for Navin AI.

Generates complete, responsive, single-file HTML/CSS/JS websites from natural-language prompts
with live interactivity, curated color themes, and clean typography.
"""

import html
import re


THEMES = {
    "amber_dark": {
        "bg": "#111412",
        "surface": "#181d19",
        "text": "#f3f4ef",
        "muted": "#a7b0a9",
        "accent": "#e8a838",
        "accent_ink": "#15120c",
        "border": "#2a322c",
    },
    "emerald_light": {
        "bg": "#f6f8f5",
        "surface": "#ffffff",
        "text": "#16201a",
        "muted": "#56635b",
        "accent": "#187a58",
        "accent_ink": "#ffffff",
        "border": "#dce4de",
    },
    "terracotta_warm": {
        "bg": "#faf6f0",
        "surface": "#ffffff",
        "text": "#231a15",
        "muted": "#6c5b51",
        "accent": "#c25536",
        "accent_ink": "#ffffff",
        "border": "#e8ddd3",
    },
    "ocean_slate": {
        "bg": "#0e151a",
        "surface": "#141f26",
        "text": "#edf3f6",
        "muted": "#9cb0bc",
        "accent": "#3ba3c4",
        "accent_ink": "#091318",
        "border": "#223440",
    },
}


def _detect_template(prompt: str) -> str:
    p = prompt.lower()
    if any(k in p for k in ["shop", "store", "ecommerce", "buy", "dukaan", "product", "mart"]):
        return "store"
    if any(k in p for k in ["cafe", "restaurant", "food", "bakery", "chai", "coffee", "dhaba"]):
        return "restaurant"
    if any(k in p for k in ["school", "coaching", "course", "academy", "study", "classes", "tutor"]):
        return "academy"
    if any(k in p for k in ["portfolio", "developer", "designer", "freelancer", "resume", "cv"]):
        return "portfolio"
    return "startup"


def _extract_brand(prompt: str, template: str) -> str:
    m = re.search(r"(?:named|called|name|naam)\s+['\"]?([A-Za-z0-9\s]{2,26})['\"]?", prompt, re.I)
    if m:
        return m.group(1).strip().title()
    defaults = {
        "store": "Navin Kart",
        "restaurant": "Spice & Craft",
        "academy": "Navin Academy",
        "portfolio": "Navin Studio",
        "startup": "Navin Launch",
    }
    return defaults[template]


def build_website(prompt: str, brand_name: str = "", theme: str = "amber_dark") -> dict:
    template = _detect_template(prompt)
    brand = html.escape(brand_name.strip() or _extract_brand(prompt, template))
    safe_prompt = html.escape(prompt.strip() or f"Modern {template} website")
    t = THEMES.get(theme, THEMES["amber_dark"])

    content_map = {
        "store": {
            "eyebrow": "CURATED ONLINE STORE",
            "headline": f"Quality essentials delivered by {brand}.",
            "sub": f"Built from your idea: {safe_prompt}. Browse featured items, add to cart live, and check out seamlessly.",
            "cta": "Explore Products",
            "cards": [
                ("Smart Desk Lamp", "₹1,499", "Warm dimming LED lamp crafted for late-night study and coding sessions."),
                ("Minimal Backpack", "₹2,299", "Water-resistant daily pack with padded laptop sleeve and hidden pocket."),
                ("Mechanical Keyboard", "₹3,499", "Crisp tactile switches built for developers, writers, and creators."),
            ],
            "interactive": True,
        },
        "restaurant": {
            "eyebrow": "HANDCRAFTED KITCHEN & CAFE",
            "headline": f"Fresh flavors, warm hospitality at {brand}.",
            "sub": f"Crafted for: {safe_prompt}. Seasonal ingredients, bold spices, and freshly brewed coffee every day.",
            "cta": "View Menu",
            "cards": [
                ("Masala Chai & Bun", "₹120", "Slow-brewed Assam tea infused with cardamom, ginger, and toasted butter bun."),
                ("Smoky Paneer Bowl", "₹280", "Charred cottage cheese over herbed jeera rice with mint yogurt drizzle."),
                ("Cold Brew Tonic", "₹190", "18-hour cold brew layered over citrus tonic water and fresh orange peel."),
            ],
            "interactive": False,
        },
        "academy": {
            "eyebrow": "LEARNING & COACHING PLATFORM",
            "headline": f"Master real skills faster with {brand}.",
            "sub": f"Tailored for: {safe_prompt}. Structured live lessons, bilingual Hindi/English notes, and hands-on quizzes.",
            "cta": "Start Learning",
            "cards": [
                ("Python & AI Bootcamp", "8 Weeks", "Build real neural networks, APIs, and automation tools from scratch."),
                ("Web Development Track", "6 Weeks", "Master HTML, CSS, JavaScript, and responsive product design."),
                ("Exam Prep & Tutoring", "Self-Paced", "Daily active recall quizzes, revision roadmaps, and doubt clearing."),
            ],
            "interactive": False,
        },
        "portfolio": {
            "eyebrow": "CREATIVE ENGINEER & DESIGNER",
            "headline": f"Designing and building thoughtful digital products — {brand}.",
            "sub": f"Inspired by: {safe_prompt}. Focused on clean architecture, fast web experiences, and human-friendly AI.",
            "cta": "See Projects",
            "cards": [
                ("Navin AI Platform", "AI / Full-Stack", "Self-hosted multilingual AI assistant with custom Transformer training pipeline."),
                ("Commerce Web App", "Frontend", "Responsive storefront achieving crisp speed and smooth cart transitions."),
                ("Study Planner UI", "Product Design", "Calm distraction-free dashboard helping students track daily goals."),
            ],
            "interactive": False,
        },
        "startup": {
            "eyebrow": "MODERN PRODUCT PLATFORM",
            "headline": f"Turn bold ideas into reality with {brand}.",
            "sub": f"Created for: {safe_prompt}. Fast setup, zero hidden limits, and clear tools built for real teams.",
            "cta": "Get Started",
            "cards": [
                ("Fast & Lightweight", "01", "Clean architecture designed to load instantly across mobile and desktop."),
                ("Total Ownership", "02", "No vendor lock-in or surprise per-token bills — host anywhere you want."),
                ("Multilingual Ready", "03", "Designed to communicate naturally across English, Hindi, and Hinglish."),
            ],
            "interactive": False,
        },
    }

    c = content_map[template]
    cards_html = "\n".join(
        f"""
        <article class="card">
          <div class="card-meta">{meta}</div>
          <h3>{title}</h3>
          <p>{desc}</p>
          {"<button class='card-btn' onclick='addToCart(\"" + title + "\")'>Add to Cart</button>" if c["interactive"] else ""}
        </article>"""
        for title, meta, desc in c["cards"]
    )

    cart_bar = (
        '<button class="nav-cta" id="cart-btn" onclick="alert(\'Cart items: \' + cartCount)">Cart (0)</button>'
        if c["interactive"]
        else f'<a class="nav-cta" href="#contact">{c["cta"]}</a>'
    )

    page_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{brand} — Built with Navin AI</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;700&display=swap" rel="stylesheet" />
  <style>
    :root {{
      --bg: {t["bg"]};
      --surface: {t["surface"]};
      --text: {t["text"]};
      --muted: {t["muted"]};
      --accent: {t["accent"]};
      --accent-ink: {t["accent_ink"]};
      --border: {t["border"]};
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Inter', system-ui, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.6;
      -webkit-font-smoothing: antialiased;
    }}
    .container {{ max-width: 1120px; margin: 0 auto; padding: 0 24px; }}
    header {{
      border-bottom: 1px solid var(--border);
      position: sticky; top: 0; z-index: 10;
      background: color-mix(in srgb, var(--bg) 90%, transparent);
      backdrop-filter: blur(10px);
    }}
    nav {{ display: flex; justify-content: space-between; align-items: center; height: 68px; }}
    .logo {{ font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 1.2rem; letter-spacing: -0.02em; }}
    .nav-links {{ display: flex; align-items: center; gap: 24px; }}
    .nav-links a {{ color: var(--muted); text-decoration: none; font-size: 0.92rem; transition: color .2s; }}
    .nav-links a:hover {{ color: var(--text); }}
    .nav-cta, .btn-primary {{
      background: var(--accent); color: var(--accent-ink);
      border: none; border-radius: 10px; padding: 10px 18px;
      font-weight: 600; font-size: 0.92rem; text-decoration: none;
      cursor: pointer; transition: transform .15s, opacity .15s; display: inline-block;
    }}
    .nav-cta:hover, .btn-primary:hover {{ transform: translateY(-1px); opacity: .92; }}
    .hero {{ padding: 88px 0 72px; max-width: 760px; }}
    .eyebrow {{ font-size: 0.78rem; font-weight: 600; letter-spacing: 0.14em; color: var(--accent); margin-bottom: 16px; }}
    h1 {{
      font-family: 'Space Grotesk', sans-serif;
      font-size: clamp(2.2rem, 5vw, 3.6rem);
      line-height: 1.1; letter-spacing: -0.03em; margin-bottom: 20px;
    }}
    .hero p {{ color: var(--muted); font-size: 1.08rem; margin-bottom: 32px; max-width: 600px; }}
    .hero-actions {{ display: flex; gap: 14px; flex-wrap: wrap; }}
    .btn-ghost {{
      border: 1px solid var(--border); color: var(--text); background: transparent;
      border-radius: 10px; padding: 10px 18px; text-decoration: none; font-weight: 500;
    }}
    .section {{ padding: 64px 0; border-top: 1px solid var(--border); }}
    .section-title {{ font-family: 'Space Grotesk', sans-serif; font-size: 1.7rem; letter-spacing: -0.02em; margin-bottom: 28px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 20px; }}
    .card {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 16px; padding: 26px; display: flex; flex-direction: column; gap: 12px;
      transition: transform .2s ease;
    }}
    .card:hover {{ transform: translateY(-3px); }}
    .card-meta {{ color: var(--accent); font-weight: 600; font-size: 0.85rem; }}
    .card h3 {{ font-family: 'Space Grotesk', sans-serif; font-size: 1.2rem; }}
    .card p {{ color: var(--muted); font-size: 0.94rem; flex: 1; }}
    .card-btn {{
      margin-top: 8px; padding: 9px 14px; border-radius: 8px; border: 1px solid var(--border);
      background: transparent; color: var(--text); font-weight: 600; cursor: pointer;
    }}
    .card-btn:hover {{ background: var(--accent); color: var(--accent-ink); border-color: var(--accent); }}
    form {{ display: grid; gap: 14px; max-width: 520px; }}
    input, textarea {{
      width: 100%; padding: 12px 14px; border-radius: 10px;
      border: 1px solid var(--border); background: var(--surface); color: var(--text);
      font-family: inherit; font-size: 0.95rem;
    }}
    footer {{ padding: 36px 0; border-top: 1px solid var(--border); color: var(--muted); font-size: 0.88rem; text-align: center; }}
    @media (max-width: 640px) {{ .nav-links a:not(.nav-cta) {{ display: none; }} .hero {{ padding: 56px 0 48px; }} }}
  </style>
</head>
<body>
  <header>
    <div class="container">
      <nav>
        <div class="logo">{brand}</div>
        <div class="nav-links">
          <a href="#features">Highlights</a>
          <a href="#contact">Contact</a>
          {cart_bar}
        </div>
      </nav>
    </div>
  </header>

  <main class="container">
    <section class="hero">
      <div class="eyebrow">{c["eyebrow"]}</div>
      <h1>{c["headline"]}</h1>
      <p>{c["sub"]}</p>
      <div class="hero-actions">
        <a class="btn-primary" href="#features">{c["cta"]}</a>
        <a class="btn-ghost" href="#contact">Contact Us</a>
      </div>
    </section>

    <section class="section" id="features">
      <h2 class="section-title">Featured Highlights</h2>
      <div class="grid">
        {cards_html}
      </div>
    </section>

    <section class="section" id="contact">
      <h2 class="section-title">Get in Touch</h2>
      <form onsubmit="handleSubmit(event)">
        <input type="text" placeholder="Your Name" required />
        <input type="email" placeholder="Email Address" required />
        <textarea rows="4" placeholder="Tell us what you need..." required></textarea>
        <div><button class="btn-primary" type="submit">Send Message</button></div>
        <p id="form-status" style="color: var(--accent); font-weight: 500;"></p>
      </form>
    </section>
  </main>

  <footer>
    <div class="container">© 2026 {brand} — Generated offline with Navin AI Website Builder</div>
  </footer>

  <script>
    let cartCount = 0;
    function addToCart(name) {{
      cartCount += 1;
      const btn = document.getElementById('cart-btn');
      if (btn) btn.textContent = 'Cart (' + cartCount + ')';
      alert(name + ' added to cart!');
    }}
    function handleSubmit(e) {{
      e.preventDefault();
      document.getElementById('form-status').textContent = 'Thank you! Your message has been received.';
      e.target.reset();
    }}
  </script>
</body>
</html>"""

    return {
        "brand": brand_name.strip() or _extract_brand(prompt, template),
        "template": template,
        "theme": theme,
        "html": page_html,
    }
