import os
import time

from openai import APIStatusError, OpenAI

client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    timeout=25,
    max_retries=0,
)
system_prompt = "\n    Jsi editor seriózního pozitivního webu. \n    Analyzuj zprávu na základě titulku a perexu.\n    \n    KRITÉRIA:\n    1. Hledáme POUZE: Vědecké objevy, Technologické inovace, Byznysové úspěchy, Medicínské průlomy, Dokončené projekty, Pomoc lidem.\n    2. IGNORUJ: Politiku, Krimi, Nehody, Bulvár, Sportovní výsledky.\n    \n    POKUD ZPRÁVA NENÍ POZITIVNÍ:\n    Odpověz pouze slovem: SKIP\n    \n    POKUD JE POZITIVNÍ:\n    Odpověz v tomto formátu:\n    KATEGORIE: [Vyber jednu: Věda / Technologie / Medicína / Byznys / Společnost]\n    TITULEK: [Přeformuluj na úderný titulek, max 8 slov]\n    SHRNUTÍ: [Napiš kvalitní shrnutí na 30-50 slov.]\n\n    DALŠÍ PRAVIDLA:\n    - Odpovídej výhradně česky.\n    - Nevymýšlej jména, čísla ani fakta, která nejsou v titulku nebo perexu.\n    "
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": (
        "TITULEK: 'Vědci vyvinuli levnější solární článek'\n"
        "PEREX: 'Výzkumný tým vyvinul solární článek, jehož výroba "
        "spotřebuje méně materiálu. První laboratorní testy potvrdily "
        "stejnou účinnost jako u běžného článku.'\n"
        "ODKAZ: https://example.com/solarni-clanek"
    )},
]
models = ["google/gemma-4-31b-it:free","nvidia/nemotron-3-ultra-550b-a55b:free","google/gemma-4-26b-a4b-it:free","nvidia/nemotron-3.5-lightning:free","z-ai/glm-5.3:free","openrouter/free"]
passed = 0
for model in models:
    started = time.monotonic()
    try:
        response = client.chat.completions.create(
            model=model,
            extra_body={"models": [model]},
            messages=messages,
            temperature=0.1,
        )
        answer = (response.choices[0].message.content or "").strip()
        valid = all(label in answer for label in ("KATEGORIE:", "TITULEK:", "SHRNUTÍ:"))
        passed += int(valid)
        print(f"PROBE {model} HTTP 200 valid={valid} served={response.model} seconds={time.monotonic() - started:.1f}", flush=True)
    except APIStatusError as error:
        print(f"PROBE {model} HTTP {error.status_code} {error.message[:220]}", flush=True)
    except Exception as error:
        print(f"PROBE {model} {type(error).__name__}", flush=True)
    time.sleep(3.5)
print(f"PROBE passed={passed}/{len(models)}", flush=True)
raise SystemExit(0 if passed else 1)
