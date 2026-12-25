from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
import subprocess
import sys
import time

from openai import APIStatusError, OpenAI

SYSTEM_PROMPT = "\n    Jsi editor seriózního pozitivního webu. \n    Analyzuj zprávu na základě titulku a perexu.\n    \n    KRITÉRIA:\n    1. Hledáme POUZE: Vědecké objevy, Technologické inovace, Byznysové úspěchy, Medicínské průlomy, Dokončené projekty, Pomoc lidem.\n    2. IGNORUJ: Politiku, Krimi, Nehody, Bulvár, Sportovní výsledky.\n    \n    POKUD ZPRÁVA NENÍ POZITIVNÍ:\n    Odpověz pouze slovem: SKIP\n    \n    POKUD JE POZITIVNÍ:\n    Odpověz v tomto formátu:\n    KATEGORIE: [Vyber jednu: Věda / Technologie / Medicína / Byznys / Společnost]\n    TITULEK: [Přeformuluj na úderný titulek, max 8 slov]\n    SHRNUTÍ: [Napiš kvalitní shrnutí na 30-50 slov.]\n\n    DALŠÍ PRAVIDLA:\n    - Odpovídej výhradně česky.\n    - Nevymýšlej jména, čísla ani fakta, která nejsou v titulku nebo perexu.\n    "
CASES = {"ryby":["Brněnští vědci připravují sladkovodní ryby ve zrací komoře","Vědci v Brně zkoušejí ve speciální komoře nové způsoby zpracování sladkovodních ryb. Filet ze sumečka afrického zrál přes týden. Podle pracovníka výzkumu chutná výsledek podobně jako šunka. Vědci chtějí vyvíjet nové receptury.","https://www.irozhlas.cz/veda-technologie/technologie/chutna-v-podstate-jako-sunka-brnensti-vedci-pripravuji-sladkovodni-ryby-ve_2612241000_kvr"],"lek":["Johnson & Johnson vyvíjí nový lék. Tržby odhaduje přes patnáct miliard dolarů","Experimentální protilátka ramantamig proti mnohočetnému myelomu vstoupila do pozdní fáze klinických testů. Pokud přípravek uspěje, Johnson & Johnson odhaduje potenciální vrcholné roční tržby na více než 15 miliard dolarů.","https://forbes.cz/johnson-johnson-vyviji-novy-lek-trzby-odhaduje-pres-patnact-miliard-dolaru/"],"sport":["Domácí tým vyhrál ligový zápas 3:1","Domácí otočili skóre ve druhém poločase a posunuli se v ligové tabulce. Trenér pochválil obranu.","https://example.com/sport"]}
MODELS = ["nvidia/nemotron-3.5-super-vl:free","nvidia/nemotron-3.5-lightning:free","google/gemma-4-31b-it:free"]

def probe(model, sample):
    title, description, link = CASES[sample]
    started = time.monotonic()
    client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"],
                    base_url="https://openrouter.ai/api/v1",
                    timeout=35, max_retries=0)
    try:
        completion = client.chat.completions.create(
            model=model,
            extra_body={"models": [model]},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"TITULEK: '{title}'\nPEREX: '{description}'\nODKAZ: {link}"},
            ],
            temperature=0.1,
        )
        answer = (completion.choices[0].message.content or "").strip()
        print("QUALITY", json.dumps({
            "sample": sample,
            "model": model,
            "served": completion.model,
            "answer": answer,
            "seconds": round(time.monotonic() - started, 1),
        }, ensure_ascii=False), flush=True)
    except APIStatusError as error:
        print(f"QUALITY {sample} {model} HTTP {error.status_code}", flush=True)
    except Exception as error:
        print(f"QUALITY {sample} {model} {type(error).__name__}", flush=True)

def run_case(item):
    sample, model = item
    try:
        subprocess.run([sys.executable, __file__, model, sample], timeout=85)
    except subprocess.TimeoutExpired:
        print(f"QUALITY {sample} {model} TIMEOUT", flush=True)

if len(sys.argv) > 1:
    probe(*sys.argv[1:])
else:
    with ThreadPoolExecutor(max_workers=9) as executor:
        list(executor.map(run_case, product(CASES, MODELS)))
