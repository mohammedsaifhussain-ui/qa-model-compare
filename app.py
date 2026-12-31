import json
import os
import time
import csv
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from google import genai
from google.genai import types
from groq import Groq
from openai import OpenAI

load_dotenv()
console = Console()

GEMINI_MODEL = "gemini-3.1-flash-lite"
GROQ_MODEL = "openai/gpt-oss-120b"
LOCAL_MODEL = "qwen2.5:3b-instruct"

SYSTEM_PROMPT = "You are a helpful assistant. Answer accurately and concisely in 2 to 4 sentences."
TEMPERATURE = 0.0
SLEEP_BETWEEN_CALLS = 3.0

gemini_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(timeout=30000),
)
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
local_client = OpenAI(base_url="http://localhost:11434/v1/", api_key="ollama")


def ask_gemini(question):
    start = time.perf_counter()
    try:
        resp = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=TEMPERATURE,
            ),
        )
        latency = time.perf_counter() - start
        usage = resp.usage_metadata
        return {
            "answer": (resp.text or "").strip(),
            "latency": latency,
            "prompt_tokens": getattr(usage, "prompt_token_count", None),
            "completion_tokens": getattr(usage, "candidates_token_count", None),
            "error": None,
        }
    except Exception as e:
        return {"answer": "", "latency": time.perf_counter() - start,
                "prompt_tokens": None, "completion_tokens": None, "error": str(e)}


def ask_groq(question):
    start = time.perf_counter()
    try:
        resp = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            temperature=TEMPERATURE,
            reasoning_effort="low",
        )
        latency = time.perf_counter() - start
        return {
            "answer": resp.choices[0].message.content.strip(),
            "latency": latency,
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "error": None,
        }
    except Exception as e:
        return {"answer": "", "latency": time.perf_counter() - start,
                "prompt_tokens": None, "completion_tokens": None, "error": str(e)}


def ask_local(question):
    start = time.perf_counter()
    try:
        resp = local_client.chat.completions.create(
            model=LOCAL_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            temperature=TEMPERATURE,
            max_tokens=500,
        )
        latency = time.perf_counter() - start
        return {
            "answer": resp.choices[0].message.content.strip(),
            "latency": latency,
            "prompt_tokens": resp.usage.prompt_tokens if resp.usage else None,
            "completion_tokens": resp.usage.completion_tokens if resp.usage else None,
            "error": None,
        }
    except Exception as e:
        return {"answer": "", "latency": time.perf_counter() - start,
                "prompt_tokens": None, "completion_tokens": None, "error": str(e)}


def token_throughput(res):
    if res["error"] or not res["completion_tokens"] or res["latency"] <= 0:
        return None
    return res["completion_tokens"] / res["latency"]


def main():
    questions = json.loads(Path("data/questions.json").read_text(encoding="utf-8-sig"))
    rows = []
    summary = {
        "gemini": {"lat": [], "tps": [], "errors": 0, "tok": 0},
        "groq":   {"lat": [], "tps": [], "errors": 0, "tok": 0},
        "local":  {"lat": [], "tps": [], "errors": 0, "tok": 0},
    }

    console.print(Panel(
        f"Loaded {len(questions)} questions\n"
        f"Commercial (Gemini) : {GEMINI_MODEL}\n"
        f"Open-source (Groq)  : {GROQ_MODEL}\n"
        f"Open-source (Local) : {LOCAL_MODEL} (Ollama)",
        title="Model Comparison Run", style="bold cyan"
    ))

    for item in questions:
        q = item["question"]
        console.print(f"\n[bold]Q{item['id']}.[/bold] {q}")

        g = ask_gemini(q)
        time.sleep(SLEEP_BETWEEN_CALLS)
        o = ask_groq(q)
        time.sleep(SLEEP_BETWEEN_CALLS)
        l = ask_local(q)
        time.sleep(SLEEP_BETWEEN_CALLS)

        model_results = [
            ("gemini", GEMINI_MODEL, g),
            ("groq", GROQ_MODEL, o),
            ("local", LOCAL_MODEL, l),
        ]

        for key, model_name, res in model_results:
            if res["error"]:
                summary[key]["errors"] += 1
            else:
                summary[key]["lat"].append(res["latency"])
                tps = token_throughput(res)
                if tps:
                    summary[key]["tps"].append(tps)
                summary[key]["tok"] += (res["completion_tokens"] or 0)

            rows.append({
                "question_id": item["id"],
                "question": q,
                "reference": item["reference"],
                "model": model_name,
                "answer": res["answer"],
                "latency_s": round(res["latency"], 3),
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "tokens_per_sec": round(token_throughput(res), 2) if token_throughput(res) else "",
                "error": res["error"] or "",
            })

        t = Table(show_lines=True, expand=True)
        t.add_column("Model", style="magenta", width=22)
        t.add_column("Latency (s)", justify="right", width=11)
        t.add_column("Tokens", justify="right", width=8)
        t.add_column("Tok/s", justify="right", width=8)
        t.add_column("Answer", overflow="fold")

        for label, res in [
            (f"Commercial ({GEMINI_MODEL})", g),
            (f"Open-Groq ({GROQ_MODEL})", o),
            (f"Open-Local ({LOCAL_MODEL})", l),
        ]:
            if res["error"]:
                t.add_row(label, f"{res['latency']:.2f}", "-", "-", f"[red]ERROR: {res['error'][:160]}[/red]")
            else:
                tps = token_throughput(res)
                t.add_row(
                    label,
                    f"{res['latency']:.2f}",
                    str(res["completion_tokens"]),
                    f"{tps:.2f}" if tps else "-",
                    res["answer"],
                )
        console.print(t)

    Path("results").mkdir(exist_ok=True)
    csv_path = Path("results/comparison.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    console.print("\n[bold green]=== AGGREGATE RESULTS ===[/bold green]")
    agg = Table(show_header=True, header_style="bold cyan")
    agg.add_column("Model")
    agg.add_column("Avg latency (s)", justify="right")
    agg.add_column("Avg tok/s", justify="right")
    agg.add_column("Total output tokens", justify="right")
    agg.add_column("Errors", justify="right")

    for key, name in [("gemini", GEMINI_MODEL), ("groq", GROQ_MODEL), ("local", LOCAL_MODEL)]:
        s = summary[key]
        avg_lat = sum(s["lat"]) / len(s["lat"]) if s["lat"] else 0
        avg_tps = sum(s["tps"]) / len(s["tps"]) if s["tps"] else 0
        agg.add_row(name, f"{avg_lat:.2f}", f"{avg_tps:.2f}", str(s["tok"]), str(s["errors"]))
    console.print(agg)

    console.print(f"\n[green]Saved {len(rows)} rows to {csv_path}[/green]")


if __name__ == "__main__":
    main()




