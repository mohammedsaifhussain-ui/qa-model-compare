# Comparative Performance Evaluation of Open-Source and Commercial Foundation Models for QA

Benchmark pipeline comparing three deployment tiers on a 12-question QA set.

## Models
- gemini-3.1-flash-lite (commercial API, Google AI Studio)
- openai/gpt-oss-120b (open-source, hosted via Groq)
- qwen2.5:3b-instruct (open-source, local via Ollama)

## Results (36 responses, 0 errors)
| Model | Avg keyword F1 | Avg latency (s) | Avg tok/s |
|---|---|---|---|
| gemini-3.1-flash-lite | 0.390 | 0.77 | 69.1 |
| openai/gpt-oss-120b | 0.433 | 0.53 | 172.7 |
| qwen2.5:3b-instruct | 0.432 | 8.57 | 4.7 |

## Setup
1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and fill API keys
3. Start Ollama: `ollama serve` and `ollama pull qwen2.5:3b-instruct`
4. Run: `python main.py`

## Pipeline
`data/questions.json` -> `app.py` -> `results/comparison.csv` -> `evaluation.py` -> `results/scores.csv` + `summary.json` -> `charts.py` -> `results/*.png`

## Files
- `app.py` — queries all three models, measures latency/tokens, writes comparison.csv
- `evaluation.py` — keyword-set F1 scoring vs reference answers
- `charts.py` — latency, throughput, accuracy bar charts
- `main.py` — runs the three stages in order
- `data/questions.json` — 12-question benchmark
