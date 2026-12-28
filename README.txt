terminalA:
python model_server.py --model requesty

python .\model_server.py --model requesty --requesty-model nemotron-3-nano-omni-30b-a3b-reasoning --host 127.0.0.1 --port 8765 --max-new-tokens 20000 --thinking of --reasoning-effort none --reasoning-budget 8192 --temperature 0.6 --top-p 0.95 --seed 42 --tool-calling on

python .\model_server.py --model requesty --requesty-model gemma-4-31b-it --host 127.0.0.1 --port 8765 --max-new-tokens 8000 --thinking on --reasoning-effort high --temperature 1.0 --top-p 0.95 --tool-calling on

python .\model_server.py --model requesty --requesty-model nemotron-3.5-lightning-30b-a3b --host 127.0.0.1 --port 8765 --max-new-tokens 32768 --thinking on --reasoning-effort low --reasoning-budget 8192 --temperature 1.0 --top-p 0.95 --seed 42 --tool-calling on

terminalB:
python main.py
_________________________________________
Difficulty:9/10

Solve the following double integral exactly:

I = integral from 0 to 1 of integral from 0 to 1 of

[ln^2(x) * ln^2(y) * ln^2(1 - x*y) / (1 - x*y)] dx dy