"""Conversa de 3 turnos (temperatura 0) contra o servidor; mede cada turno. Uso: conversa.py <rótulo>"""
import json, sys, time, urllib.request

base = "http://127.0.0.1:8000/v1"
modelo = json.load(urllib.request.urlopen(base + "/models"))["data"][0]["id"]
msgs = [{"role": "system", "content":
         "Você é um assistente de programação que roda num notebook. Responda sempre em português, "
         "de forma curta e direta, sem enfeites. Quando não souber algo, diga que não sabe. "
         "Nunca invente nomes de arquivos, funções ou comandos que não existam."}]
perguntas = ["o que é uma variável em python?", "e uma lista?", "dê um exemplo curto das duas juntas"]
for i, p in enumerate(perguntas, 1):
    msgs.append({"role": "user", "content": p})
    corpo = {"model": modelo, "max_tokens": 40, "temperature": 0, "messages": msgs}
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(corpo).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    txt = r["choices"][0]["message"]["content"]
    print(f"{sys.argv[1]} turno {i}: {time.time() - t:6.1f}s | tokens {r['usage']['prompt_tokens']} | {txt!r}")
    msgs.append({"role": "assistant", "content": txt})
