"""Pedido curto e determinístico (temperatura 0). Uso: pedir.py <rótulo>"""
import json, sys, time, urllib.request
sistema = ("Você é um assistente de programação que roda num notebook. Responda sempre em português, "
           "de forma curta e direta, sem enfeites. Quando não souber algo, diga que não sabe. "
           "Nunca invente nomes de arquivos, funções ou comandos que não existam.")
corpo = {"model": "qwen36", "max_tokens": 24, "temperature": 0,
         "messages": [{"role": "system", "content": sistema},
                      {"role": "user", "content": sys.argv[2] if len(sys.argv) > 2 else "oi"}]}
req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=json.dumps(corpo).encode(),
                             headers={"Content-Type": "application/json"})
t = time.time()
r = json.load(urllib.request.urlopen(req, timeout=3600))
print(f"{sys.argv[1]}: {time.time()-t:6.1f}s | tokens {r['usage']['prompt_tokens']} | {r['choices'][0]['message']['content']!r}")
