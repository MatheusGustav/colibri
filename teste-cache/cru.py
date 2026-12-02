"""Manda uma mensagem crua (sem texto de sistema) e mede os tempos. Uso: cru.py <arquivo-ou-texto>"""
import json, os, sys, time, urllib.request

arg = sys.argv[1]
texto = open(arg).read() if os.path.isfile(arg) else arg
modelo = json.load(urllib.request.urlopen("http://127.0.0.1:8000/v1/models"))["data"][0]["id"]
corpo = {"model": modelo, "max_tokens": 150, "temperature": 0, "stream": True,
         "stream_options": {"include_usage": True},
         "messages": [{"role": "user", "content": texto}]}
req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=json.dumps(corpo).encode(),
                             headers={"Content-Type": "application/json"})
inicio = time.time(); primeira = None; partes = []; uso = {}
with urllib.request.urlopen(req, timeout=3600) as resp:
    for linha in resp:
        linha = linha.decode().strip()
        if not linha.startswith("data: ") or linha == "data: [DONE]":
            continue
        ev = json.loads(linha[6:])
        uso = ev.get("usage") or uso
        for c in ev.get("choices", []):
            p = c.get("delta", {}).get("content")
            if p:
                primeira = primeira or time.time()
                partes.append(p)
fim = time.time()
n = uso.get("completion_tokens", 0)
print(f"tokens enviados: {uso.get('prompt_tokens')} | tokens respondidos: {n}")
print(f"até a 1ª palavra: {primeira - inicio:.1f} s | total: {fim - inicio:.1f} s"
      + (f" | velocidade: {(n - 1) / (fim - primeira):.2f} tokens/s" if n > 1 else ""))
print("resposta:", "".join(partes).strip())
