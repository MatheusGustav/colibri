"""Sequência de ferramentas contra o serve (temperatura 0). Uso: ferramentas.py <rótulo> [think]"""
import json, sys, time, urllib.request, pathlib
base = "http://127.0.0.1:8000/v1"
raiz = pathlib.Path(__file__).parent / "proj"
think = len(sys.argv) > 2 and sys.argv[2] == "think"
tools = [
    {"type": "function", "function": {"name": "listar_arquivos", "description": "Lista os arquivos do projeto.",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "ler_arquivo", "description": "Lê linhas de um arquivo do projeto (numeradas).",
     "parameters": {"type": "object", "properties": {
         "caminho": {"type": "string", "description": "caminho relativo"},
         "inicio": {"type": "integer", "description": "primeira linha (1 = começo)"},
         "fim": {"type": "integer", "description": "última linha"}}, "required": ["caminho"]}}},
    {"type": "function", "function": {"name": "buscar", "description": "Busca um texto nos arquivos e devolve arquivo:linha:conteúdo.",
     "parameters": {"type": "object", "properties": {"termo": {"type": "string"}}, "required": ["termo"]}}},
]
def executar(nome, a):
    if nome == "listar_arquivos":
        return "\n".join(p.name for p in sorted(raiz.iterdir()))
    if nome == "ler_arquivo":
        linhas = (raiz / a["caminho"]).read_text().splitlines()
        i, f = int(a.get("inicio", 1)), int(a.get("fim", len(linhas)))
        return "\n".join(f"{n}: {linhas[n-1]}" for n in range(max(1, i), min(f, len(linhas)) + 1))
    if nome == "buscar":
        return "\n".join(f"{p.name}:{n}:{l}" for p in sorted(raiz.iterdir()) for n, l in enumerate(p.read_text().splitlines(), 1) if a["termo"] in l) or "(nada)"
    raise KeyError(nome)
msgs = [{"role": "system", "content": "Você é um agente de programação. Use as ferramentas para investigar antes de responder. Responda em português, curto."},
        {"role": "user", "content": "A função total do projeto está devolvendo valor errado. Ache o bug e diga a linha e a correção."}]
ok_calls = bad_calls = 0
t0 = time.time()
for passo in range(1, 7):
    corpo = {"model": "qwen36", "max_tokens": 700, "temperature": 0, "messages": msgs, "tools": tools, "enable_thinking": think}
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/chat/completions", data=json.dumps(corpo).encode(), headers={"Content-Type": "application/json"}), timeout=3600))
    m = r["choices"][0]["message"]
    calls = m.get("tool_calls") or []
    print(f"  passo {passo}: {time.time()-t:5.1f}s prompt={r['usage']['prompt_tokens']} gerou={r['usage']['completion_tokens']} "
          f"chamadas={[(c['function']['name'], json.loads(c['function']['arguments'])) for c in calls]} texto={(m.get('content') or '')[:120]!r}")
    volta = {"role": "assistant", "content": m.get("content") or "", "tool_calls": calls or None}
    if m.get("reasoning_content"): volta["reasoning_content"] = m["reasoning_content"]
    if not calls:
        volta.pop("tool_calls"); msgs.append(volta); break
    msgs.append(volta)
    for c in calls:
        try:
            saida = executar(c["function"]["name"], json.loads(c["function"]["arguments"])); ok_calls += 1
        except Exception as e:
            saida = f"erro: {e}"; bad_calls += 1
        msgs.append({"role": "tool", "tool_call_id": c["id"], "content": saida})
final = msgs[-1].get("content", "") if msgs[-1]["role"] == "assistant" else ""
acertou = "13" in final and "+=" in final
print(f"{sys.argv[1]}: {time.time()-t0:.0f}s | chamadas ok={ok_calls} erro={bad_calls} | resposta certa={acertou} | {final[:200]!r}")
