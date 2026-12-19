# TriagemPT

Classificador de reclamações em português. A primeira etapa define as categorias aceitas. A previsão por texto virá depois do treino.

## Reproduzir no PowerShell

Na pasta do projeto, com Python e uv disponíveis (instalação inicial do uv com `python -m pip install --user uv==0.14.0`), execute

```powershell
python -m uv sync --locked
python -m uv run --locked ruff check .
python -m uv run --locked ruff format --check .
python -m uv run --locked pytest -v
```

O primeiro comando prepara o Python indicado em .python-version e instala o pacote e as ferramentas em .venv conforme uv.lock. Os dois seguintes verificam o código e a formatação. O último mostra cada teste.

## Experimentar os rótulos

```powershell
python -m uv run --locked python -c "from triage.labels import ComplaintLabel; print(list(map(str, ComplaintLabel)))"
```

Os valores em ordem são billing (cobrança), delivery (entrega), defect (defeito), access (acesso) e cancellation (cancelamento). Cada exemplo de treino terá exatamente um rótulo. Veja em tests/test_labels.py como o pytest verifica o vocabulário e rejeita entradas como billing,delivery.
