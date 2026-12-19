# TriagemPT

Classificador de reclamações em português. As categorias e a base sintética estão prontas. A previsão por texto virá depois do treino.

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

## Preparar os dados

Na raiz do projeto, após sincronizar o ambiente, execute

```powershell
python -m uv run --locked python -m triage.data
python -m uv run --locked python -m triage.data --check
```

O primeiro comando recria os três Parquets e o manifesto em `data/processed`. O segundo confere a integridade dos arquivos sem alterá-los. Para experimentar em outra pasta, acrescente `--output data/processed/experimento` aos dois comandos. A opção `--source` aceita outra cópia do CSV no mesmo formato da versão 1.

O [guia de anotação](data/README.md) explica as cinco classes. O scikit-learn sorteia famílias inteiras com semente 42 e mantém a proporção das classes. Assim, duas frases sobre o mesmo caso ficam juntas.

| Arquivo | Famílias | Frases | Por classe | Uso |
| --- | ---: | ---: | ---: | --- |
| train.parquet | 70 | 140 | 28 | Ajustar vocabulário e modelo |
| validation.parquet | 15 | 30 | 6 | Comparar alternativas |
| test.parquet | 15 | 30 | 6 | Avaliar a versão final |

Para conferir um par de frases de treino por categoria, execute

```powershell
python -m uv run --locked python -c "import pandas as pd; d=pd.read_parquet('data/processed/train.parquet'); print(d.groupby('label').head(2)[['label','text']].to_string(index=False))"
```

Use somente `text` como entrada do classificador e `label` como alvo. Os identificadores servem para auditoria. O manifesto inclui o hash da fonte em UTF-8 com quebras de linha normalizadas, o checksum lógico das amostras, os hashes dos arquivos, as versões das bibliotecas e a data da versão. Os arquivos gerados ficam fora do Git.
