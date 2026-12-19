# TriagemPT

Classificador de reclamações em português. O projeto prepara uma base sintética e compara uma referência por frequência com dois modelos de regressão logística usando TF-IDF de palavras ou caracteres. A API está prevista para a próxima etapa.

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

## Acompanhar o treino no MLflow

Use dois terminais PowerShell na raiz do repositório. Se o painel já estiver ativo, pule o primeiro comando. Para iniciar o servidor local, deixe o terminal 1 aberto.

```powershell
.\.venv\Scripts\mlflow.exe server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --workers 1
```

No terminal 2, com os dados já preparados e o ambiente sincronizado, execute

```powershell
.\.venv\Scripts\python.exe -m triage.data --check
.\.venv\Scripts\python.exe -m triage.train
```

1. Abra o [MLflow local](http://127.0.0.1:5000/) e escolha **Model training → Experiments → TriagemPT → Runs**. Na primeira vez, atualize a página após começar o treino.
2. Cada rodada gera três execuções com o mesmo `comparison_id`. Acompanhe o estado de cada uma e atualize a página se necessário. Em CPU, elas podem terminar em segundos. O treinamento roda no terminal, e o painel mostra os registros.
3. Marque as três execuções da mesma rodada e clique em **Compare**. Em **Metrics**, selecione `f1_macro` (validação) e `cv_f1_mean` (média das cinco divisões internas). A série `fold_f1_macro` mostra divisões diferentes, não épocas de treino. `fit_seconds` mede só o ajuste final.
4. Abra uma execução e procure **Artifacts → confusion_matrix.png**. Leia as linhas como assuntos reais e as colunas como previsões. Fora da diagonal estão os erros. As tags `reload` e `pyfunc_reload` com valor `verified` confirmam a recarga pelas duas interfaces.

O SQLite local guarda o histórico em `mlflow.db`. Modelos e matrizes ficam em `mlruns/TriagemPT/`. Preserve ambos no mesmo caminho para rever os resultados. Nenhum deles vai para o Git. Carregue apenas os modelos locais gerados pelo projeto.

O treino usa somente train e validation. Em cada divisão interna, o vocabulário é ajustado de novo e cada família fica em um único lado. Entre os dois candidatos, vence o maior F1 macro na validação, com preferência por palavras em caso de empate. O vencedor precisa superar a referência. Não há promoção automática para produção.
