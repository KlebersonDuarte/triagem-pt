# Guia de anotação do TriagemPT

A versão 1 contém apenas situações fictícias escritas para este projeto em português brasileiro. Uso local, licença de redistribuição ainda indefinida. Não coletar mensagens de clientes.

## Qual é o pedido principal?

| Código | Incluir | Limite |
| --- | --- | --- |
| billing | Cobrança, fatura, pagamento ou estorno | Se a pessoa só quer encerrar o contrato, use cancellation |
| delivery | Prazo, rastreio ou problema no recebimento | Se recebeu o item correto com falha física, use defect |
| defect | Produto com dano ou mau funcionamento | Problemas para entrar na conta ficam em access |
| access | Login, senha, verificação ou permissão | Não inclui falhas físicas de um aparelho |
| cancellation | Pedido para encerrar compra, serviço ou renovação | Uma contestação de valor após encerramento fica em billing |

Se houver uma ação explícita, ela orienta a classificação. “Quero cancelar por causa do aumento” pede cancelamento. “Corrijam o valor da mensalidade” pede revisão da cobrança.

Ficam fora da versão 1 os pedidos sem contexto (“não funciona”), os que exigem duas ações independentes (“desbloqueiem minha conta e estornem a taxa”), os relatos de fraude e os textos com dados pessoais. Esses exemplos de exclusão não entram no treino nem na avaliação.

## Como manter o conjunto

Em `families.csv`, cada linha representa uma situação com duas formas de expressá-la. Preserve o identificador e mantenha paráfrases na mesma linha. Não inclua nomes reais, documentos, telefones, endereços ou credenciais. A revisão semântica é humana. O programa verifica estrutura e duplicatas normalizadas, sem tentar identificar todas as paráfrases ou dados pessoais.

Para cada classe, mantenha 20 famílias na versão 1. Uma alteração de conteúdo exige revisar a versão e a data em `src/triage/data.py`. Não selecione a semente com base nas métricas. O CSV é a fonte versionada. Depois da divisão, inspecione exemplos em train.parquet e reserve test.parquet para a avaliação final. A separação é metodológica, sem controle de acesso.

O equilíbrio artificial e o vocabulário limitado tornam esta base útil para aprender o fluxo. Uma boa pontuação aqui não mede o desempenho em atendimento real.
