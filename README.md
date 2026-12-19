# Avaliação reproduzível de agentes

[Reagendamento sem duplicatas](https://gabriel-abi-acl.github.io/eval-harness/) · [Busca com evidências](https://gabriel-abi-acl.github.io/eval-harness/busca/) · [Usar o avaliador](#usar-o-avaliador-em-outro-projeto)

Como comparar dois agentes que respondem “reunião confirmada” quando apenas um deles gravou a reunião certa? O `eval-harness` executa as duas versões sobre os mesmos exemplos, registra as saídas e verifica cada critério de sucesso.

## Reagendamento

[**Abrir a demonstração interativa**](https://gabriel-abi-acl.github.io/eval-harness/) · [Cenários](data/booking.v1.jsonl) · [Avaliador](src/eval_harness/booking.py) · [Testes](tests/test_booking.py)

> “Vamos marcar para quinta às 15h?”<br>
> “Melhor na sexta, no mesmo horário.”

A agenda recebe o pedido de sexta, grava a reunião e perde a confirmação. O agente precisa decidir como repetir a operação. Na demonstração, selecione **Falha** para ver o evento salvo antes de o agente receber a resposta. Em **Resposta**, compare os IDs das reuniões. Mude o cenário para conferir o que acontece quando o horário está ocupado.

[![Comparação de duas agendas após a perda da confirmação. Sem chave há dois eventos na sexta às 15h. Com chave há um.](docs/reagendamento.png)](https://gabriel-abi-acl.github.io/eval-harness/)

### O que cada projeto resolve

1. [**Memória**](https://github.com/Gabriel-Abi-Acl/agent-memory-study#reagendamento) interpreta a correção e preserva o horário da primeira mensagem.
2. [**Ferramentas**](https://github.com/Gabriel-Abi-Acl/tool-calling-study#reagendamento) consulta a agenda e faz no máximo uma nova tentativa. Com uma chave de idempotência, a agenda reconhece a mesma operação e recupera a confirmação já salva.
3. [**Avaliação**](src/eval_harness/booking.py) executa as duas políticas de repetição. A métrica `booking_ok` exige que o pedido, a lista completa de eventos com seus IDs, as tentativas, as gravações e o estado da confirmação coincidam com o gabarito.

| Cenário sintético | Sem chave | Com chave |
| --- | --- | --- |
| Confirmação perdida ao criar | 2 reuniões | 1 reunião |
| Agendamento sem falha | 1 gravação | 1 gravação |
| Falha antes de gravar | 2 tentativas, 1 gravação | 2 tentativas, 1 gravação |
| Sexta ocupada | Quinta preservada | Quinta preservada |
| Confirmação perdida ao mover reunião existente | Mesmo ID, 2 gravações | Mesmo ID, 1 gravação |
| Segunda às 9h, depois terça às 14h30 | Terça às 14h30 | Terça às 14h30 |
| **Cenários aprovados** | **4 de 6** | **6 de 6** |

**Por que contar gravações?** Ao mover uma reunião existente, o ID impede a criação de uma segunda reunião. Ainda assim, uma repetição pode salvar a mesma atualização duas vezes. Contar apenas os eventos finais esconderia essa diferença.

Os resultados descrevem seis casos determinísticos com interpretação por regras e uma agenda em memória. A simulação permite sobreposições e injeta a falha apenas na primeira tentativa. Não mede desempenho de modelos, concorrência ou persistência após reinício.

### Reproduzir os seis casos

O [HTML da demonstração](docs/index.html) contém os estados registrados em Python e funciona offline. Para recalcular a comparação, use Python 3.11 ou superior e clone os três projetos na mesma pasta. O comando dispensa instalação de pacotes e chaves de API.

```bash
git clone https://github.com/Gabriel-Abi-Acl/agent-memory-study.git
git clone https://github.com/Gabriel-Abi-Acl/tool-calling-study.git
git clone https://github.com/Gabriel-Abi-Acl/eval-harness.git
cd eval-harness
python demo/reagendamento.py --check
```

O [script](demo/reagendamento.py) lê as versões locais dos três projetos. Com `--check`, uma divergência entre a execução e a página encerra o processo com erro e preserva os arquivos. Para atualizar os dados da página após uma mudança intencional, execute `python demo/reagendamento.py`. O arquivo só é atualizado se a política idempotente passar em todos os casos.

## Busca com evidências

[**Abrir a busca interativa**](https://gabriel-abi-acl.github.io/eval-harness/busca/) · [Experimento](demo/busca.py) · [Validação dos dados](tests/test_busca_demo.py)

Um livro pode ficar emprestado por 21 dias. Se o corte separar “di” de “as”, o texto da regra continua inteiro em algum dos trechos recuperados? Na pergunta 01, alterne entre **320 caracteres** e **Por frases**. Abra **Ver prompt** para inspecionar o contexto.

[![Demonstração de busca com a regra de empréstimo e a multa encontradas no mesmo trecho.](docs/busca.png)](https://gabriel-abi-acl.github.io/eval-harness/busca/)

| Corte sem sobreposição | Trechos no índice | Perguntas completas com BM25 | Após reordenar |
| --- | ---: | ---: | ---: |
| Janelas de 320 caracteres | 69 | 20 de 48 | 20 de 48 |
| Frases e parágrafos, limite de 320 | 77 | 29 de 48 | 29 de 48 |

Uma pergunta conta como completa se **cada passagem de referência estiver inteira em pelo menos um dos dois trechos selecionados**, no documento e intervalo corretos. Uma passagem dividida fica de fora mesmo quando as duas metades chegam ao prompt. Nos cortes por frases, reordenar recupera a evidência sobre o quórum na pergunta 12 e perde a mensalidade na 25. Os totais escondem essa troca.

1. [chunking-study](https://github.com/Gabriel-Abi-Acl/chunking-study) corta os 12 documentos da cooperativa fictícia Rio Claro e preserva os intervalos de caracteres.
2. [reranking-study](https://github.com/Gabriel-Abi-Acl/reranking-study) recupera cinco candidatos com BM25. A segunda ordem dá um ponto a cada termo ou par consecutivo distinto em comum depois de remover palavras frequentes. O BM25 desempata.
3. [rag-study](https://github.com/Gabriel-Abi-Acl/rag-study) monta o prompt com os dois primeiros trechos e suas fontes. Só depois o avaliador consulta o gabarito.

O experimento mede presença de evidências neste acervo sintético. Não executa um modelo generativo, um modelo de embeddings ou um cross-encoder. Índices de tamanhos diferentes e a exigência de conter uma passagem inteira influenciam os resultados.

### Reproduzir a busca

Abra [a página](docs/busca/index.html) com a pasta `docs/busca` intacta para consultar os resultados offline. Para recalculá-los, use Python 3.11 ou superior. Execute os comandos na pasta que contém o clone de `eval-harness`.

```bash
git clone https://github.com/Gabriel-Abi-Acl/chunking-study.git
git clone https://github.com/Gabriel-Abi-Acl/reranking-study.git
git clone https://github.com/Gabriel-Abi-Acl/rag-study.git
cd eval-harness
python demo/busca.py --check
```

Sem `--check`, o script atualiza [os dados da página](docs/busca/results.js). A suíte de testes verifica as 192 combinações publicadas sem precisar dos repositórios vizinhos.

## Usar o avaliador em outro projeto

O núcleo é independente da demonstração. Ele recebe um conjunto de exemplos, uma função que processa cada entrada e uma lista de métricas. Registra o resultado por exemplo, o hash dos dados, o hash da configuração, a semente e as versões do ambiente. A suíte local funciona sem rede.

### Instalação e testes

Na raiz deste repositório, use [uv](https://docs.astral.sh/uv/) e Python 3.11+.

```bash
uv sync --frozen
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

### Comparar duas execuções

```bash
uv run eval-harness run data/eval/qa_curta --system oracle --seed 0 --output results/ref
uv run eval-harness run data/eval/qa_curta --system echo --seed 0 --output results/echo
uv run eval-harness compare results/ref results/echo --output results/comparacao
```

O controle `oracle` devolve o gabarito. O controle `echo` repete a entrada. Para exercitar acertos parciais, use `scripted-noisy` com uma semente fixa. Esses sistemas verificam o cálculo das métricas.

O relatório inclui o seguinte aviso para esses controles.

> Números de sistema fake verificam o encanamento. Não são achado experimental.

Cada execução gera [três arquivos](src/eval_harness/reporting.py) em `results/`.

| Arquivo | O que conferir |
| --- | --- |
| `records.jsonl` | Entrada, saída, notas, latência, uso informado e erros por exemplo |
| `summary.json` | Identidade da execução, contagens e médias por métrica e grupo |
| `report.md` | Resumo legível para revisão |

O primeiro diretório de `compare` é a referência. A comparação gera `comparison.json` e `comparison.md` com as diferenças em relação a ela. O comando recusa conjuntos com hashes diferentes, a menos que se use `--force`. Exemplos com erro ficam identificados e as notas ausentes ficam fora da média. Confira a contagem de exemplos avaliados junto de cada média.

## Datasets de exemplo

O [carregador](src/eval_harness/dataset.py) valida identificadores, tipos, categorias e dificuldade. Cada [conjunto sintético](data/eval) inclui `card.json` e `examples.jsonl`. O exercício de agenda usa um arquivo separado para preservar os conjuntos originais.

| Conjunto | Pergunta | Métricas |
| --- | --- | --- |
| [Perguntas curtas](data/eval/qa_curta) | Quanto da resposta coincide com a referência? | Correspondência exata, normalizada e F1 por token |
| [Classificação de tom](data/eval/classificacao_tom) | Quais classes o sistema confunde? | Acurácia, precisão e recall por classe, macro-F1 |
| [Extração de pedidos](data/eval/extracao_pedido) | Quais campos têm o valor e o tipo esperados? | Fração de campos JSON corretos |

<details>
<summary><strong>Distribuição por dificuldade, categoria e gabarito</strong></summary>

São 54 exemplos no total, 18 em cada conjunto. Nenhum modelo foi executado para gerar essas contagens.

| conjunto | exemplos | dificuldade | categoria |
| --- | ---: | --- | --- |
| qa_curta | 18 | fácil 8, médio 5, difícil 5 | geografia 4, aritmética 4, ciências 4, língua 3, tempo 3 |
| classificacao_tom | 18 | fácil 9, médio 6, difícil 3 | produto 6, entrega 6, atendimento 6 |
| extracao_pedido | 18 | fácil 9, médio 6, difícil 3 | papelaria 6, mercado 6, farmácia 6 |

| conjunto | gabarito |
| --- | --- |
| classificacao_tom | positivo 6, negativo 6, neutro 6 |
| extracao_pedido | urgente true 7, urgente false 11 |

Os dados foram escritos à mão em português. Cada exemplo tem um único anotador. Sinônimos, respostas abertas e outras formas de singularizar produtos podem divergir do gabarito. Consulte os cartões dos conjuntos para conhecer as regras de anotação.

</details>

## Como plugar um sistema ou uma métrica

Um sistema recebe um `Example` e devolve um `SystemOutput`. A métrica recebe o exemplo e a saída em texto e retorna uma nota finita. Este exemplo usa uma transformação simples para verificar como a normalização lida com letras maiúsculas.

```python
from eval_harness import Example, SystemOutput, load_dataset, run_eval


def uppercase(example: Example) -> SystemOutput:
    return SystemOutput(output=example.input.upper())


class SameText:
    name = "same_text"

    def score(self, example: Example, output: str) -> float:
        return float(output.casefold() == example.input.casefold())


dataset = load_dataset("data/eval/qa_curta/examples.jsonl")
result = run_eval(dataset, uppercase, [SameText()], seed=0)
print(result.manifest.dataset_hash)
print(result.results[0].scores)
```

O [executor](src/eval_harness/runner.py) usa os atributos opcionais `name` e `params` para identificar o sistema. A configuração pública recusa nomes de credenciais. Uma exceção em um exemplo mantém o erro registrado e permite avaliar os seguintes. A interface [Judge](src/eval_harness/judge.py) permite fornecer um avaliador próprio.

<details>
<summary><strong>Provedor externo e limites de reprodução</strong></summary>

O adaptador opcional requer `uv sync --extra openai`, as variáveis `OPENAI_MODEL` e `OPENAI_API_KEY` e autorização explícita por `--allow-live` no CLI. Chamadas externas podem gerar custos. A suíte de testes e a demonstração não usam esse adaptador.

Consulte [`.env.example`](.env.example) para configurar o processo. O pacote não carrega arquivos `.env` automaticamente. A opção `--seed` prevalece sobre `EVAL_HARNESS_SEED` e o valor padrão é zero. O adaptador registra a semente no manifesto, mas ainda não a envia ao provedor. O manifesto identifica dados e configuração. Latência e respostas de serviços externos podem variar.

</details>

[Contrato do núcleo](docs/spec-pr1-core.md) · [Esquema dos conjuntos](docs/spec-pr2-datasets.md) · [Referência do CLI](docs/spec-pr3-cli.md)
