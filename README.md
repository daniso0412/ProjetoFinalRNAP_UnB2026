# Efeito do Minha Casa Minha Vida sobre o emprego formal municipal com modelos de fundação causais

Projeto Final (Projeto Individual 2) da disciplina **Redes Neurais e Aprendizado Profundo**, Departamento de Ciência da Computação, Universidade de Brasília (UnB), 2026/2.

**Autora:** Daniela Soares de Oliveira

## Pergunta de pesquisa

Municípios que receberam empreendimentos do MCMV Faixa 1 (FAR) entre 2009 e 2012 tiveram crescimento do emprego formal diferente dos que não receberam? E um modelo de fundação causal pré-treinado (CausalFM) estima esse efeito melhor do que modelos tabulares (TabPFN, xRFM) e a regressão linear?

## Desenho do estudo

| Elemento | Definição |
|---|---|
| Unidade | Município (com 50 mil habitantes ou mais; n = 585, 146 controles) |
| Tratamento | Ao menos um empreendimento MCMV-FAR contratado entre 2009 e 2012 |
| Resultado | Variação do log do emprego formal entre 2008 e 2014: (a) emprego total e (b) construção civil (CNAE seção F) |
| Controles (2008 ou antes) | População, PIB per capita, emprego formal em 2008, participação da construção no emprego, região/UF e tendência do emprego entre 2004 e 2008 |
| Placebo | Variação do emprego entre 2004 e 2008, antes do programa (efeito esperado: zero) |

A amostra foi restrita a municípios com 50 mil habitantes ou mais porque, abaixo desse porte, só 3,3% dos municípios foram tratados, o que deixa tratados e controles sem sobreposição.

## Fontes de dados

- **MCMV:** base de empreendimentos do Ministério das Cidades (MCMV-FAR), com o código IBGE do município
- **RAIS:** vínculos formais agregados por município, ano e setor, consultados na [Base dos Dados](https://basedosdados.org/) via Google BigQuery
- **IBGE:** população e PIB municipal

## Estrutura do repositório

```
ProjetoFinalRNAP_UnB2026/
├── notebooks/
│   ├── 00_teste_causalfm.ipynb            # Passo 0: teste do CausalFM com dados sintéticos
│   ├── 01_base_municipal.ipynb            # Passos 1-3: base MCMV + RAIS + IBGE, análise exploratória e sobreposição
│   ├── 02_baselines.ipynb                 # Passo 5: diferença de médias, MQO, TabPFN e xRFM (T-learner)
│   ├── 03_causalfm.ipynb                  # Passos 4 e 7: ATE/CATE com o CausalFM, placebo e estudo de caso
│   └── 04_validacao_semissintetica.ipynb  # Passo 6: efeito conhecido injetado nos dados reais
├── dados/
│   ├── base_final.csv                     # uma linha por município
│   └── far_empreendimentos_2009_2012.csv  # empreendimentos MCMV-FAR do período
├── resultados/
│   ├── cate_baselines.csv
│   ├── tabela_estudo_caso.csv
│   └── fig_overlap.png                    # histograma do escore de propensão
├── artigo/
│   └── artigo_projeto_final.tex           # artigo no formato IEEE
└── README.md
```

## Métodos comparados

| Método | Tipo |
|---|---|
| Diferença de médias | Referência ingênua |
| Regressão linear (MQO) | Referência econométrica |
| TabPFN (T-learner) | Modelo de fundação tabular |
| xRFM (T-learner) | Modelo tabular baseado em kernel |
| CausalFM | Modelo de fundação causal pré-treinado ([CausalFM-toolkit](https://github.com/yccm/CausalFM-toolkit)) |

Os intervalos de confiança de 95% foram obtidos por bootstrap combinado com validação cruzada.

## Principais resultados

**Nenhum método encontra efeito do MCMV sobre o emprego formal.** Todos os intervalos de confiança contêm o zero, tanto para o emprego total quanto para o da construção civil.

| Desfecho | Método | ATE | IC 95% |
|---|---|---:|---|
| Emprego total | Diferença de médias | −0,0185 | [−0,0514; 0,0145] |
| Emprego total | MQO | −0,0083 | [−0,0388; 0,0222] |
| Emprego total | TabPFN | −0,0071 | [−0,0260; 0,0152] |
| Emprego total | xRFM | 0,0042 | [−0,0317; 0,0197] |
| Emprego total | CausalFM | 0,0015 | [−0,0083; 0,0141] |
| Emprego construção | MQO | 0,0156 | [−0,1235; 0,1547] |
| Emprego construção | CausalFM | 0,0238 | [−0,0471; 0,0981] |

- **Placebo (2004–2008):** o CausalFM passa (ATE ≈ −0,005); o TabPFN não passa (o intervalo exclui o zero).
- **Validação semissintética:** com um efeito conhecido de 5 pontos injetado nos dados reais, MQO e TabPFN recuperam o efeito inteiro (5,00), mas o CausalFM recupera só cerca de 44% (2,20 com efeito constante e 2,30 com efeito heterogêneo). Os intervalos estreitos do CausalFM vêm, portanto, de um encolhimento das estimativas em direção a zero, e não de mais precisão.
- O resultado nulo não depende do CausalFM: MQO e TabPFN também não encontram efeito nos dados reais, embora recuperem o efeito completo na validação.

## Como reproduzir

1. Abra os notebooks no Google Colab, na ordem numérica.
2. O `01_base_municipal.ipynb` precisa de um projeto no Google Cloud com acesso ao BigQuery para consultar a RAIS na Base dos Dados. Para pular essa etapa, use o `dados/base_final.csv` já pronto.
3. Os notebooks 02 a 04 rodam em CPU. Cada um pede os arquivos de entrada por upload (`base_final.csv`, `far_empreendimentos_2009_2012.csv` e, no 03, o `cate_baselines.csv` gerado pelo 02).
4. Para o CausalFM, não instale o `requirements.txt` do repositório oficial, porque ele rebaixa o numpy e o torch do Colab. Basta:

```python
!git clone -q https://github.com/yccm/CausalFM-toolkit.git
!pip install -q einops
import sys; sys.path.insert(0, "/content/CausalFM-toolkit")
import causalfm
model = causalfm.StandardCATEModel.from_pretrained(
    "/content/CausalFM-toolkit/checkpoints/checkpoints_standard/best_model.pth")
```

O CausalFM só funcionou depois de padronizar X e Y antes da estimação.

## Limitações

- A inconfundibilidade não pode ser testada; o placebo da MQO deu −2,2%, com intervalo largo.
- Com apenas 146 controles, falta poder estatístico para o efeito sobre o emprego na construção civil.
- O bootstrap combinado com validação cruzada é uma aproximação dos intervalos de confiança.
