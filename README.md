# Triagem cardiológica com NLP em português

**Lê relatos de pacientes em linguagem natural e apoia a triagem de duas formas: extração de sintomas por regras (com tratamento de negação) e um classificador de risco TF-IDF + scikit-learn, com análise de vieses.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) ![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

## ✨ Destaques

- **Ontologia sintoma → doença** com regex de borda de palavra e negação ("não sinto dor no peito" não conta).
- **Classificador de risco** em `Pipeline` sem vazamento de dados, com validação cruzada de 5 folds (regressão logística, ~79%).
- **Auditoria de vieses:** falsos negativos perigosos, viés de palavra-chave e palavras fora do vocabulário, documentados com exemplos.

---

## 📜 Descrição

Módulo do CardioIA que lê relatos de pacientes escritos em linguagem natural e ajuda na triagem. São duas abordagens complementares:

1. **Parte 1, regras (NLP clássico):** um mapa de conhecimento liga expressões que o paciente usa ("aperto no tórax", "acordo sem ar") a possíveis doenças cardiovasculares. Um script em Python lê os relatos, encontra essas expressões e sugere o diagnóstico mais provável.
2. **Parte 2, Machine Learning:** uma base de 80 frases rotuladas como "alto risco" ou "baixo risco" é vetorizada com TF-IDF e usada para treinar classificadores do Scikit-learn, simulando um sistema de priorização em pronto atendimento.

Além do funcionamento, o projeto analisa **onde os modelos erram** e quais **vieses** aparecem, com uma reflexão de governança de dados.

> ⚠️ Projeto acadêmico com dados simulados. Não deve ser usado para diagnóstico ou triagem real.

---

## 📁 Estrutura

```
cardioia-symptom-nlp/
├── parte1/
│   ├── sintomas.txt               # 10 relatos simulados de pacientes
│   ├── mapa_conhecimento.csv      # sintoma_1 | sintoma_2 | doenca_associada (34 linhas, 7 doenças)
│   ├── parte1_extracao.ipynb      # leitura, extração de sintomas e sugestão de diagnóstico
│   └── resultados_parte1.csv      # saída gerada pelo notebook
├── parte2/
│   ├── frases_risco.csv           # 80 frases rotuladas (40 alto / 40 baixo risco)
│   └── parte2_classificador.ipynb # TF-IDF + Regressão Logística e Árvore de Decisão + avaliação
└── README.md
```

---

## 🩺 Parte 1: Extração de sintomas e sugestão de diagnóstico

**Como funciona:**

1. Texto normalizado (minúsculas e sem acento) para "tórax" e "torax" serem a mesma coisa.
2. O CSV vira uma ontologia `doença → conjunto de expressões`.
3. Cada expressão encontrada na frase é um voto para a doença. Uso regex com borda de palavra e um tratamento simples de **negação** ("não sinto dor no peito" não conta).
4. A doença com mais votos é sugerida, junto com uma confiança (votos da vencedora ÷ total) e as alternativas.

**Resultado:** os 10 relatos receberam um diagnóstico coerente com os sintomas descritos. Exemplos:

| Relato (resumo) | Sintomas encontrados | Sugestão |
|---|---|---|
| dor no peito que piora com esforço e passa no descanso | dor no peito, esforço físico, passa quando descanso | Angina (67%) |
| aperto no tórax indo pro braço esquerdo, suor frio, enjoo | 4 sintomas | Infarto (100%) |
| febre, dor que piora ao respirar e alivia inclinando | 4 sintomas | Pericardite (75%) |

**Limitação observada:** regras só reconhecem o que está escrito no mapa. "Meu peito tá doendo" não é identificado porque o mapa tem "dor no peito".

---

## 🤖 Parte 2: Classificador de risco

- **Base:** 80 frases simuladas e balanceadas (`frase,situacao`)
- **Pré-processamento:** minúsculas, sem acento, stopwords em português **mantendo "não", "sem" e "nunca"**
- **Vetorização:** TF-IDF com unigramas e bigramas, dentro de um `Pipeline` (evita vazamento de dados)
- **Modelos:** Regressão Logística e Árvore de Decisão
- **Divisão:** 75% treino / 25% teste estratificado + validação cruzada de 5 folds

| Modelo | Acurácia (teste) | Acurácia média (CV 5 folds) | Recall alto risco (teste) |
|---|---|---|---|
| Regressão Logística | 80% | ~79% | 70% |
| Árvore de Decisão | 80% | ~69% | 60% |

**Modelo escolhido:** Regressão Logística (generaliza melhor e é explicável pelos pesos das palavras).

### Vieses e distorções encontrados

- **Viés de palavra-chave:** "dor no peito de tanto rir no churrasco" → alto risco com mais de 90% de confiança.
- **Negação ignorada:** "não sinto dor no peito nem falta de ar" → alto risco.
- **Palavra fora do vocabulário:** "infarto" sozinho → baixo risco, porque não existe na base de treino.
- **Erro mais comum é o perigoso:** os modelos deixam passar mais casos graves (falso negativo) do que geram alarmes falsos.

### Governança

Base pequena, escrita e rotulada por uma pessoa sem formação médica, sem diversidade de jeitos de falar. Em saúde isso pode significar que pacientes com relatos atípicos (como mulheres com infarto sem dor no peito clássica) sejam subestimados. Um sistema assim só faz sentido como apoio ao profissional, com rótulos validados clinicamente e auditoria das decisões.

---

## 🔧 Como executar

```bash
git clone https://github.com/pedromoreira427/cardioia-symptom-nlp.git
cd cardioia-symptom-nlp
pip install pandas scikit-learn matplotlib jupyter
jupyter notebook
```

Abra os notebooks dentro de `parte1/` e `parte2/` e execute todas as células (eles leem os arquivos da própria pasta). Ou abra direto no Google Colab, sem instalar nada (*Ambiente de execução > Executar tudo*):

- [Parte 1 no Colab](https://colab.research.google.com/github/pedromoreira427/cardioia-symptom-nlp/blob/main/parte1/parte1_extracao.ipynb)
- [Parte 2 no Colab](https://colab.research.google.com/github/pedromoreira427/cardioia-symptom-nlp/blob/main/parte2/parte2_classificador.ipynb)

---

## 🚀 Ir Além

- **Ir Além 1, portal React:** [cardioia-portal-react](https://github.com/pedromoreira427/cardioia-portal-react)
- **Ir Além 2, ECG com MLP:** [ecg-classifier-mlp](https://github.com/pedromoreira427/ecg-classifier-mlp)

---

## 🎓 Contexto acadêmico

Projeto do curso de Inteligência Artificial da FIAP (CardioIA, Fase 2).

Tutora: Sabrina Otoni · Coordenador: André Godoi

Vídeo de demonstração: https://youtu.be/W8OxuDwAXto

## 👤 Autor

**Pedro Gustavo França Moreira** · [LinkedIn](https://www.linkedin.com/in/pedrogu-moreira) · [GitHub](https://github.com/pedromoreira427)

## 📄 Licença

Código sob licença [MIT](LICENSE).
