# Análise Exploratória e Modelagem Preditiva:
Impacto das Horas de Estudo no Desempenho Acadêmico

---

# 📊 Machine Learn para Previsão de Notas
---
## Visão Geral do Projeto

Este projeto investiga a relação estatística entre o tempo dedicado aos estudos (`horas_estudo`) e o desempenho obtido (`nota_avaliacao`) em uma base auditada de **100 estudantes**. O objetivo é quantificar o retorno marginal de cada hora estudada, diagnosticar premissas estatísticas (normalidade de resíduos, linearidade e impacto de *outliers*) e comparar diferentes abordagens de regressão sob rigorosa validação fora da amostra (*train/test split*).

## 2. Pipeline de Engenharia e Saneamento de Dados
1. **Ingestão e Tipagem:** Leitura direta do arquivo CSV com tratamento nativo de separador de campo (`;`) e separador decimal (`,`).
2. **Deduplicação e Auditoria:** Remoção de registros duplicados, consolidando **100 observações únicas** sem valores ausentes (*nulls*).
3. **Prevenção de Vazamento de Dados (*Data Leakage*):** Divisão estratificada em **70% treino** e **30% teste** (`random_state=42`), garantindo que todas as métricas de generalização fossem avaliadas exclusivamente em dados inéditos.
4. **Pós-processamento (*Clipping*):** Aplicação de limite inferior e superior (`[0, 100]`) nas predições para respeitar o domínio válido da escala de notas.

---

## 3. Análise Exploratória e Estatística Descritiva

A distribuição das variáveis na amostra limpa apresenta comportamento simétrico em torno da média, com ampla dispersão nas notas:

| Estatística | Horas de Estudo (`horas_estudo`) | Nota da Avaliação (`nota_avaliacao`) |
| :--- | :---: | :---: |
| **Contagem ($N$)** | 100 | 100 |
| **Média** | 20,77 h | 64,22 pts |
| **Desvio Padrão** | 10,73 h | 22,00 pts |
| **Mínimo** | 0,38 h | 10,30 pts |
| **1º Quartil (25%)** | 13,29 h | 47,51 pts |
| **Mediana (50%)** | 19,82 h | 62,38 pts |
| **3º Quartil (75%)** | 29,77 h | 84,54 pts |
| **Máximo** | 39,16 h | 100,00 pts |

### Principais Insights da EDA
* **Correlação Linear ($r = 0,6598$):** Existe uma correlação positiva moderada a forte entre horas de estudo e nota final.
* **Comportamento nas Extremidades e *Outliers*:** A análise visual do diagrama de dispersão revela alta variância vertical na faixa intermediária (15h a 30h) e presença de *outliers* relevantes (ex.: estudantes com >30h de estudo e nota ~30 pontos, e estudantes com <8h atingindo >90 pontos).

---

## 4. Inferência Estatística (Modelo OLS)
Utilizando a biblioteca `statsmodels` com inclusão explícita de intercepto (`const`), obteve-se a seguinte equação estrutural para a base completa:

$$\text{Nota Prevista} = 36,14 + (1,35 \times \text{Horas de Estudo})$$

* **Significância Estatística:** Tanto o intercepto ($t = 9,94; p < 0,001$) quanto o coeficiente angular ($t = 8,69; p < 0,001$) são estatisticamente significativos.
* **Interpretação Prática:** Partindo de uma linha de base de **36,14 pontos**, cada **1 hora adicional de estudo** incrementa a nota esperada em **1,35 ponto**.
* **Diagnóstico de Resíduos:** O teste de **Jarque-Bera ($p = 0,331$)** não rejeita a hipótese nula de normalidade dos resíduos, atestando a adequação do modelo linear para inferência média.

---

## 5. Benchmark de Modelos (Avaliação no Conjunto de Teste)
Para avaliar a capacidade de generalização e lidar com os *outliers* identificados na análise exploratória, três algoritmos foram treinados e comparados no conjunto de teste (30%):

| Modelo | $R^2$ (Teste) | MAE (Erro Médio Absoluto) | RMSE (Raiz do Erro Quadrático) |
| :--- | :---: | :---: | :---: |
| **Regressão Robusta (Huber)** | **0,4729** | **12,80 pts** | **16,33 pts** |
| **Regressão Polinomial (Grau 3)** | 0,4688 | 12,83 pts | 16,39 pts |
| **Regressão Linear Simples (OLS)** | 0,4680 | 13,45 pts | 16,41 pts |

### Análise Comparativa
* **Vencedor Técnico (`HuberRegressor`):** Obteve o melhor desempenho em todas as métricas fora da amostra, reduzindo o MAE em **0,65 ponto** em relação à regressão linear tradicional ao penalizar menos os desvios extremos (*outliers*).
* **Curvatura Não-Linear (`Polinomial Grau 3`):** Capturou com maior fidelidade a desaceleração de ganho próxima ao teto de 100 pontos e a queda acentuada abaixo de 2 horas de estudo, empatando tecnicamente com o modelo Huber.

---

## 6. Simulações Práticas (Modelo Linear Ajustado)
* **Projeção para 25,00 horas de estudo:** Nota prevista de **69,95 pontos**.
* **Validação em Caso Real (18,06 horas):** Para um estudante da base com nota real de **62,32 pontos**, o modelo estimou **60,56 pontos** (desvio residual de apenas **-1,76 ponto**).

---

## 7. Limitações e Próximos Passos
1. **Variância Não Explicada (56,5%):** Embora a variável `horas_estudo` seja altamente significativa, ela explica **43,5%** da variabilidade total das notas na amostra completa. Os **56,5%** restantes decorrem de fatores latentes não capturados na base (qualidade do estudo, conhecimento prévio, frequência e descanso).
2. **Evolução do Projeto:** Para aplicações em produção (como sistemas de alerta precoce de evasão ou baixo rendimento), recomenda-se enriquecer o dataset com variáveis comportamentais e aplicar modelos baseados em árvores (*Random Forest* ou *Gradient Boosting*).

---

## 8. Tecnologias Utilizadas
* **Linguagem:** Python 3.14
* **Manipulação e Estatística:** `pandas`, `numpy`, `statsmodels`
* **Machine Learning:** `scikit-learn`
* **Visualização de Dados:** `matplotlib`, `seaborn`, `plotly`


---
## 📎 Links Importantes
- 🔗 **Portfólio:** https://andrey-silva-data.github.io/portfolio-oficial-andrey/
- 🔗 **LinkedIn:** https://www.linkedin.com/in/techprofessional-AndreySilva/ 
- 🔗 **GitHub:** https://github.com/Andrey-Silva-Data
---

## 📜 Licença
© 2026 Andrey Silva - Todos os direitos reservados.
