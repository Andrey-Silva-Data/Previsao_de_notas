# Análise Exploratória e Modelagem Preditiva:
Impacto das Horas de Estudo no Desempenho Acadêmico

---

# 📊 Machine Learn para Previsão de Notas
---

# Exploratory Data Analysis and Predictive Modeling: Impact of Study Hours on Academic Performance

## 1. Project Overview
This project investigates the statistical relationship between time dedicated to studying (`horas_estudo`) and academic performance (`nota_avaliacao`) across an audited dataset of **100 students**. The objective is to quantify the marginal return of each study hour, diagnose statistical assumptions (residual normality, linearity, and the impact of outliers), and compare different regression approaches under rigorous out-of-sample validation (*train/test split*).

---

## 2. Data Engineering and Cleaning Pipeline
1. **Ingestion and Typing:** Direct CSV file loading with native handling of field delimiters (`;`) and decimal separators (`,`).
2. **Deduplication and Auditing:** Removal of duplicate records, consolidating **100 unique observations** with no missing values (*nulls*).
3. **Data Leakage Prevention:** Stratified split into **70% training** and **30% testing** (`random_state=42`), ensuring all generalization metrics were evaluated exclusively on unseen data.
4. **Post-Processing (*Clipping*):** Application of lower and upper bounds (`[0, 100]`) to predictions to respect the valid domain of the grading scale.

---

## 3. Exploratory Data Analysis and Descriptive Statistics

The distribution of variables in the cleaned sample shows symmetric behavior around the mean, with wide dispersion in exam scores:

| Statistic | Study Hours (`horas_estudo`) | Exam Score (`nota_avaliacao`) |
| :--- | :---: | :---: |
| **Count ($N$)** | 100 | 100 |
| **Mean** | 20.77 h | 64.22 pts |
| **Standard Deviation** | 10.73 h | 22.00 pts |
| **Minimum** | 0.38 h | 10.30 pts |
| **1st Quartile (25%)** | 13.29 h | 47.51 pts |
| **Median (50%)** | 19.82 h | 62.38 pts |
| **3rd Quartile (75%)** | 29.77 h | 84.54 pts |
| **Maximum** | 39.16 h | 100.00 pts |

### Key EDA Insights
* **Linear Correlation ($r = 0.6598$):** There is a moderate-to-strong positive correlation between study hours and final exam score.
* **Boundary Behavior and Outliers:** Visual inspection of the scatter plot reveals high vertical variance in the intermediate range (15h to 30h) and the presence of notable outliers (e.g., students with >30h of study scoring ~30 points, and students with <8h achieving >90 points).

---

## 4. Statistical Inference (OLS Model)
Using the `statsmodels` library with the explicit inclusion of an intercept (`const`), the following structural equation was obtained for the full dataset:

$$\text{Predicted Score} = 36.14 + (1.35 \times \text{Study Hours})$$

* **Statistical Significance:** Both the intercept ($t = 9.94; p < 0.001$) and the slope coefficient ($t = 8.69; p < 0.001$) are statistically significant.
* **Practical Interpretation:** Starting from a baseline of **36.14 points**, each **1 additional hour of study** increases the expected score by **1.35 points**.
* **Residual Diagnostics:** The **Jarque-Bera test ($p = 0.331$)** fails to reject the null hypothesis of residual normality, confirming the suitability of the linear model for mean inference.

---

## 5. Model Benchmark (Test Set Evaluation)
To evaluate generalization capability and handle the outliers identified during exploratory analysis, three algorithms were trained and compared on the test set (30%):

| Model | $R^2$ (Test) | MAE (Mean Absolute Error) | RMSE (Root Mean Squared Error) |
| :--- | :---: | :---: | :---: |
| **Robust Regression (Huber)** | **0.4729** | **12.80 pts** | **16.33 pts** |
| **Polynomial Regression (Degree 3)** | 0.4688 | 12.83 pts | 16.39 pts |
| **Simple Linear Regression (OLS)** | 0.4680 | 13.45 pts | 16.41 pts |

### Comparative Analysis
* **Technical Winner (`HuberRegressor`):** Achieved the best performance across all out-of-sample metrics, reducing MAE by **0.65 points** compared to traditional linear regression by penalizing extreme deviations (*outliers*) less heavily.
* **Non-Linear Curvature (`Polynomial Degree 3`):** More accurately captured diminishing marginal gains near the 100-point ceiling and the sharp drop below 2 hours of study, tying technically with the Huber model.

---

## 6. Practical Simulations (Fitted Linear Model)
* **Projection for 25.00 study hours:** Predicted score of **69.95 points**.
* **Validation on a Real Case (18.06 hours):** For a student in the dataset with an actual score of **62.32 points**, the model estimated **60.56 points** (a residual deviation of only **-1.76 points**).

---

## 7. Limitations and Next Steps
1. **Unexplained Variance (56.5%):** Although `horas_estudo` is highly significant, it explains **43.5%** of the total score variability in the full sample. The remaining **56.5%** stems from latent factors not captured in the dataset (study quality, prior knowledge, class attendance, and rest).
2. **Project Evolution:** For production applications (such as early warning systems for dropout or underperformance), it is recommended to enrich the dataset with behavioral variables and apply tree-based models (*Random Forest* or *Gradient Boosting*).

---

## 8. Technologies Used
* **Language:** Python 3.14
* **Data Manipulation & Statistics:** `pandas`, `numpy`, `statsmodels`
* **Machine Learning:** `scikit-learn`
* **Data Visualization:** `matplotlib`, `seaborn`, `plotly`

---
## 📎 Import Links
- 🔗 **Portfólio:** https://andrey-silva-data.github.io/portfolio-oficial-andrey/
- 🔗 **LinkedIn:** https://www.linkedin.com/in/techprofessional-AndreySilva/ 
- 🔗 **GitHub:** https://github.com/Andrey-Silva-Data
---

## 📜 Licence
© 2026 Andrey Silva - Todos os direitos reservados.

## Portuguese Version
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
