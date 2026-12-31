# Classificação de alegações no TikTok

[English](README.md) | **Português**

Portfólio independente de aprendizagem com assistência de IA. A fase actual analisa o **estado de verificação das contas** por regressão logística; ainda não classifica alegações e opiniões.

## Resultados

| Métrica | Teste |
|---|---:|
| Registos completos | 19.084 |
| Registos de teste | 3.817 |
| Accuracy | 53,13% |
| Balanced accuracy | 66,05% |
| ROC-AUC | 0,665 |
| Precision — Verified | 10,02% |
| Recall — Verified | 80,83% |

O modelo identifica 194 de 240 casos verificados, mas gera 1.743 falsos positivos. A reamostragem é feita apenas no treino.

- [Notebook Jupyter](notebooks/01_verification_logistic_regression.ipynb)
- [Código Python](src/verification_model.py)
- [Resumo executivo PT](reports/executive_summary.pt.md) · [EN](reports/executive_summary.en.md)
- [Resultados agregados](results/summary.json)
- [Preparação dos dados](data/README.md)

## Execução

Colocar o CSV autorizado em `data/tiktok_dataset.csv`, instalar `requirements.txt` e executar `python src/verification_model.py`, ou abrir o notebook Jupyter.

## Limitações

O dataset é sintético e não é redistribuído. O modelo não mede credibilidade, não deve orientar decisões de moderação e ainda necessita de calibração e validação por autor. A próxima etapa é a classificação independente de alegações e opiniões.
