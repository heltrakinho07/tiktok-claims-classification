# Resumo executivo — Estado de verificação no TikTok

**Objectivo.** Explorar características dos vídeos associadas à verificação de contas, como etapa intermédia de um futuro classificador de alegações e opiniões.

**Método.** O CSV sintético fornecido pelo estudante possui 19.382 linhas; permanecem 19.084 registos completos e únicos. O teste estratificado de 20% mantém a prevalência original (3.817 vídeos). A reamostragem, selecção, codificação e padronização são ajustadas apenas no treino.

| Métrica | Resultado |
|---|---:|
| Accuracy | 53,13% |
| Referência de classe maioritária | 93,71% |
| Balanced accuracy | 66,05% |
| ROC-AUC | 0,665 |
| Precisão da classe verificada | 10,02% |
| Recall da classe verificada | 80,83% |
| F1 da classe verificada | 0,178 |

**Conclusão.** O modelo detecciona 194 de 240 vídeos de contas verificadas, mas tem 1.743 falsos positivos. Opiniões têm odds ajustadas cerca de 5,17 vezes superiores às alegações, sem estabelecer causalidade. A verificação não indica veracidade do conteúdo.

**Recomendação.** Não utilizar o modelo para decisões de moderação ou verificação. Validar por autor, calibrar probabilidades, ajustar o limiar em dados de validação e verificar a disponibilidade dos atributos. Criar um classificador independente de alegações e opiniões. Portfólio independente com assistência de IA.
