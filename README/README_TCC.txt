03/08/2026


Por enquanto foi pouco, mas foi um começo

Concluído:
- Python instalado
- VS Code instalado
- Bibliotecas instaladas
- Streamlit instalado
- Primeiro aplicativo criado
- Upload CSV implementado

Próxima etapa:
- Analisar estrutura dos CSVs do dataset
- Extrair features
- Treinar Random Forest

04/08/2026

- Exploração do Dataset
- Estrutura das pastas
- Escolha Motor-2
- Escolha 75%
- Escolha Canal 4

Extração de Features:
- RMS
- Pico
- Média
- Desvio
- Curtose
- Fator de Crista

08/08/2026
 
- Base de Dados
- base_features_geral.xlsx
- 530 amostras
- 26 classes

09/08/2026

- Random Forest
- Train/Test Split
- Stratify
- Class Weight
- 500 árvores

Resultados:
- Acurácia 54,72%
- Matriz de Confusão
- Importância das Variáveis

Próximos Passos:
- FFT
- Frequência Dominante
- Energia Espectral
- Integração com Streamlit

14/12/2026
A ideia era fazer um read.me contando a evolução ao longo dos meses, o problema é que depois de um tempo eu esqueci de atualizar ele,
então foi só dizer como os arquivos estão organizados:

1. Todos os arquivos em "arquivos antigos" são referentes ao código inicial, como ele começou, como eu fui testando os parâmetros, etc.
Ele é interessante caso você queira ter uma ideia de progressão.

2. A pasta "dados_processados" é referente aos dados brutos após terem passados pelo MAD e pelo FFT, assim gerando 3 arquivos referentes 
as 3 velocidades de rotação disponibilizadas.

3. A pasta "modelo" é referente aos 6 modelos treinados, 2 para cada velocidade, 1 de Random Forest e 1 de XGBoost

4. A pasta "scripts" tem 3 arquivos, o primeiro "Arquivos.py" conta a quantidade de arquivos e colunas que tem em cada pasta de velocidade,
como BRUISMA et al disse que houve falhas na captação dos dados, então rodei para garantir a quantidade de dados em cada velocidade. 
O "Graf_metricas.py" gera os gráficos comparativos das 3 velocidades entre Random Forest e XGBoost entre as métricas usadas.
O "Gráficos.py" é um arquivo antigo, depois eu tenho que mover ele para a pasta "arquivos antigos"
