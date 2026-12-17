O site está hospedado em: https://tccbombasrfxgb-egukwxwjqpapxgihyckwwv.streamlit.app/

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

3. A pasta "modelo" é referente aos 6 modelos treinados, 2 para cada velocidade, 1 de Random Forest e 1 de XGBoost. Dentro dessa pasta tem
um arquivo chamado "Avaliar_modelos.py", ele é responsável por gerar dois arquivos excel mostrando as configurações que foram as melhores
para os modelos nas 3 velocidades do XGBoost e do Random Forest.

4. A pasta "scripts" tem 3 arquivos, o primeiro "Arquivos.py" conta a quantidade de arquivos e colunas que tem em cada pasta de velocidade,
como BRUISMA et al disse que houve falhas na captação dos dados, então rodei para garantir a quantidade de dados em cada velocidade. 
O "Graf_metricas.py" gera os gráficos comparativos das 3 velocidades entre Random Forest e XGBoost entre as métricas usadas.
O "Gráficos.py" é um arquivo antigo, depois eu tenho que mover ele para a pasta "arquivos antigos"

16/12/2026
Continuando as explicações:

5. A pasta de visualizações são onde todos os gráficos gerados pelos códigos foram colocados. Nela também está os arquivos excel gerados do
"Avaliar_modelos.py", e outros códigos que geram arquivos em excel, além disso as matrizes de confusão também estão aqui.

6. Agora os arquivos que estão fora das pastas que são ".gitignore", que serve para ignorar os arquivos .pdf e .csv das pastas, explicando melhor:
como todo o projeto foi feito utilizando um computador local e depois foi subido para o git a pasta com todos os arquivos .csv com os dados brutos
estava no meio das pastas que foram subidas, porém o git não suportava os arquivos por serem muito grande, os arquivos .pdf foram ignorados por
serem especificações da base de dados e não tem relação com os códigos; o arquivo "requirements.txt", está com todos os requisitos das bibliotecas
necessárias para rodar o código, é necessário para que o site hospedado no steamlit funcione; a "contagem_detalhada_dataset.xlsx" é o arquivo que mostra
a contagem da quantidade total de arquivos, colunas e dados em cada velocidade. Já a "auditoria_completa_dataset.xlsx" mostra a mesma coisa só que com 
nomes mais simplificados.

17/12/2026
Continuando as explicações:

7. Na pasta ".streamlit" contém um arquivo chamado "config.toml" referente a configuração da página streamlit para o upload de arquivos, a configuração
padrão do streamlit, se não me engano é 100 MB por arquivo, essa "config.toml" muda o tamanho máximo do arquivo que pode ser carregado para 500 MB

8. Agora finalmente a pasta do "app", nela tem uma pasta chamada "pages" referentes as páginas da interface web, sendo "1_Analise.py" referente a página 
Analise da aplicação, nesse arquivo .py está a programação para a utilização dos modelos, a parte dos cálculos e onde os arquivos .csv são carregados. 
Nessa página também mostra qual a falha, severidade e qual a confiança da predição que o modelo escolhido (XGBoost ou Random Forest, a velocidade, 
e o canal usado) identificou; o arquivo "2_Resultados.py" referente a página Resultados, nela estão todos os resultados de alguns dos calculos feito como:
Curtose, RMS, etc (os mais relevantes). Esses pontos calculados estão em um gráfico de dispersão, onde há os pontos de todas as condições, e é possível 
escolher quais condições serão vistas no gráfico. Nessa página há também os gráficos comparativos dos modelos, os gráficos mostrando as 15 features mais
importantes em cada modelo, há também mais outros gráficos nessa página; O arquivo "3_Sobre.py" mostra algumas informações sobre mim na página Sobre no 
site; o arquivo "Matriz_confusão.py" gera os .png das Matrizes de Confusão que ficam na pasta "visualizacoes".

9. Continuando na pasta "app" agora fora da pasta "pages" há 3 arquivos, o primeiro "app.py" é o arquivo que gera a interface web e cria a home page do site 
(App) esse arquivo .py usa os arquivos da pasta "pages" (1,2 e 3) para criar as páginas na web; O segundo arquivo "extrair_features.py", esse arquivo é um 
dos mais importantes desse trabalho, esse arquivo é responsável por gerar e treinar todos os modelos, cuidado na hora de rodar ele, ele exige muito e demora 
para criar os modelos; por último o arquivo "Importancia_features.py" é responsável por gerar os gráficos e os excel das features mais importantes que estão 
na pasta "visualizacoes"
 
O site está hospedado em: https://tccbombasrfxgb-egukwxwjqpapxgihyckwwv.streamlit.app/
