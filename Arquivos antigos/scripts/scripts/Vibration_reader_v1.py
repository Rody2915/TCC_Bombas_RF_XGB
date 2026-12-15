import os
import pandas as pd
import numpy as np
from scipy.stats import kurtosis


def extrair_features(arquivo, classe):

    df = pd.read_csv(arquivo)

    resultados = []

    for coluna in df.columns[1:]:

        sinal = df[coluna]

        rms = np.sqrt(np.mean(sinal ** 2))

        pico = np.max(np.abs(sinal))

        media = np.mean(sinal)

        desvio = np.std(sinal)

        curtose_val = kurtosis(
            sinal,
            fisher=False
        )

        fator_crista = pico / rms

        resultados.append({

            "Amostra": int(coluna),

            "RMS": rms,

            "Pico": pico,

            "Media": media,

            "Desvio": desvio,

            "Curtose": curtose_val,

            "Fator_Crista": fator_crista,

            "Classe": classe

        })

    return pd.DataFrame(resultados)


caminho_principal = r"C:\Users\rodri\OneDrive\Desktop\TCC_Bombas_RF\dados_brutos\Dataset\Vibration\Motor-2\75"

todas_as_classes = []

for pasta in os.listdir(caminho_principal):

    caminho_pasta = os.path.join(
        caminho_principal,
        pasta
    )

    if os.path.isdir(caminho_pasta):

        print(f"\nProcessando: {pasta}")

        for arquivo in os.listdir(caminho_pasta):

            if arquivo.endswith("-ch4.csv"):

                caminho_csv = os.path.join(
                    caminho_pasta,
                    arquivo
                )

                resultado = extrair_features(
                    caminho_csv,
                    pasta
                )

                print(
                    f"Amostras encontradas: {len(resultado)}"
                )

                todas_as_classes.append(
                    resultado
                )

base_final = pd.concat(
    todas_as_classes,
    ignore_index=True
)

print("\n================================")
print("BASE FINAL CRIADA")
print("================================")

print(
    f"Total de amostras: {len(base_final)}"
)

print("\nPrimeiras linhas:\n")

print(base_final.head())

base_final.to_excel(
    "base_features_geral.xlsx",
    index=False
)

print(
    "\nArquivo base_features_geral.xlsx salvo com sucesso!"
)

print()

print(
    base_final["Classe"].value_counts()
)
