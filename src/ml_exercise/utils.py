import polars as pl
import matplotlib.pyplot as plt
import seaborn as sns

# region Distribution
def plot_numerical_var(
        df : pl.DataFrame,
        columns : list[str] | None = None
) -> None:
    
    # Select numerical columns
    numeric_columns = df.select(pl.selectors.numeric()).columns

    if columns is None:
        columns = numeric_columns

    else:
        missing = [c for c in columns if c not in df.columns]

        if missing:
            raise ValueError(f'Le colonne {missing} passate non esistono')

        non_numeric = [c for c in columns if c not in numeric_columns]

        if non_numeric:
            raise ValueError(f'Le colonne {non_numeric} passate non sono numeriche')
    
    df = df.select(
        pl.col(columns)
    )


    # Plot
    n_cols = 3
    n_rows = int(df.shape[1] + n_cols -1) // n_cols 

    _ , axes = plt.subplots(n_rows, n_cols, figsize=(n_cols*3, n_rows*3), layout='constrained')

    ax_flat = axes.flatten()

    for i, column in enumerate(df.columns):
        
        sns.histplot(df[column], ax=ax_flat[i])

        ax_flat[i].set_title(column)
        ax_flat[i].grid(axis='y', linestyle='-', alpha=0.6)


    for j in range(len(df.columns), len(ax_flat)):
        ax_flat[j].set_visible(False)



# region Box plot
def plot_box_plot(
        df: pl.DataFrame,
        columns: list[str] | None = None
) -> None:

    # Select numerical columns
    numeric_columns = df.select(pl.selectors.numeric()).columns

    if columns is None:
        columns = numeric_columns

    else:
        missing = [c for c in columns if c not in df.columns]

        if missing:
            raise ValueError(f'Le colonne {missing} passate non esistono')

        non_numeric = [c for c in columns if c not in numeric_columns]

        if non_numeric:
            raise ValueError(f'Le colonne {non_numeric} passate non sono numeriche')
    
    df = df.select(
        pl.col(columns)
    )

    n_cols = 3
    n_rows = int(df.shape[1] + n_cols -1) // n_cols 

    _ , axes = plt.subplots(n_rows, n_cols, figsize=(n_cols*3, n_rows*3), layout="constrained")

    ax_flat = axes.flatten()

    for i, col in enumerate(df.columns):

        sns.boxplot(x=df[col], color='lightgreen', ax=ax_flat[i])

        ax_flat[i].set_title(f'{col}')
        ax_flat[i].set_xlabel('')


    for j in range(len(df.columns), len(ax_flat)):
        ax_flat[j].set_visible(False)





# region df_stat
from scipy.stats import iqr, median_abs_deviation

# la trimmed mean è la media dopo aver eliminato un certo numero di valori estremi
# MAD = median absolute deviation = deviazione dalla mediana -> valore assoluto -> mediana

# def 
# means = []
# medians = []

# stds = []
# iqrs = []
# MAD = []

# for i, col in enumerate(df.columns):
#     means.append(
#         df.select(
#         pl.col(col).mean().round(2)).item()
#     )
#     medians.append(
#         df.select(
#             pl.col(col).median().round(2)
#         ).item()
#     )

#     stds.append(
#         round(df[col].std(), 2)
#     )

#     iqrs.append(
#         iqr(df[col]).round(2)
#     )

#     MAD.append(
#         median_abs_deviation(df[col]).round(2)
#     )


# df_stat = pl.DataFrame({
#         'columns' : df.columns,
#         'media' : means,
#         'mediana' : medians,
#         'sdt' : stds,
#         'iqr' : iqrs,
#         'MAD' : MAD
    
# })

# df_stat



# region Correlation
import numpy as np
from typing import Literal

def plot_corr(
        df : pl.DataFrame,
        method : Literal['pearson', 'spearman', 'both'] = 'pearson',
        columns : list[str] | None = None
) -> None:

    numeric_columns = df.select(
        pl.selectors.numeric()
    ).columns

    if columns is None:
        columns = numeric_columns
    else:
        invalid_col = [c for c in columns if c not in df.columns]

        if invalid_col:
            raise ValueError(f'Le colonne {invalid_col} non sono presenti nel dataset')

        invalid_numeric = [c for c in columns if c not in numeric_columns]

        if invalid_numeric:
            raise ValueError(f'Le colonne {invalid_numeric} non sono numeriche')


    df = df.select(columns)


    # if method == 'spearman':
    #     df = df.select(
    #         pl.all().rank()
    #     )
    
    # corr_matrix = df.corr() # non gestisce il problema dei nulli

    methods = [method] if method != 'both' else ['pearson', 'spearman']

    n = len(columns)

    _, axes = plt.subplots(
        1, len(methods),
        figsize=(len(methods)*(n*.8+2), n*.8+1),
        squeeze=False,
        layout='constrained'
        )

    axes = axes.flatten()

    for ax, m in zip(axes, methods):
        corr_value = df.select(
            pl.corr(c1, c2, method=m).alias(f'{c1}|{c2}')
            for c1 in columns for c2 in columns
        ).row(0)

        corr_matrix = np.array(corr_value).reshape(n,n)

        sns.heatmap(corr_matrix, annot=True, cmap='vlag', fmt='.2f', linewidths=.3, xticklabels=columns, yticklabels=columns, vmin=-1, vmax=1, center=0, square=True, ax=ax, cbar=(ax is axes[-1]))

        ax.set_title(f'Correlation matrix - {m}')
        ax.tick_params(axis='y', rotation=0)



# region pair_plot
def plot_pairplot(
        df : pl.DataFrame,
        columns : list[str] | None = None,
        target : str | None = None
) -> None:

    numeric_columns = df.select(
        pl.selectors.numeric()
    ).columns

    if columns is None:
        columns = numeric_columns
    else:
        invalid_col = [c for c in columns if c not in df.columns]

        if invalid_col:
            raise ValueError(f'Le colonne {invalid_col} non sono presenti nel dataset')

        invalid_numeric = [c for c in columns if c not in numeric_columns]

        if invalid_numeric:
            raise ValueError(f'Le colonne {invalid_numeric} non sono numeriche')


    df = df.select(columns)

    sns.pairplot(
        df.to_pandas(),
        palette="viridis",
        hue=target,
        corner=True,
        height=3.5,
        plot_kws={'alpha': 0.5, 's': 20}
    )