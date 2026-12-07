"""Confronta le quattro componenti della lapse con la loro risultante."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter

from plot_gamma_contributions import gamma_contributions
from tcr_plot_cli import parse_plot_args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="Mostra la figura a schermo.")
    args = parse_plot_args(parser)

    z = np.linspace(0, 5, 200)
    terms = np.array([gamma_contributions(zi) for zi in z])
    gamma = 1 + terms.sum(axis=1)
    styles = [
        ("Vuoti ordinari", "#008578", "-"),
        ("Vuoti profondi", "#74519c", "--"),
        ("Galassie", "#b85212", "-"),
        ("Buchi neri", "#3e454d", "--"),
    ]

    fig, ax = plt.subplots(figsize=(9, 5.7))
    fig.subplots_adjust(left=0.11, right=0.96, top=0.77, bottom=0.12)
    fig.suptitle(r"Contributi alla lapse e risultante $\gamma(z)$", y=0.96, fontsize=16)
    ax.plot(z, gamma, color="#154485", linewidth=2.8,
            label=r"Risultante  $\gamma=1+\sum_i\Delta\gamma_i$", zorder=5)
    # Ogni componente parte dalla stessa base unitaria del modello.
    for values, (label, color, linestyle) in zip(terms.T, styles):
        ax.plot(z, 1 + values, color=color, linestyle=linestyle, linewidth=1.8, label=label)

    ax.set(xlim=(0, 5), ylim=(0.995, 1.085), xlabel="Redshift z",
           ylabel=r"$\gamma(z)$ e contributi $1+\Delta\gamma_i(z)$")
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False)
    ax.grid(alpha=0.2)

    # La scala logaritmica del modulo rende leggibili i due termini negativi.
    inset = ax.inset_axes([0.52, 0.41, 0.44, 0.48])
    for values, (_, color, linestyle) in zip(terms.T[2:], styles[2:]):
        inset.semilogy(z, -values, color=color, linestyle=linestyle, linewidth=1.6)
    inset.set(xlim=(0, 5), xticks=[0, 1, 2, 3, 4, 5], xlabel="z",
              title=r"Attenuazioni $|\Delta\gamma_i|$  (scala log)")
    inset.tick_params(labelsize=8)
    inset.title.set_fontsize(10)
    inset.grid(alpha=0.2)

    output = Path(__file__).with_name("gamma_resultant.png")
    fig.savefig(output, dpi=200)
    print(output)
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
