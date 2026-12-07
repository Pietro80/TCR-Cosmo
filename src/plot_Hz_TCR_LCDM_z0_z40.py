#!/usr/bin/env python3
"""Estende a z=40 le curve H(z) del confronto a basso redshift."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import tcr_core as tcr
from tcr_plot_cli import parse_plot_args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="Mostra anche la figura a schermo")
    args = parse_plot_args(parser)

    z = np.linspace(0, 40, 2001)
    h_lcdm = tcr.H_LCDM(z)
    h_tcr = np.array([
        tcr.H_TCR_obs(zi, tcr.Ok_eff_star, tcr.zt_mix_star, tcr.beta_mix_star,
                      tcr.A_default, tcr.p_default)
        for zi in z
    ])
    scarto = 100 * (h_tcr / h_lcdm - 1)

    fig, (ax, ax_scarto) = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True, constrained_layout=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )
    ax.set_title(r"Espansione $H(z)$ da $z=0$ a $z=40$" "\n"
                 "Estrapolazione del modello a basso redshift")
    ax.plot(z, h_lcdm, "--", color="#28548a", label=r"$\Lambda$CDM", linewidth=2)
    ax.plot(z, h_tcr, color="#a94522", label="TCR-Cosmo", linewidth=2)
    ax.set_ylabel(r"$H(z)$ [km s$^{-1}$ Mpc$^{-1}$]")
    ax.legend()

    ax_scarto.axhline(0, color="0.5", linestyle="--", linewidth=1)
    ax_scarto.plot(z, scarto, color="#a94522", linewidth=2)
    ax_scarto.set_ylabel(r"$100\,(H_{\rm TCR}/H_{\Lambda{\rm CDM}}-1)$ [%]")
    ax_scarto.set_xlabel("Redshift z")
    ax_scarto.set_xlim(0, 40)
    for panel in (ax, ax_scarto):
        panel.grid(alpha=0.25)

    output = Path(__file__).with_name("Hz_TCR_LCDM_z0_z40.png")
    fig.savefig(output, dpi=220)
    print(output)
    print(f"z=40   H_LCDM={h_lcdm[-1]:.2f}   H_TCR={h_tcr[-1]:.2f}"
          f" km/s/Mpc   scarto={scarto[-1]:+.3f}%")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
