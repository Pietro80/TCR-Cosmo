"""Contributi alla funzione di lapse gamma(z), con i parametri del fit TCR."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import tcr_core as tcr
from tcr_plot_cli import parse_plot_args


def gamma_contributions(z):
    """Restituisce i termini additivi in gamma - 1 per un singolo redshift.

    La potenza della frazione efficace rende non unica la separazione dei vuoti.
    Ripartiamo A*f_v_eff**p in proporzione ai due termini della media di potenza:
    w_d*f_deep**xi e (1-w_d)*f_shallow**xi. Le due attenuazioni sono applicate
    al contributo complessivo dei vuoti, come in tcr_core.gamma_of_z.
    """
    zt, beta = tcr.zt_mix_star, tcr.beta_mix_star
    weight = tcr.w_d(z, zt, beta)
    deep = weight * tcr.f_v_deep_z(z)**tcr.xi
    shallow = (1 - weight) * tcr.f_v_shallow_z(z)**tcr.xi
    total_weight = deep + shallow
    if total_weight == 0:
        return 0.0, 0.0, 0.0, 0.0

    void_term = tcr.A_default * tcr.f_v_eff(z, zt, beta)**tcr.p_default
    galaxies = -void_term * tcr.Ccoef * tcr.w_gal_z(z)**tcr.r_exp
    black_holes = -void_term * tcr.Bcoef * tcr.w_bh_const(z)**tcr.q
    return (void_term * shallow / total_weight, void_term * deep / total_weight,
            galaxies, black_holes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="Mostra anche la figura a schermo.")
    args = parse_plot_args(parser)

    z = np.linspace(0, 5, 200)
    shallow, deep, galaxies, black_holes = np.array([gamma_contributions(zi) for zi in z]).T
    gamma = np.array([
        tcr.gamma_of_z(zi, tcr.Ok_eff_star, tcr.zt_mix_star, tcr.beta_mix_star,
                       tcr.A_default, tcr.p_default)
        for zi in z
    ])
    np.testing.assert_allclose(1 + shallow + deep + galaxies + black_holes, gamma,
                               rtol=0, atol=1e-14)

    fig, (total, voids, damping) = plt.subplots(3, 1, figsize=(8, 8), sharex=True,
                                               constrained_layout=True)
    total.set_title(r"Contributi alla funzione di lapse $\gamma(z)$")
    total.plot(z, gamma, color="navy", label=r"$\gamma(z)$ totale")
    total.axhline(1, color="gray", linestyle="--", label=r"$\gamma=1$")
    total.set_ylabel(r"$\gamma(z)$")

    voids.plot(z, shallow, color="#12746b", label="Vuoti ordinari (shallow)")
    voids.plot(z, deep, color="#7448a1", linestyle="--", label="Vuoti profondi")
    voids.set_ylabel(r"Incremento di $\gamma$")

    # Il logaritmo permette di leggere anche l'attenuazione più piccola.
    damping.semilogy(z, -galaxies, color="#ad4915", label="Galassie")
    damping.semilogy(z, -black_holes, color="#303030", linestyle="--", label="Buchi neri")
    damping.set_ylabel(r"Riduzione $|\Delta\gamma|$")
    damping.set_xlabel("Redshift z")
    for ax in (total, voids, damping):
        ax.grid(alpha=0.25)
        ax.legend()
    total.set_xlim(z[0], z[-1])

    output = Path(__file__).with_name("gamma_contributions.png")
    fig.savefig(output, dpi=200)
    print(f"Grafico salvato in {output}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
