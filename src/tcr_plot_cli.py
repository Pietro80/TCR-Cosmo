"""Opzioni late-time comuni ai grafici TCR."""

import tcr_core as tcr


def parse_plot_args(parser):
    parser.add_argument("--Om-late", type=float, default=0.295,
                        help="Omega_m del ramo TCR late-time (default: %(default)s)")
    parser.add_argument("--H0-tcr", type=float, default=66.8,
                        help="H0 del ramo TCR late-time in km/s/Mpc (default: %(default)s)")
    args = parser.parse_args()
    tcr.set_tcr_late_params(H0=args.H0_tcr, Om=args.Om_late)
    return args
