TPSC+
=====

This is where TPSC+ differs from :doc:`TPSC <tpsc>`. TPSC+ uses an irreducible particle-hole response
function that includes some feedback from the self-energy evaluated at the
second level of approximation, namely

.. math::

    \chi^{(2)}(\mathbf{q}, iq_n)
    = -\frac{1}{2}\frac{T}{N}\sum_{\mathbf{k}, ik_n, \sigma}
    \left[ G^{(2)}_\sigma(\mathbf{k}, ik_n)
    G_\sigma^{(1)}(\mathbf{k}+\mathbf{q}, ik_n+iq_n)
    + G^{(2)}_\sigma(\mathbf{k}, ik_n)
    G_\sigma^{(1)}(\mathbf{k}-\mathbf{q}, ik_n-iq_n) \right].

See Gauvin-Ndiaye et al. (2023) for the justification of this approach. It is
similar to the pairing approximation for the pair susceptibility in
superconductivity (Kadanoff, 1961; Chen et al., 2005; Boyack et al., 2018).
The expression above allows the definition of new spin and charge
susceptibilities

.. math::

    \chi_\mathrm{sp}^{(2)}(\mathbf{q}, iq_n) =
    \frac{\chi^{(2)}(\mathbf{q}, iq_n)}
    {1-\frac{U_\mathrm{sp}}{2}\chi^{(2)}(\mathbf{q}, iq_n)},

.. math::

    \chi_\mathrm{ch}^{(2)}(\mathbf{q}, iq_n) =
    \frac{\chi^{(2)}(\mathbf{q}, iq_n)}
    {1+\frac{U_\mathrm{ch}}{2}\chi^{(2)}(\mathbf{q}, iq_n)},

which also lead to the new second-level self-energy

.. math::

    \Sigma^{(2)}_\sigma(\mathbf{k}, ik_n) =
    U n_{-\sigma} + \frac{T}{N}\frac{U}{8}\sum_{\mathbf{q}, iq_n}
    \left[ 3U_\mathrm{sp}\chi^{(2)}_\mathrm{sp}(\mathbf{q}, iq_n)
    + U_\mathrm{ch}\chi^{(2)}_\mathrm{ch}(\mathbf{q}, iq_n)\right]
    G_\sigma^{(1)}(\mathbf{k}+\mathbf{q}, ik_n+iq_n).

Both sides of this equation now depend on :math:`\Sigma^{(2)}`. As one can
see, TPSC+ extends TPSC by adding a self-consistency loop for the
self-energy. Doing so makes TPSC+ valid deeper in the renormalized classical
regime (Vilk et al., 2024). It also gives TPSC+ better benchmarks than TPSC
for the magnetic correlation length at low temperatures
(Gauvin-Ndiaye et al., 2023).
