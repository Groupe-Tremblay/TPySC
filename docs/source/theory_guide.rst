.. theory_guide

Theory guide
============

This page reviews the methods implemented in TPySC.

.. _sec-desc-tpscp:

Description of the methods
--------------------------

TPSC
^^^^

TPSC is a non-perturbative method for the
one-band Hubbard model. It is valid from weak to intermediate coupling
(:math:`U \leq 6t`). It also respects the Mermin-Wagner theorem, the Pauli
principle and the charge and spin conservation laws.
This method is based on satisfying the *RPA-like* sum rules for the spin and charge
susceptibilities

.. math::

    \chi_\mathrm{sp}(\mathbf{r}=\mathbf{0}, \tau=0)
    &= \frac{T}{N}\sum_{\mathbf{q}, iq_n}
    \frac{\chi^{(1)}(\mathbf{q}, iq_n)}
    {1-\frac{U_\mathrm{sp}}{2}\chi^{(1)}(\mathbf{q}, iq_n)} \\
    &= n-2\langle \mathrm{n}_{\uparrow}\mathrm{n}_{\downarrow}\rangle,

.. math::

    \chi_\mathrm{ch}(\mathbf{r}=\mathbf{0}, \tau=0)
    &= \frac{T}{N}\sum_{\mathbf{q}, iq_n}
    \frac{\chi^{(1)}(\mathbf{q}, iq_n)}
    {1+\frac{U_\mathrm{ch}}{2}\chi^{(1)}(\mathbf{q}, iq_n)} \\
    &= n+2\langle \mathrm{n}_{\uparrow}\mathrm{n}_{\downarrow}\rangle-n^2,

where :math:`n` is the electronic density of the system (not to be confused
with the Matsubara frequency indices), :math:`\chi^{(1)}` is the first-level
irreducible particle-hole response function given by

.. math::

    \chi^{(1)}(\mathbf{q}, iq_n) = -\frac{T}{N}\sum_{\mathbf{k}, ik_n, \sigma}
    G_\sigma^{(1)}(\mathbf{k}, ik_n)
    G^{(1)}_\sigma(\mathbf{k}+\mathbf{q}, ik_n+iq_n)

and :math:`U_\mathrm{sp/ch}` are the irreducible spin and charge vertices.
Note that :math:`G^{(1)}`, written

.. math::

    G^{(1)}(\mathbf{k}, ik_n) =
    \frac{1}{ik_n-\epsilon_\mathbf{k}+\mu^{(1)}}

and sometimes denoted :math:`G^{(0)}`, is the first-level approximation of the
Green's function. It is the same as the non-interacting propagator. The
distinction is made because :math:`G^{(1)}` contains a constant self-energy
which is absorbed in the chemical potential, denoted :math:`\mu^{(1)}`.

The three unknowns are the two vertices and the double occupancy
:math:`\langle \mathrm{n}_\uparrow \mathrm{n}_\downarrow \rangle`. To find
them, we need the TPSC *ansatz*, which defines :math:`U_\mathrm{sp}` as

.. math::

    U_\mathrm{sp} = U\frac{\langle\mathrm{n}_\uparrow \mathrm{n}_\downarrow\rangle}
    {\langle\mathrm{n}_\uparrow\rangle\langle\mathrm{n}_\downarrow\rangle}.

Inserting the ansatz back into the spin sum rule allows one to solve for
:math:`U_\mathrm{sp}` self-consistently. The charge sum rule is then used in
the same manner to find :math:`U_\mathrm{ch}`. Having found these local vertices, it is possible to
compute the self-energy at the second level of approximation

.. math::

    \Sigma^{(2)}_\sigma(\mathbf{k}, ik_n) =
    U n_{-\sigma} + \frac{T}{N}\frac{U}{8}\sum_{\mathbf{q}, iq_n}
    \left[ 3U_\mathrm{sp}\chi_\mathrm{sp}(\mathbf{q}, iq_n)
    + U_\mathrm{ch}\chi_\mathrm{ch}(\mathbf{q}, iq_n)\right]
    G_\sigma^{(1)}(\mathbf{k}+\mathbf{q}, ik_n+iq_n).

This self-energy enters the interacting Green's function through
:math:`G^{(2)} = \left(\left[G^{(1)}\right]^{-1}-\Sigma^{(2)}\right)^{-1}`.
The regular TPSC procedure ends here.

TPSC+
^^^^^

This is where TPSC+ differs. TPSC+ uses an irreducible particle-hole response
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
