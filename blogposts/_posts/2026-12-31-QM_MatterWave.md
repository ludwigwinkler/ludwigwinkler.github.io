---
layout: post
title:  "Waves of Matter"
category: blog
date:   2026-12-31
excerpt: "Moment(um) of Light"
highlighter: rouge
# image: "/blog/QuantumPhysics/planck_spectrum.gif"
---
{% include mathjax3.html %}

Table of Contents:

1) Einsteins discrete energy packets
2) Bohr's energy levels
3) de Broglies matter wave
3.1) Electromagnetic waves from scratch via special relativity - Light has momentum?

SCAFFOLD (3.1 moved ahead of Bohr, since de Broglie needs $p=h/\lambda$)

Opening

- TODO Ludi: how you ran into this and what confused you. Without a story, open cold on the next bullet.
- Recall the [Planck post](https://ludwigwinkler.github.io/blog/QuantumPhysics/): the walls trade energy in packets $h\nu$, but light travelling between them was still a smooth wave.
- Question: is the light itself lumpy?
- Notation: from here on $p$ is momentum, not the packet count.

### Einstein's Light Packets

- **Failure:** in a wave, brighter means more energy, so brighter light should kick electrons out of a metal faster.
- Lenard (1902): brighter light frees more electrons, but not more energetic ones.
- **Idea (1905):** light is emitted, travels and is absorbed in packets of $h\nu$.
- One packet frees one electron, which pays an exit fee $\Phi$: $K_{\max}=h\nu-\Phi$.
- **Number:** potassium, $\Phi\approx 2.3$ eV. A 400 nm packet carries 3.10 eV and leaves 0.80 eV. A 700 nm packet carries 1.77 eV and frees nothing, however bright the lamp.
- Test: a straight line in $\nu$ with slope $h$ for every metal, confirmed by Millikan (1916).
- Collapsed derivation: Einstein's actual argument, reusing $S=k_B\ln W$.
  - At high frequencies, the measured spectrum gives $S(V)-S(V_0)=k_B\ln\left(V/V_0\right)^{E/h\nu}$.
  - $n$ independent uniform samples all land in $V$ with probability $(V/V_0)^n$.
  - Read off the sample size: $n=E/h\nu$. Light behaves like $n$ independent particles.
- Careful: the photoelectric effect was one application in the paper, not its starting point.
- Widget: sliders for frequency and brightness. Brightness changes how many electrons fly out, frequency how fast.
- **Hands over:** a packet carries energy. Does it also push?

### Light Has Momentum?

- **Setup:** an atom emits one packet. We watch it at rest, a second observer moves along with the light at a small speed $v$.
- Matter for the moving observer: $E'=\frac12m(u-v)^2\approx E-pv$.
- Light for the moving observer: fewer crests arrive (Doppler), so $h\nu'\approx h\nu-\frac{h\nu}{c}v$.
- Energy balances at rest: $E_{\text{before}}=E_{\text{after}}+h\nu$.
- Energy balances in motion: $E_{\text{before}}-p_{\text{before}}v=E_{\text{after}}-p_{\text{after}}v+h\nu-\frac{h\nu}{c}v$.
- Subtract the two: $p_{\text{before}}=p_{\text{after}}+\frac{h\nu}{c}$. The atom recoils, so the packet carries $p=\frac{h\nu}{c}=\frac h\lambda$.
- Say what went in: $E=h\nu$ holds for every observer, and energy and momentum are conserved.
- Collapsed derivation: the exact version from special relativity.
  - $E'=\gamma(E-vp)$ and $\omega'=\gamma(\omega-vk)$ have the same form.
  - So $E=\hbar\omega$ for every observer forces $p=\hbar k$.
  - This never uses $\omega=ck$, so it is not limited to light. De Broglie will need that.
- **Number:** a red packet (650 nm) carries $1.0\times10^{-27}$ kg m/s.
- Test: Compton (1923), X-rays bounce off electrons and come out with a longer wavelength, $\Delta\lambda=\frac{h}{m_ec}(1-\cos\theta)$.
- Careful: light pressure alone doesn't prove packets, since classical waves push too.
- Widget: slider for the observer's speed, showing the stretched wave next to the packet's energy.
- **Hands over:** light comes in lumps of any $\nu$. So why does hydrogen only emit a few sharp colors?

### Bohr's Energy Levels

- **Failure 1:** hydrogen emits sharp lines, $\frac1\lambda=R\left(\frac1{m^2}-\frac1{n^2}\right)$.
- **Failure 2:** Rutherford's atom (1911) has electrons circling a nucleus. Circling charges radiate, so it should collapse within about $10^{-11}$ s. Call back to the `hot-atom` widget.
- Multiply the line formula by $hc$: every line is a difference of two energies, $h\nu=E_n-E_m$ with $E_n=-\frac{hcR}{n^2}$.
- Force balance on a circular orbit gives $E=-\frac{e^2}{8\pi\varepsilon_0r}$. Any radius works, so any energy does too.
- **Postulate (1913):** only orbits with $L=m_evr=n\hbar$ are allowed, where $\hbar=h/2\pi$, and those don't radiate. Bohr had no reason why.
- Result: $r_n=n^2\cdot0.0529$ nm and $E_n=-\frac{13.6\text{ eV}}{n^2}$, which also predicts $R$ without fitting anything.
- **Number:** the drop $3\to2$ releases 1.89 eV, which is 656 nm, hydrogen's red line.
- Contrast: Planck's levels $nh\nu$ are evenly spaced, these crowd together towards the top.
- Widget: click two rungs of the energy ladder and the matching line lights up in the spectrum.
- **Hands over:** why whole numbers? The last time we saw them, a wave had to fit into a box.

### De Broglie's Matter Wave

- **Idea (1924):** if a light wave has momentum $p=h/\lambda$, maybe an electron with momentum has a wavelength $\lambda=h/p$.
- The hot box: a round trip fits whole wavelengths, $2L_{\text{box}}=n\lambda$.
- The orbit is a round trip too: $2\pi r=n\lambda=\frac{nh}{p}$.
- Rearrange: $L=rp=\frac{nh}{2\pi}=n\hbar$. Bohr's unexplained rule falls out.
- **Numbers:** an electron at 54 V has 0.167 nm, about the spacing of atoms in a crystal. A football (0.43 kg, 25 m/s) has $6\times10^{-35}$ m.
- Test: Davisson and Germer (1927), electrons scattered off nickel interfere like waves, 0.165 nm measured.
- Careful: the electron doesn't wiggle along its path, and $\nu\lambda=c$ only holds for light.
- Careful: flipping $p=h/\lambda$ is our shortcut. De Broglie argued from relativity, close to the collapsed derivation above.
- Widget: a wave wrapped around an orbit, adapted from `standing-wave`. It reinforces itself when $2\pi r=n\lambda$ and cancels otherwise.

Ending

- Bohr's orbits still fail for helium, and they get hydrogen's lowest state wrong.
- Stop on: if matter is a wave, which equation does it obey? (Schrödinger post)