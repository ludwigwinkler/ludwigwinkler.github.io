---
layout: post
title:  "A Machine Learners Intro to Quantum Physics"
category: blog
date:   2026-11-01
excerpt: "What's up with the cat?"
highlighter: rouge
# image: "/blog/blogthumbnails/FeynmanKac.png"
---
{% include mathjax3.html %}

[ Ludi ]: #
Our recognizable world at the level that we humans observe it is governed by continuous physics.
There might be discrete behavior in some things but for the most part physical things change smoothly and continuously.
You kick a ball and it flies in a continuous arc where position, velocity and acceleration changes continuously over the length of its trajectory.
You heat up water and you can see how the temperature rises smoothly and at the end you can pour yourself a nice tea.

That was the world that physicists observed around 1900.
Almost every observable behavior was governed by Newtonian physics and could be explained to a very satisfactory extend.
The first flight would take off in 1903 but the basic physics were known that governed the equations of flight.
Heat and thermodynamics was well understood to the extend that predictions could be made.
The understanding even went so far that physicsts claimed that physics was essentially solved.
In general, physicists had satisfactory equations for almost all observable things and could make accurate predictions for them.

Except for a hot box.

That one stumped physicists.
If you have seen the movie 'Se7en' almost 100 years later (personally I don't like scary movies), the folks back then would have probably asked themselves "What's in the box?".
With foresight 20/20, a lot of things in quantum physics seem to revolve around boxes and sometimes you add a cat that's alive and/or dead, depending on how you ask.
But that's a hint for another blog post.

## What's up with the hot box?

[ Ludi ]: #

So we hinted at a hot box emitting light.
In order to understand that, we first have to understand how temperature interacts with atoms and their components and how this is tied to electromagnetic radiation.

Thermal energy (and thus temperature by extension) the random motion of the matter itself, mostly atoms vibrating and bumping into each other, plus free electrons darting about in metals.
That motion shakes charges, and shaking charges give off radiation.
So radiation is one way thermal energy gets out, which is why the Sun can warm you through empty space.
In a closed box in equilibrium, a small share of the energy is carried by the radiation, and the matter and the radiation keep trading it.

{% include_relative html/2026-11-01-QuantumPhysics.html widget="hot-atom" %}

If we now repeat those two atoms and their moving electrons periodically we obtain a lattice of these atoms where neighboring electrons keep exchanging energy.
So within a lattice of regularly placed atoms and their electrons, the thermal energy is exchanged constantly.

So what happens at the surface of such a material?
There the atoms essentially only have neighbors to their left which soak up the radiation, and to the right the surface electrons are free to give off their energy into the emptiness of the space.

{% include_relative html/2026-11-01-QuantumPhysics.html widget="hot-wall" %}

Light is an electromagnetic wave: electric and magnetic fields propagate through space, interfere, and reflect from surfaces.
We knew how to describe this long before quantum mechanics.
The difficulty appeared when physicists asked a seemingly different question: **how much energy does light carry in thermal equilibrium?**

To connect the wave picture to that energy question, we will follow a simple chain:

1. reflecting walls turn travelling waves into standing-wave modes;
2. each mode behaves like a harmonic oscillator that can store energy;
3. statistical mechanics tells us how that energy is distributed, and Planck's counting changes the classical answer.

### 1.1 From travelling waves to oscillators

Imagine light trapped between two reflecting walls at $x=0$ and $x=L$.
We first want to understand which field patterns can live between them, before asking how much energy those patterns contain.
For this purpose, we idealize the walls as perfect conductors.

#### Why reflection produces a standing wave

Take an electric field polarized parallel to the walls, and denote that field component by $\mathcal E(x,t)$.
At a perfectly conducting surface, this component must vanish: the conductor's charges respond so that there is no tangential electric field at the wall.
The boundary conditions are therefore

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\mathcal E(0,t)=\mathcal E(L,t)=0
\qquad\text{for every }t.
$$
</div>

The words **for every $t$** matter.
A single travelling wave might happen to be zero at a wall at one instant, but its next crest would make the field nonzero again.
Reflection supplies a second wave travelling in the opposite direction, with exactly the phase needed to cancel the first wave at the surface.

For example, consider these two waves:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\mathcal E_{\rightarrow}(x,t)&=A\sin(kx-\omega t),
\\
\mathcal E_{\leftarrow}(x,t)&=A\sin(kx+\omega t).
\end{align*}
$$
</div>

Here $\lambda$ is the wavelength and $\nu$ is the frequency in hertz.
The wavenumber is $k=2\pi/\lambda$, the angular frequency is $\omega=2\pi\nu=ck$, and $c$ is the speed of light.
At $x=0$, the two fields are $-A\sin(\omega t)$ and $+A\sin(\omega t)$, so they cancel at every instant.
Inside the cavity, their sum is

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\mathcal E(x,t)
&=A\sin(kx-\omega t)+A\sin(kx+\omega t)
\\
&=\underbrace{2A\sin(kx)}_{\text{fixed spatial pattern}}
\underbrace{\cos(\omega t)}_{\text{oscillating amplitude}}.
\end{align*}
$$
</div>

This is a **standing wave**.
The two constituent waves still travel, but their sum has nodes that stay in the same places.
Between the nodes, the field grows, shrinks, and reverses direction instead of carrying a crest across the box.

We have satisfied the left wall automatically.
The right wall adds another condition: $\sin(kL)$ must also vanish.
Thus

<div style="overflow-x: auto; overflow-y: hidden;">
$$
k_nL=n\pi,
\qquad
k_n=\frac{n\pi}{L},
\qquad
\lambda_n=\frac{2L}{n},
\qquad
\nu_n=\frac{nc}{2L},
\qquad n=1,2,3,\ldots
$$
</div>

Only an integer number of half-wavelengths fits between the walls.
Each allowed spatial pattern is a **mode**, and a general field in the cavity can be built by superposing these modes.
The walls have selected the frequencies; they have not yet told us how strongly any mode is excited.

#### Why one mode is a harmonic oscillator

Once we choose a mode, its spatial shape is fixed.
The only thing left to evolve is its amplitude.
After a convenient normalization, we can describe that amplitude with one coordinate $q(t)$, whose equation of motion is

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\ddot q+\omega^2q=0,
\qquad
q(t)=Q\cos(\omega t+\phi).
$$
</div>

This is exactly the equation for a mass on a spring.
There is no literal mass bouncing around inside the cavity: the oscillator coordinate describes the strength of one electromagnetic field pattern.

What energy does this oscillator store?
Electromagnetic energy is quadratic in the electric and magnetic fields.
Integrating those contributions over the cavity and absorbing the mode's normalization into $q$ and its conjugate momentum $p=\dot q$ gives

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\boxed{
E_\nu(q,p)=\frac12p^2+\frac12\omega^2q^2.
}
$$
</div>

The two terms describe the exchange between the magnetic and electric contributions to the mode's energy, just as a mechanical oscillator exchanges kinetic and potential energy.
When the electric field passes through zero, the mode's energy has not disappeared: it is stored in the magnetic field.

Substituting the oscillating solution makes the total energy particularly clear:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
E_\nu
&=\frac12\omega^2Q^2\sin^2(\omega t+\phi)
 +\frac12\omega^2Q^2\cos^2(\omega t+\phi)
\\
&=\frac12\omega^2Q^2.
\end{align*}
$$
</div>

Without energy exchange with its surroundings, the mode keeps this same total energy throughout its oscillation.
A larger amplitude $Q$ means more energy, not a higher frequency.
In classical physics, $Q$ can vary continuously, so the mode can store any nonnegative energy.
**Discrete allowed frequencies do not imply discrete allowed energies.**
That second kind of discreteness will be Planck's step.

#### From individual oscillators to a radiation spectrum

We now know what stores the energy: each independent field mode is an oscillator.
To obtain a spectrum, we need both the number of modes near a frequency and the mean energy in each one.

Moving to a cubic cavity with side length $L$, we need one integer for each spatial direction.
The allowed frequencies become

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\nu_{n_xn_yn_z}
=
\frac{c}{2L}
\sqrt{n_x^2+n_y^2+n_z^2}.
$$
</div>

This equation gives us a convenient picture.
Ignoring boundary corrections for a large cavity, the spatial patterns correspond to points $(n_x,n_y,n_z)$ in the positive octant of an integer lattice; we will count their polarizations separately.
All modes with frequencies below some $\nu$ sit inside an octant of a sphere whose radius is fixed by

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\sqrt{n_x^2+n_y^2+n_z^2}
\leq
\frac{2L\nu}{c}
\equiv R.
$$
</div>

For a macroscopic cavity, these lattice points are packed densely enough that we can replace the point count by the volume of the octant.
We then multiply by two because an electromagnetic wave has two independent polarizations:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
N(\nu)
&\approx
\underbrace{2}_{\text{polarizations}}
\underbrace{\left(\frac18\right)}_{\text{positive octant}}
\underbrace{\left(\frac{4\pi R^3}{3}\right)}_{\text{sphere}}
\\
&=
2\left(\frac18\right)\frac{4\pi}{3}
\left(\frac{2L\nu}{c}\right)^3
\\
&=
\frac{8\pi L^3}{3c^3}\nu^3.
\end{align*}
$$
</div>

This counts every mode with frequency up to $\nu$.
To count only the modes in a thin shell $d\nu$, we differentiate:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
dN
&=
\frac{dN}{d\nu}\,d\nu
=
\frac{8\pi L^3}{c^3}\nu^2\,d\nu.
\end{align*}
$$
</div>

Finally, divide by the cavity volume $V=L^3$.
The number of modes per unit volume and per unit frequency is

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\boxed{
g(\nu)
=
\frac{1}{V}\frac{dN}{d\nu}
=
\frac{8\pi\nu^2}{c^3}.
}
$$
</div>

The $\nu^2$ is not a thermodynamic statement.
It is pure geometry.
Larger frequencies correspond to larger spheres in mode space, and the number of new lattice points in a thin shell grows like the surface area of that sphere.
In plain language: there are many more high-frequency modes available than low-frequency ones.

{% include_relative html/2026-11-01-QuantumPhysics.html widget="cavity-modes" %}

Let $u(\nu,T)\,d\nu$ be the radiation energy per unit volume in the frequency interval $[\nu,\nu+d\nu]$ at temperature $T$.
This **spectral energy density** is the number of available modes times their mean energy:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
u(\nu,T)
=
\underbrace{\frac{8\pi\nu^2}{c^3}}_{\text{modes per volume and frequency}}
\underbrace{\langle E_\nu\rangle}_{\text{mean energy per mode}}.
$$
</div>

The mode count is done.
What remains is to ask how much energy classical thermodynamics wants to place into each of these modes.
This innocent-looking second factor is where things go wrong.

### 1.2 Classical equipartition pays every mode, and the bill diverges

Now let the cavity walls exchange energy with the radiation until it reaches thermal equilibrium at temperature $T$.
The perfectly reflecting walls were an idealization for finding the modes; weak absorption and emission allow those modes to thermalize without appreciably changing their spatial patterns.
This equilibrium cavity radiation is the blackbody radiation whose spectrum we want to predict.

The walls act as a heat bath for our oscillators.
We already know each mode's energy function $E_\nu(q,p)=\frac12p^2+\frac12\omega^2q^2$; what we need now is the probability of finding it at a particular $(q,p)$.
In the canonical ensemble, a configuration with energy $E_\nu(q,p)$ receives the Boltzmann weight

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
P(q,p)
&\propto
\exp\left[-\frac{E_\nu(q,p)}{k_BT}\right]
\\
&=
\exp\left[-\frac{p^2}{2k_BT}\right]
\exp\left[-\frac{\omega^2q^2}{2k_BT}\right].
\end{align*}
$$
</div>

The distribution factorizes into two Gaussians.
Reading off their variances gives

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\langle p^2\rangle=k_BT,
\qquad
\langle q^2\rangle=\frac{k_BT}{\omega^2}.
$$
</div>

We can now put those variances back into the two pieces of the oscillator energy:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\left\langle\frac12p^2\right\rangle
&=
\frac12k_BT,
\\
\left\langle\frac12\omega^2q^2\right\rangle
&=
\frac12\omega^2\frac{k_BT}{\omega^2}
=
\frac12k_BT.
\end{align*}
$$
</div>

Each quadratic degree of freedom receives $\frac12k_BT$, so one electromagnetic mode receives

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\boxed{
\langle E_\nu\rangle_{\text{classical}}
=
k_BT.
}
$$
</div>

Notice what disappeared: the frequency.
A high-frequency mode does fluctuate with a smaller amplitude, since $\langle q^2\rangle\propto 1/\omega^2$, but its restoring force is larger by exactly the compensating factor $\omega^2$.
Classical equipartition therefore pays every mode the same average wage $k_BT$, no matter how quickly it oscillates.

Putting this result into the mode count from the previous section gives the Rayleigh-Jeans spectrum:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\boxed{
u_{\mathrm{RJ}}(\nu,T)
=
\frac{8\pi\nu^2}{c^3}k_BT.
}
$$
</div>

At small frequencies, this agrees with experiment.
At large frequencies, it does the exact opposite of what is observed.
The measured spectrum reaches a maximum and then drops towards zero, while the Rayleigh-Jeans prediction keeps growing as $\nu^2$.

Let's make the problem explicit by temporarily refusing to count modes above some cutoff $\Lambda$.
The total predicted energy density is then

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{U_{\mathrm{RJ}}(\Lambda,T)}{V}
&=
\int_0^\Lambda u_{\mathrm{RJ}}(\nu,T)\,d\nu
\\
&=
\frac{8\pi k_BT}{c^3}
\int_0^\Lambda \nu^2\,d\nu
\\
&=
\frac{8\pi k_BT}{3c^3}\Lambda^3.
\end{align*}
$$
</div>

The cutoff was only put in by hand, so classical physics asks us to remove it again.
Doing so gives

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\lim_{\Lambda\rightarrow\infty}
\frac{U_{\mathrm{RJ}}(\Lambda,T)}{V}
=
\infty.
$$
</div>

No individual mode carries an infinite amount of energy.
Every mode only gets the perfectly ordinary amount $k_BT$.
The infinity appears because classical physics combines two individually harmless statements:

- electromagnetic modes exist at arbitrarily high frequencies;
- every one of those modes receives the same nonzero mean energy.

Worse still, the number of available modes grows as $\nu^2$.
We are not only paying infinitely many modes; the number of modes on the payroll grows as we move to higher frequencies.
Ehrenfest later gave this failure its memorable name: the **ultraviolet catastrophe**.

This is not the sort of disagreement one repairs with a missing factor of $2$ or $\pi$.
The measured spectrum contains a temperature-dependent crossover: above some frequency, thermal excitation becomes increasingly unlikely.
Classical electromagnetism plus equipartition has no way to construct such a frequency scale from $c$, $k_B$, and $T$.
Nothing in the theory tells a mode that it has become too expensive to excite.

Planck's constant $h$ provides the missing exchange rate.
It turns a frequency into an energy through $h\nu$, which can then be compared with the thermal scale $k_BT$.
Historically, however, Planck did not start by declaring that energy equals $h\nu$ and working forward.
He first found a formula that fit the spectrum and then worked backwards to the entropy that could produce it.

### 1.3 Planck makes the energy ledger countable

The modern version of the story is almost suspiciously clean:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
E_n=nh\nu,
\qquad n=0,1,2,\ldots
$$
</div>

Assume these energies, calculate a partition function, and Planck's law drops out.
That derivation is useful, and we will do it shortly, but it reverses the historical order.
Planck arrived at the radiation law first.
The finite energy elements entered when he tried to explain the law through entropy and Boltzmann's counting.

#### December 1900: reluctantly count with Boltzmann

Planck modelled matter in the cavity walls as tiny charged oscillators, or resonators, each exchanging energy with radiation at its own frequency.

Planck had resisted Boltzmann's probabilistic interpretation of entropy for years.
Still, Boltzmann's relation was the available bridge between a macroscopic entropy and microscopic arrangements:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\boxed{
S=k_B\ln W,
}
$$
</div>

where $W$ is the number of microscopic arrangements compatible with the macroscopic energy.

##### Step 1: make the energy countable

Consider $N$ distinguishable resonators of the same frequency with total energy $E$.
The word distinguishable matters here: resonator 1 sits at a different location in the cavity wall than resonator 2, so exchanging their energies gives us a different microscopic arrangement.

Now we immediately run into a problem.
If the energy is continuous, then the first resonator could hold $0.1E$, or $0.1001E$, or $0.10001E$, and so on.
There are uncountably many ways to distribute the energy, which means that $W$ is not yet a finite object that we can count.

Planck therefore introduced a small energy element $\varepsilon$ and wrote the total energy as an integer number $P$ of these elements:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
E=P\varepsilon,
\qquad
P=0,1,2,\ldots
$$
</div>

At this point $\varepsilon$ is just a counting unit.
Instead of asking how an arbitrary continuous energy $E$ is shared, we ask how $P$ identical energy elements are shared.
The energy of resonator $i$ can then be written as

<div style="overflow-x: auto; overflow-y: hidden;">
$$
E_i=p_i\varepsilon,
\qquad
p_i\in\{0,1,2,\ldots\},
$$
</div>

and conservation of energy becomes

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\sum_{i=1}^{N}p_i=P.
$$
</div>

So the microscopic states are no longer arbitrary real-valued energies.
They are integer tuples

<div style="overflow-x: auto; overflow-y: hidden;">
$$
(p_1,p_2,\ldots,p_N)
$$
</div>

whose entries add up to $P$.
This is now something we can actually count.

##### Step 2: count the energy assignments

We are distributing $P$ **identical energy packets** over $N$ **distinguishable slots**, the resonators, with empty slots allowed.
This is the standard **stars-and-bars** count: arrange $P$ packets and $N-1$ dividers in $P+N-1$ positions.
Choosing the divider positions, or equivalently the packet positions, gives the binomial coefficient

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
W
&=
\binom{P+N-1}{N-1}
\\
&=
\binom{P+N-1}{P}
\\
&=
\frac{(P+N-1)!}{P!(N-1)!}.
\end{align*}
$$
</div>

This number $W$ is the bridge Planck needed.
It translates one macroscopic statement, "the resonators share total energy $E$", into the number of microscopic ways in which that statement can be true.

Let's turn those integer tuples into something we can see.
The nine resonators below all have the same frequency, and each red dot represents one energy element $\varepsilon$.
Redistributing the dots changes the microscopic assignment $(p_1,\ldots,p_9)$, but not the total energy $E=P\varepsilon$.

{% include_relative html/2026-11-01-QuantumPhysics.html widget="planck-packets" %}

##### Step 3: turn the count into an entropy

Boltzmann tells us to take the logarithm:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
S_N
&=
k_B\ln W
\\
&=
k_B
\left[
\ln(P+N-1)!
-\ln P!
-\ln(N-1)!
\right].
\end{align*}
$$
</div>

Here $S_N$ is the entropy of all $N$ resonators together.
Planck was interested in a macroscopic collection, so both $N$ and $P$ are enormous.
We can therefore use Stirling's approximation,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\ln n!
\approx
n\ln n-n.
$$
</div>

We also neglect the difference between $N-1$ and $N$, which becomes irrelevant for a macroscopic number of resonators.
Substituting Stirling's approximation gives

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{S_N}{k_B}
&\approx
(P+N)\ln(P+N)
-(P+N)
\\
&\quad
-P\ln P
+P
\\
&\quad
-N\ln N
+N.
\end{align*}
$$
</div>

The terms without logarithms cancel:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
-(P+N)+P+N=0,
$$
</div>

so we are left with

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\frac{S_N}{k_B}
\approx
(P+N)\ln(P+N)
-P\ln P
-N\ln N.
$$
</div>

##### Step 4: rewrite everything per resonator

Let

<div style="overflow-x: auto; overflow-y: hidden;">
$$
U=\frac{E}{N}
$$
</div>

be the mean energy of one resonator.
Since $E=P\varepsilon$, the mean number of energy elements per resonator is

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\frac{P}{N}
=
\frac{E}{N\varepsilon}
=
\frac{U}{\varepsilon},
$$
</div>

It is convenient to temporarily give this ratio a short name,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
x=\frac{P}{N}=\frac{U}{\varepsilon}.
$$
</div>

We can now write $P=Nx$ and $P+N=N(x+1)$.
Substituting these into the total entropy gives

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{S_N}{k_B}
&\approx
N(x+1)\ln\left[N(x+1)\right]
-Nx\ln(Nx)
-N\ln N
\\
&=
N(x+1)\left[\ln N+\ln(x+1)\right]
\\
&\quad
-Nx\left[\ln N+\ln x\right]
-N\ln N.
\end{align*}
$$
</div>

All terms proportional to $\ln N$ cancel as well:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
N(x+1)\ln N-Nx\ln N-N\ln N=0.
$$
</div>

Dividing by $N$ gives the entropy $S=S_N/N$ of one resonator,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
S
=
k_B
\left[
(1+x)\ln(1+x)
-x\ln x
\right].
$$
</div>

Finally substitute $x=U/\varepsilon$:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\boxed{
S(U)
=
k_B
\left[
\left(1+\frac{U}{\varepsilon}\right)
\ln\left(1+\frac{U}{\varepsilon}\right)
-
\frac{U}{\varepsilon}
\ln\left(\frac{U}{\varepsilon}\right)
\right].
}
$$
</div>

This formula deserves a pause.
We started from a purely combinatorial question about distributing integer energy elements.
After taking the logarithm and passing to large numbers, that count has become a smooth thermodynamic entropy $S(U)$.

##### Step 5: recover the temperature and mean energy

Thermodynamics tells us that

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\frac{\partial S}{\partial U}
=
\frac1T.
$$
</div>

Let us differentiate the entropy carefully.
With $x=U/\varepsilon$, we have $\partial x/\partial U=1/\varepsilon$, so

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{\partial S}{\partial U}
&=
\frac{k_B}{\varepsilon}
\frac{d}{dx}
\left[
(1+x)\ln(1+x)-x\ln x
\right]
\\
&=
\frac{k_B}{\varepsilon}
\left[
\ln(1+x)+1-\ln x-1
\right]
\\
&=
\frac{k_B}{\varepsilon}
\ln\left(\frac{1+x}{x}\right).
\end{align*}
$$
</div>

Substituting $x=U/\varepsilon$ simplifies the logarithm:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{1+x}{x}
&=
\frac{1+U/\varepsilon}{U/\varepsilon}
\\
&=
\frac{U+\varepsilon}{U}
\\
&=
1+\frac{\varepsilon}{U}.
\end{align*}
$$
</div>

Therefore

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\frac1T
=
\frac{k_B}{\varepsilon}
\ln\left(1+\frac{\varepsilon}{U}\right).
$$
</div>

Now solve this equation for $U$ one step at a time:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{\varepsilon}{k_BT}
&=
\ln\left(1+\frac{\varepsilon}{U}\right)
\\
\exp\left(\frac{\varepsilon}{k_BT}\right)
&=
1+\frac{\varepsilon}{U}
\\
\frac{\varepsilon}{U}
&=
\exp\left(\frac{\varepsilon}{k_BT}\right)-1
\\
U
&=
\frac{\varepsilon}
{\exp\left(\varepsilon/k_BT\right)-1}.
\end{align*}
$$
</div>

How should we interpret this expression?
Rewrite it as

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
U
&=
\varepsilon\,\bar n,
\\
\bar n
&=
\frac{1}
{\exp\left(\varepsilon/k_BT\right)-1}.
\end{align*}
$$
</div>

The first factor, $\varepsilon$, is the energy carried by one energy element.
The second factor, $\bar n$, is the average number of energy elements held by one resonator.
So the formula simply says

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\text{mean energy}
=
\text{energy per packet}
\times
\text{mean number of packets}.
$$
</div>

It is important that $U$ is an **average energy**, not one of the allowed microscopic energies.
An individual resonator holds an integer number of packets,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
0,\varepsilon,2\varepsilon,3\varepsilon,\ldots,
$$
</div>

but different resonators hold different numbers of packets.
The quantity $U$ is what we obtain after averaging over all these resonators, or equivalently over repeated observations of one resonator in thermal equilibrium.

The ratio $\varepsilon/(k_BT)$ compares the price of one packet with the energy scale supplied by the heat bath:

- If $\varepsilon\ll k_BT$, one packet is cheap. Many packet numbers are thermally accessible, $\bar n$ is large, and the mean energy approaches the classical value $U\approx k_BT$.
- If $\varepsilon\gg k_BT$, even the first packet is expensive. The resonator spends most of its time at zero packets, $\bar n$ is exponentially small, and $U\approx\varepsilon e^{-\varepsilon/k_BT}$.

This is the mechanism that will eventually remove the ultraviolet catastrophe.
Once $\varepsilon=h\nu$, high-frequency resonators have more expensive packets and therefore contain less thermal energy on average.

##### Step 6: why the energy element cannot disappear

So far $\varepsilon$ could still be dismissed as a temporary counting device.
Boltzmann had also divided continuous phase space into finite cells when counting states, but in a classical calculation the cells can be made arbitrarily small at the end.
Let us try the same thing here.

For small $\varepsilon$, expand the exponential:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
e^{\varepsilon/k_BT}
\approx
1+\frac{\varepsilon}{k_BT}.
$$
</div>

The mean energy then becomes

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
U
&\approx
\frac{\varepsilon}
{1+\varepsilon/k_BT-1}
\\
&=
\frac{\varepsilon}{\varepsilon/k_BT}
\\
&=
k_BT.
\end{align*}
$$
</div>

In other words,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\lim_{\varepsilon\rightarrow0}U
=
k_BT,
$$
</div>

which drops us straight back into equipartition and the ultraviolet catastrophe.
The finite energy element is not an innocent regulator that can be removed after the counting.
The whole spectrum depends on keeping it finite.

##### Step 7: why the element must be $h\nu$

The energy element could in principle still depend on the resonator frequency in some unknown way, $\varepsilon=\varepsilon(\nu)$.
But the measured blackbody spectrum obeys Wien's displacement law: its shape depends on frequency and temperature through the ratio $\nu/T$.

Our mean energy contains the dimensionless ratio

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\frac{\varepsilon(\nu)}{k_BT}.
$$
</div>

For this ratio to depend on $\nu/T$, the numerator must be proportional to $\nu$.
Planck therefore had to write

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\boxed{
\varepsilon=h\nu.
}
$$
</div>

where $h$ is the new universal proportionality constant.
The total energy $E=P\varepsilon$ is therefore assembled from integer multiples of $h\nu$.
Likewise, an individual resonator can hold $p_i$ elements and therefore has energy

<div style="overflow-x: auto; overflow-y: hidden;">
$$
E_i=p_i h\nu.
$$
</div>

In modern notation we rename the integer $p_i$ to $n$ and write the allowed oscillator energies as

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\boxed{
E_n=nh\nu,
\qquad
n=0,1,2,\ldots
}
$$
</div>

Planck presented this statistical argument on 14 December 1900.
The historical caveat matters here: he had introduced finite energy elements for the resonators exchanging energy with the field.
He had not yet made Einstein's later claim that freely propagating light itself consists of localized quanta.
The light quantum and the photon interpretation were still ahead.

#### The modern partition-function route

With the quantized energy levels in hand, the modern calculation is much shorter because the combinatorics is packaged into a partition function.
Let

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\beta=\frac{1}{k_BT}.
$$
</div>

For one mode with energies $E_n=nh\nu$, the partition function is a geometric series:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
Z_\nu
&=
\sum_{n=0}^{\infty}e^{-\beta E_n}
\\
&=
\sum_{n=0}^{\infty}e^{-\beta nh\nu}
\\
&=
\frac{1}{1-e^{-\beta h\nu}}.
\end{align*}
$$
</div>

The logarithmic derivative of $Z_\nu$ gives the mean energy:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\langle E_\nu\rangle
&=
-\frac{\partial}{\partial\beta}\ln Z_\nu
\\
&=
-\frac{\partial}{\partial\beta}
\left[-\ln\left(1-e^{-\beta h\nu}\right)\right]
\\
&=
\boxed{
\frac{h\nu}{e^{\beta h\nu}-1}
}
=
\boxed{
\frac{h\nu}{e^{h\nu/k_BT}-1}
}.
\end{align*}
$$
</div>

The dimensionless ratio controlling this expression is

<div style="overflow-x: auto; overflow-y: hidden;">
$$
x
=
\frac{h\nu}{k_BT}.
$$
</div>

It compares the energy price $h\nu$ of one excitation with the thermal budget $k_BT$.
This is the comparison that classical physics was missing.

For $x\ll1$, one energy step is cheap.
Many levels are populated, and $e^x-1\approx x$ gives

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\langle E_\nu\rangle
\approx
\frac{h\nu}{h\nu/k_BT}
=
k_BT.
$$
</div>

So the classical result is not thrown away.
It reappears whenever the energy spacing is small compared with the thermal energy.

For $x\gg1$, even the first step costs much more than the heat bath typically has available:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\langle E_\nu\rangle
\approx
h\nu e^{-h\nu/k_BT}.
$$
</div>

The high-frequency modes have not vanished from the cavity.
They are still present in the geometric mode count.
They are simply exponentially unlikely to be excited.

{% include_relative html/2026-11-01-QuantumPhysics.html widget="planck-quantization" %}

All that remains is to multiply the unchanged mode density by the new mean energy:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
u(\nu,T)
&=
g(\nu)\,\langle E_\nu\rangle
\\
&=
\frac{8\pi\nu^2}{c^3}
\frac{h\nu}{e^{h\nu/k_BT}-1}
\\
&=
\boxed{
\frac{8\pi h\nu^3}{c^3}
\frac{1}{e^{h\nu/k_BT}-1}
}.
\end{align*}
$$
</div>

This is Planck's radiation law.
At low frequencies, it reduces to Rayleigh-Jeans because the energy levels are effectively dense on the thermal scale.
At high frequencies, the exponential suppression wins against the $\nu^2$ growth in the number of modes.
The spectrum turns over, and the total energy remains finite.

The decisive change is easy to write but hard to overstate.
Classical physics allowed each mode to draw energy from a continuum.
Planck's counting replaced that continuum by an integer $n$ multiplied by a frequency-dependent step $h\nu$.
Once high-frequency modes became correspondingly expensive, the infinite classical energy bill finally stopped adding up.
