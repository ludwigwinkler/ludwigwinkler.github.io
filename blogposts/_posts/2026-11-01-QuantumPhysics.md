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

Quantum mechanics did not start with a wave function, a cat, or somebody staring at a double slit.
It started with a hot box.

By the end of the nineteenth century, mechanics, electromagnetism, and thermodynamics were all doing rather well on their own.
The trouble started when physicists combined them to predict the colour of a glowing object.
The classical calculation was not merely a little off.
Taken seriously, it said that every object at a nonzero temperature contains an infinite amount of electromagnetic energy.

So let's build that calculation from the ground up and watch exactly where the infinity sneaks in.
There are three ingredients, and we will need them in this order:

1. understand how electromagnetic radiation lives inside a hot cavity and count the waves that fit;
2. ask classical thermodynamics how much energy each wave receives;
3. follow Planck's entropy argument to the finite energy elements that stop the high-frequency part from blowing up.

### 1.1 What's in the box?

A **black body** is an ideal object that absorbs all radiation falling onto it.
The name describes its absorption, not necessarily the colour we see.
Heat it up and it can glow red, yellow, or white while still being a black body in the physicist's sense.

The cleanest experimental trick for building such an object is a hollow box whose walls are held at a fixed temperature $T$.
But wait a second, if the box is hollow, what exactly is supposed to be inside it?

The answer is electromagnetic radiation.
The charged particles in the hot walls are constantly moving and therefore emit electromagnetic waves into the cavity.
Those waves travel across the box, hit another wall, and are either reflected or absorbed.
The wall then emits radiation again.
So the radiation is continuously emitted, reflected, absorbed, and re-emitted by the box.

This means that the radiation does not merely sit on the walls.
It resides throughout the entire volume of the cavity as an electromagnetic field.
At every point inside the box there is an electric and magnetic field carrying energy.
We can decompose this field into waves travelling in different directions, and since electromagnetism is linear, all these waves can overlap through superposition without destroying each other.

The walls and the radiation thus continuously exchange energy.
If we wait long enough, the system reaches thermal equilibrium: energy is still moving back and forth, but the average amount of energy stored at each frequency no longer changes.
The radiation field has settled into a stationary spectrum determined by the temperature of the walls.

How do we look at this radiation without opening the whole box and destroying the setup?
We cut a very small hole into one wall.
The hole is small enough that the escaping radiation barely changes what happens in the much larger cavity.
Light entering from outside bounces around so many times that it is almost certainly absorbed before finding its way back out, which is why the hole looks black.
Light leaving through the hole, on the other hand, is a sample of the radiation already residing inside the box.
The hole does not create the spectrum; it only allows us to measure it.

Kirchhoff's important observation was that this equilibrium spectrum only depends on the temperature.
Iron walls and ceramic walls might take different amounts of time to reach equilibrium, but once they have equilibrated, they produce the same spectrum.
The repeated absorption and re-emission of radiation has erased the details of how it was originally produced.

We describe that spectrum through the **spectral energy density** $u(\nu,T)$.
More precisely,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
u(\nu,T)\,d\nu
=
\text{energy per unit volume in the interval }[\nu,\nu+d\nu].
$$
</div>

Here $\nu$ is the ordinary frequency in hertz.
We will move between the usual wave quantities using

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\omega=2\pi\nu,
\qquad
\lambda=\frac{c}{\nu},
\qquad
k=\frac{2\pi}{\lambda},
$$
</div>

where $\omega$ is angular frequency, $\lambda$ is wavelength, and $k$ is the wavenumber.

Now comes the useful split.
To know how much energy sits near a frequency $\nu$, we can ask two separate questions:

1. **How many electromagnetic modes are available near $\nu$?**
2. **How much average energy is stored in each of those modes?**

If $g(\nu)\,d\nu$ denotes the number of modes per unit volume between $\nu$ and $\nu+d\nu$, and $\langle E_\nu\rangle$ denotes the mean energy of one mode, then the whole blackbody problem reduces to

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\boxed{
u(\nu,T)=g(\nu)\,\langle E_\nu\rangle.
}
$$
</div>

This factorization is the ledger we will use throughout the article.
The shape and size of the cavity tell us how many modes exist.
Statistical mechanics tells us how much energy to put into each mode.
Planck's move will not change the first column of this ledger at all; it will change the second one.

#### Why only certain waves fit into the cavity

Let's first flatten the cavity down to one dimension and let it run from $x=0$ to $x=L$.
At a perfectly conducting wall, the electric field parallel to the surface has to vanish.
Otherwise the free charges in the conductor would move until their own field cancelled it.
Our field therefore has to obey

<div style="overflow-x: auto; overflow-y: hidden;">
$$
E(0,t)=E(L,t)=0.
$$
</div>

A single travelling wave cannot satisfy both boundary conditions.
Together with its reflection, however, it forms a standing wave of the form

<div style="overflow-x: auto; overflow-y: hidden;">
$$
E_n(x,t)
=
A_n\sin(k_nx)\cos(\omega_nt+\phi_n).
$$
</div>

The sine already vanishes at $x=0$.
For it to also vanish at the second wall, we need

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\sin(k_nL)&=0
\\
\Longrightarrow\qquad
k_nL&=n\pi,
\qquad n=1,2,3,\ldots
\\
\Longrightarrow\qquad
k_n&=\frac{n\pi}{L},
\qquad
\lambda_n=\frac{2L}{n},
\qquad
\nu_n=\frac{nc}{2L}.
\end{align*}
$$
</div>

So not every wavelength fits.
Only an integer number of half-wavelengths can be squeezed between the two walls.
This discreteness is already present in completely classical wave physics: the **allowed frequencies** form a discrete list.
It should not yet be confused with Planck's later statement about the **allowed energies** carried by one of those modes.

Moving back to a cubic cavity with side length $L$, we need one integer for each spatial direction.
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
Every mode corresponds to one point $(n_x,n_y,n_z)$ in the positive octant of an integer lattice.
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

We can now fill in the first half of our energy ledger:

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

Each standing-wave mode has a fixed spatial pattern, but the amplitude of that pattern oscillates in time.
Once we use suitably rescaled coordinates, the amplitude $q$ and its conjugate momentum $p$ have exactly the energy of a harmonic oscillator:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
E_\nu(q,p)
=
\frac12p^2+\frac12\omega^2q^2.
$$
</div>

The two quadratic pieces represent the magnetic and electric contributions to the field energy.
Mathematically, they behave just like the kinetic and potential energies of a mass attached to a spring.

The cavity walls are our heat bath.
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

{% include_relative html/2026-11-01-QuantumPhysics.html widget="uv-catastrophe" %}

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

#### October 1900: guess the right entropy curvature

Planck modelled matter in the cavity walls as a collection of tiny charged oscillators, which he called resonators.
A resonator with frequency $\nu$ exchanges energy with the radiation field at the same frequency.
Classical electrodynamics relates the mean resonator energy $U(\nu,T)$ to the spectral energy density through

<div style="overflow-x: auto; overflow-y: hidden;">
$$
u(\nu,T)
=
\frac{8\pi\nu^2}{c^3}U(\nu,T).
$$
</div>

This is the same accounting identity as before, now phrased in Planck's resonator language.
The mode density is known.
The unknown object is $U$, so Planck attacked it through thermodynamics.
For one resonator, entropy and energy are related by

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\frac{\partial S}{\partial U}
=
\frac1T.
$$
</div>

Planck's earlier entropy expression reproduced Wien's radiation law, which described the high-frequency data very well.
The new long-wavelength measurements by Rubens and Kurlbaum showed that this could not be the whole story.
At low frequencies, the mean energy had to approach the classical behaviour $U\propto T$.

It is useful to express both limits through the curvature of the entropy.
Wien's high-frequency regime requires

<div style="overflow-x: auto; overflow-y: hidden;">
$$
-\left(\frac{\partial^2S}{\partial U^2}\right)^{-1}
\propto U,
$$
</div>

whereas the low-frequency relation $U\propto T$ requires the same quantity to scale as $U^2$.
On 19 October 1900, Planck chose the simplest interpolation containing both powers:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
-\left(\frac{\partial^2S}{\partial U^2}\right)^{-1}
=
\alpha U+\beta U^2.
$$
</div>

After absorbing the constants into a single energy scale $\varepsilon$, we can write the same curvature in the more convenient form

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\frac{\partial^2S}{\partial U^2}
=
-\frac{k_B}{U(U+\varepsilon)}.
$$
</div>

Now we integrate once.
Choosing the integration constant so that $1/T\rightarrow0$ as $U\rightarrow\infty$, and using $\partial S/\partial U=1/T$, gives

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac1T
&=
\frac{k_B}{\varepsilon}
\ln\left(1+\frac{\varepsilon}{U}\right)
\\
\Longrightarrow\qquad
U(\nu,T)
&=
\frac{\varepsilon}{e^{\varepsilon/k_BT}-1}.
\end{align*}
$$
</div>

This expression fit the measured spectrum.
But at this point $\varepsilon$ was still an unexplained energy scale inserted through an interpolation.
Planck now needed a microscopic entropy whose second derivative actually had the required form.

#### December 1900: reluctantly count with Boltzmann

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

##### Step 2: count a small example

Before writing down the general formula, let us take $N=3$ resonators and $P=4$ energy elements.
We need a simple notation that tells us how many of the four packets each resonator receives.

Write one star `*` for each energy packet.
Then use a bar `|` as a divider between two neighbouring resonators.
With three resonators we need two dividers:

```text
packets of resonator 1 | packets of resonator 2 | packets of resonator 3
```

For example,

```text
**|*|*
```

means:

- resonator 1 receives two packets;
- resonator 2 receives one packet;
- resonator 3 receives one packet.

So `**|*|*` is just another way of writing $(p_1,p_2,p_3)=(2,1,1)$.
The physical energies are therefore $(2\varepsilon,\varepsilon,\varepsilon)$.

The bars can also sit next to each other or at the edge:

- `****||` means $(4,0,0)$;
- `|****|` means $(0,4,0)$;
- `||****` means $(0,0,4)$;
- `*||***` means $(1,0,3)$.

Two neighbouring bars simply mean that the resonator between them receives zero packets.
The stars are the energy packets; the bars only tell us where one resonator ends and the next one begins.

Every arrangement of four stars and two bars describes exactly one possible distribution.
There are six symbol positions in total:

```text
_ _ _ _ _ _
```

We only need to choose which two positions contain the bars.
Once the bars have been placed, all remaining positions automatically contain stars.
The number of choices is

<div style="overflow-x: auto; overflow-y: hidden;">
$$
W
=
\binom{6}{2}
=
15.
$$
</div>

We could equivalently choose the four positions occupied by stars, giving $\binom{6}{4}$.
Both coefficients equal 15 because choosing two bar positions is the same decision as choosing the four remaining star positions.
Thus three resonators sharing four energy elements have fifteen possible microscopic energy assignments.

##### Step 3: generalize the counting

For $P$ energy elements we need $P$ stars.
For $N$ resonators we need $N-1$ bars, because one divider is needed between each neighbouring pair.
The complete symbol string therefore contains

<div style="overflow-x: auto; overflow-y: hidden;">
$$
P+(N-1)=P+N-1
$$
</div>

positions.
We can choose the $N-1$ positions occupied by bars,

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

##### Step 4: turn the count into an entropy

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

##### Step 5: rewrite everything per resonator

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

##### Step 6: recover the temperature and mean energy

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

This is exactly the mean energy required by Planck's October interpolation.
The Boltzmann counting has therefore explained the empirical formula instead of merely fitting it.

As a final check, differentiating once more gives

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\frac{\partial^2S}{\partial U^2}
=
-\frac{k_B}{U(U+\varepsilon)},
$$
</div>

which is exactly the entropy curvature Planck had guessed in October.

##### Step 7: why the energy element cannot disappear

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

##### Step 8: why the element must be $h\nu$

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
